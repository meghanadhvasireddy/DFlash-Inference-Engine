#!/usr/bin/env python3
"""GPU benchmark runner for real Hugging Face Qwen3-8B / Qwen3-4B + z-lab DFlash checkpoints.

Loads target + draft weights ONCE and evaluates across one or more Table 1 datasets in
alternating paired order on NVIDIA GPUs (RTX PRO 6000 Blackwell / L40S / RTX A6000 / Titan RTX / H200):
  - `ar_baseline`:       Standard autoregressive decoding (B=1)
  - `r0_baseline`:       Faithful upstream z-lab/dflash (output_hidden_states=True, DynamicCache+crop, 4 K/V GEMMs)
  - `r1_layer_hooks`:    + Selective 5-layer forward hooks (no 37-tensor hidden state retention)
  - `r2_static_kv`:      + HFStaticKVCache arena (O(1) rollback, 0 KV reallocations/crops)
  - `speedrun`:          + Fused packed draft kv_proj + Triton K-norm/RoPE/KV-write + folded-head Triton block attn + fused draft MLP gate_up
  - `speedrun_adaptive`: + Training-free 2D-roofline adaptive block sizing (DFlash Section 5.5.4)

Writes SHA-256 provenance manifests, per-request token sequences, and audit reports.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dflash_engine.ablations.layer_hooks import SelectiveLayerCapture
from dflash_engine.ablations.zero_sync_verify import greedy_verify_gpu
from dflash_engine.adaptive import HARDWARE_PROFILES, EntropyRooflineController, RooflineCostModel
from dflash_engine.audit import audit_run, write_audited_run
from dflash_engine.datasets import load_cohort
from dflash_engine.hf_speedrun import (
    HFStaticKVCache,
    patch_hf_dflash_draft_fused,
    patch_hf_mlp_gate_up,
)
from dflash_engine.profiling.nvtx_ranges import nvtx_range


def _crop_cache_to(cache, length: int) -> None:
    """Version-safe cache rollback matching Transformers 5.x (`crop(-remove)`) and HFStaticKVCache."""
    remove = cache.get_seq_length() - length
    if remove > 0:
        cache.crop(-remove)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _detect_hw_profile() -> str:
    if not torch.cuda.is_available():
        return "a6000"
    name = torch.cuda.get_device_name(0).lower()
    if "h200" in name:
        return "h200_sxm"
    if "h100" in name:
        return "h100_sxm"
    return "a6000"


def _resolve_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float16":
        return torch.float16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.bfloat16


@torch.inference_mode()
def run_hf_dflash_variant(
    target,
    draft,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_ids: list[int],
    variant: str,
    model_dtype: torch.dtype,
    block_size: int = 16,
    use_nvtx: bool = False,
    target_static_cache: HFStaticKVCache | None = None,
    draft_static_cache: HFStaticKVCache | None = None,
    draft_callable=None,
) -> dict:
    from transformers import DynamicCache

    device = input_ids.device
    num_in = int(input_ids.shape[1])
    max_len = num_in + max_new_tokens
    bs = 1 if variant == "ar_baseline" else block_size

    use_hooks = variant in {"r1_layer_hooks", "r2_static_kv", "speedrun", "speedrun_adaptive"}
    use_static_kv = variant in {"r2_static_kv", "speedrun", "speedrun_adaptive"}
    use_fused_draft = variant in {"speedrun", "speedrun_adaptive"}
    use_adaptive = variant == "speedrun_adaptive"

    controller = (
        EntropyRooflineController(RooflineCostModel(HARDWARE_PROFILES[_detect_hw_profile()], speedrun_optimized=True))
        if use_adaptive
        else None
    )
    if controller is not None:
        controller.reset(max_block_size=bs)

    output_ids = torch.full((1, max_len + 1), draft.mask_token_id, dtype=torch.long, device=device)
    position_ids = torch.arange(max_len + bs + 2, device=device).unsqueeze(0)

    if use_static_kv and target_static_cache is not None and draft_static_cache is not None:
        target_static_cache.reset()
        draft_static_cache.reset()
        past_target = target_static_cache
        past_draft = draft_static_cache
    else:
        past_target = DynamicCache(config=target.config)
        past_draft = DynamicCache(config=draft.config)

    stop_set = set(stop_ids)
    hook_ctx = (
        SelectiveLayerCapture(
            target,
            draft.target_layer_ids,
            hidden_size=target.config.hidden_size,
            max_block_size=bs,
            device=device,
            dtype=model_dtype,
        )
        if use_hooks
        else None
    )
    draft_fn = draft_callable if draft_callable is not None else draft
    block_workspace = torch.full((1, bs), draft.mask_token_id, dtype=torch.long, device=device)

    def _run(hook):
        _sync()
        t0 = time.perf_counter()
        with nvtx_range(f"{variant}.prefill", enabled=use_nvtx):
            out = target(
                input_ids,
                position_ids=position_ids[:, :num_in],
                cache=past_target,
                use_cache=True,
                logits_to_keep=1,
                output_hidden_states=(not use_hooks and bs > 1),
            )
            output_ids[:, :num_in] = input_ids
            output_ids[:, num_in : num_in + 1] = torch.argmax(out.logits, dim=-1)
            if bs > 1:
                target_hidden = (
                    hook.extract(num_in).clone()
                    if hook is not None
                    else torch.cat([out.hidden_states[lid + 1] for lid in draft.target_layer_ids], dim=-1)
                )
            else:
                target_hidden = None
            _crop_cache_to(past_target, num_in)
        _sync()
        prefill_s = time.perf_counter() - t0

        t_dec = time.perf_counter()
        start = num_in
        accs = []
        blocks = []
        stopped = int(output_ids[0, start].item()) in stop_set

        while start + 1 < max_len and not stopped:
            cur_b = controller.select_block_size(context_len=start, concurrency=1) if controller is not None else bs
            vsize = max(1, min(cur_b, bs, max_len - start))
            blocks.append(vsize)

            if use_static_kv:
                block_ids = block_workspace[:, :vsize]
                block_ids.fill_(draft.mask_token_id)
                block_ids[:, 0].copy_(output_ids[:, start])
            else:
                block_ids = output_ids[:, start : start + vsize].clone()
            block_pos = position_ids[:, start : start + vsize]
            draft_logits = None

            if vsize > 1:
                with nvtx_range(f"{variant}.draft_b{vsize}", enabled=use_nvtx):
                    noise_emb = F.embedding(block_ids, target.get_input_embeddings().weight)
                    dpos = position_ids[:, start - target_hidden.shape[1] : start + vsize]
                    dh = draft_fn(
                        target_hidden=target_hidden,
                        noise_embedding=noise_emb,
                        position_ids=dpos,
                        past_key_values=past_draft,
                        use_cache=True,
                    )[:, 1 - vsize :, :]
                    if not (use_fused_draft and isinstance(past_draft, HFStaticKVCache)):
                        _crop_cache_to(past_draft, start)
                    draft_logits = target.lm_head(dh)
                    block_ids[:, 1:].copy_(torch.argmax(draft_logits, dim=-1))

            with nvtx_range(f"{variant}.verify_b{vsize}", enabled=use_nvtx):
                out = target(
                    block_ids,
                    position_ids=block_pos,
                    cache=past_target,
                    use_cache=True,
                    output_hidden_states=(not use_hooks and bs > 1),
                )
                acc_t, bonus_t = greedy_verify_gpu(block_ids, out.logits)
                acc = int(acc_t.item())
                output_ids[:, start : start + acc + 1] = block_ids[:, : acc + 1]
                output_ids[0, start + acc + 1] = bonus_t
                produced = min(acc + 1, max_len - start - 1)
                for idx, tok in enumerate(output_ids[0, start + 1 : start + produced + 1].tolist()):
                    if tok in stop_set:
                        produced = idx + 1
                        stopped = True
                        break
                start += produced
                _crop_cache_to(past_target, start)
                accs.append(produced)
                if controller is not None:
                    conf = F.softmax(draft_logits[0].float(), dim=-1).max(dim=-1).values if draft_logits is not None else None
                    controller.observe(accepted_tokens=produced, block_size=vsize, draft_confidences=conf)
                if bs > 1:
                    new_h = (
                        hook.extract(produced).clone()
                        if hook is not None
                        else torch.cat([out.hidden_states[lid + 1][:, :produced, :] for lid in draft.target_layer_ids], dim=-1)
                    )
                    target_hidden = torch.cat([target_hidden, new_h], dim=1) if vsize == 1 else new_h

        _sync()
        decode_s = time.perf_counter() - t_dec
        final = output_ids[0, : min(start + 1, max_len)].tolist()
        gen_toks = len(final) - num_in
        return {
            "output_ids": final,
            "num_output_tokens": gen_toks,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tpot_ms": (decode_s / max(gen_toks, 1)) * 1000.0,
            "mean_tau": sum(accs) / max(len(accs), 1),
            "acceptance_lengths": accs,
            "block_sizes_used": blocks,
        }

    if hook_ctx is not None:
        with hook_ctx as hook:
            return _run(hook)
    return _run(None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--dataset", default=None, help="Single dataset name")
    parser.add_argument("--datasets", default=None, help="Comma-separated list of datasets (loads model ONCE)")
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--variants", default="ar_baseline,r0_baseline,r2_static_kv,speedrun,speedrun_adaptive")
    parser.add_argument("--compile-draft", action="store_true")
    parser.add_argument("--fuse-target-mlp", action="store_true")
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    dataset_list = (
        [d.strip() for d in args.datasets.split(",") if d.strip()]
        if args.datasets
        else [args.dataset or "math500"]
    )
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dtype = _resolve_dtype(args.dtype, device)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Loading target={args.model} and draft={args.draft} on {gpu_name} ({model_dtype}) ...", flush=True)

    load_kwargs = dict(
        attn_implementation="sdpa",
        dtype=model_dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
        use_kernels=False,
    )
    if device.type == "cuda":
        target = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, **load_kwargs).eval()
    else:
        target = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs).to(device).eval()

    draft = AutoModel.from_pretrained(
        args.draft, trust_remote_code=True, **load_kwargs
    ).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    fused_draft = copy.deepcopy(draft).eval()
    n_attn = patch_hf_dflash_draft_fused(fused_draft)
    n_mlp = patch_hf_mlp_gate_up(fused_draft)
    n_tmlp = patch_hf_mlp_gate_up(target) if args.fuse_target_mlp else 0
    print(
        f"Loaded! VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB | "
        f"fused_draft: {n_attn} attn + {n_mlp} MLPs | target MLPs fused: {n_tmlp}",
        flush=True,
    )

    compiled_draft = (
        torch.compile(fused_draft, mode="reduce-overhead")
        if (args.compile_draft and torch.cuda.is_available())
        else fused_draft
    )

    eos = target.generation_config.eos_token_id or tokenizer.eos_token_id
    stop_ids = [eos] if isinstance(eos, int) else list(eos)

    t_cfg = target.config
    d_cfg = draft.config
    target_arena = HFStaticKVCache(
        t_cfg.num_hidden_layers,
        1,
        t_cfg.num_key_value_heads,
        args.max_cache_len,
        getattr(t_cfg, "head_dim", t_cfg.hidden_size // t_cfg.num_attention_heads),
        device=device,
        dtype=model_dtype,
    )
    draft_arena = HFStaticKVCache(
        d_cfg.num_hidden_layers,
        1,
        d_cfg.num_key_value_heads,
        args.max_cache_len,
        getattr(d_cfg, "head_dim", d_cfg.hidden_size // d_cfg.num_attention_heads),
        device=device,
        dtype=model_dtype,
    )
    print(f"Static KV arenas allocated! Total VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Single warmup across all variants (excluded from measurement)
    warm_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    warm_ids = tokenizer.encode(warm_text, return_tensors="pt", add_special_tokens=False).to(device)
    for v in variants:
        is_sr = v in {"speedrun", "speedrun_adaptive"}
        run_hf_dflash_variant(
            target,
            fused_draft if is_sr else draft,
            warm_ids,
            max_new_tokens=32,
            stop_ids=stop_ids,
            variant=v,
            model_dtype=model_dtype,
            target_static_cache=target_arena,
            draft_static_cache=draft_arena,
            draft_callable=(compiled_draft if is_sr else draft),
        )
    print("Warmup complete.", flush=True)

    for ds_name in dataset_list:
        print(f"\n=== BENCHMARKING DATASET: {ds_name} ===", flush=True)
        items, cohort_sha = load_cohort(ds_name, max_samples=args.max_samples, offline=False)
        requests_out = []
        for idx, item in enumerate(items):
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": item.turns[0]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(device)
            # Clamp max_new_tokens to stay safely inside static KV arena
            avail = max(32, args.max_cache_len - int(ids.shape[1]) - 32)
            req_new = min(args.max_new_tokens, avail)
            order = variants if (idx % 2 == 0) else list(reversed(variants))
            runs = {}
            for v in order:
                is_sr = v in {"speedrun", "speedrun_adaptive"}
                runs[v] = run_hf_dflash_variant(
                    target,
                    fused_draft if is_sr else draft,
                    ids,
                    max_new_tokens=req_new,
                    stop_ids=stop_ids,
                    variant=v,
                    model_dtype=model_dtype,
                    use_nvtx=args.nvtx,
                    target_static_cache=target_arena,
                    draft_static_cache=draft_arena,
                    draft_callable=(compiled_draft if is_sr else draft),
                )
            requests_out.append({"cohort_index": item.cohort_index, "item_id": item.item_id, "runs": runs})
            print(
                f"  [{ds_name} {idx + 1}/{len(items)}] "
                + " | ".join(f"{v}={runs[v]['tpot_ms']:.2f}ms(tau={runs[v]['mean_tau']:.2f})" for v in variants),
                flush=True,
            )

        ds_out = (args.out / ds_name) if args.datasets else args.out
        summary = write_audited_run(
            ds_out,
            experiment=f"table1_{ds_name}",
            hardware=f"{gpu_name} ({model_dtype})",
            cohort_sha256=cohort_sha,
            variants=variants,
            requests=requests_out,
            extra_meta={
                "model": args.model,
                "draft": args.draft,
                "max_new_tokens": args.max_new_tokens,
                "fuse_target_mlp": args.fuse_target_mlp,
            },
        )
        aud = audit_run(ds_out, require_greedy_exact=False)
        (ds_out / "audit.json").write_text(json.dumps(aud, indent=2) + "\n")
        lat = summary["latency"]
        if "ar_baseline" in lat and "r0_baseline" in lat and "speedrun" in lat:
            ar = lat["ar_baseline"]["median_tpot_ms"]
            r0 = lat["r0_baseline"]["median_tpot_ms"]
            sr = lat["speedrun"]["median_tpot_ms"]
            print(
                f">>> SUMMARY {ds_name}: AR={1000/ar:.1f} tok/s | "
                f"r0={ar/r0:.2f}x (tau={lat['r0_baseline']['mean_tau']:.2f}) | "
                f"speedrun={ar/sr:.2f}x (vs_r0={r0/sr:.3f}x) | exact_all={aud['all_variants_token_exact']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
