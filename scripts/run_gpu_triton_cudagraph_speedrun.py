#!/usr/bin/env python3
"""Full-Stack Custom Triton Kernels + Raw CUDA Graph Speedrun Benchmark for Qwen3-8B + DFlash.

Informed directly by our RTX A6000 NVIDIA Nsight Systems (`nsys`) root-cause trace:
  - Upstream `z-lab/dflash` (`r0_baseline`) leaves the GPU idle 41.2% of decode wall time
    with 134,322 kernel launches across 49 steps (~2,741 launches/step; 80.4% tiny unfused
    elementwise/RMSNorm/RoPE/SwiGLU kernels).
  - Naive `torch.compile` (Inductor) regresses 36-layer Qwen3-8B verify from 32.22 ms to
    47.37 ms (0.68x) due to Inductor lowering of `index_copy_` + masked GQA SDPA.
  - DFlash Engine instead pairs:
      1. Packed Target QKV + MLP (`patch_hf_qwen3_target_qkv_and_mlp`) + Packed Draft KV + MLP
      2. 7 Custom Triton Kernels (RMSNorm, Residual+RMSNorm, SwiGLU, QKV+Norm+RoPE+KV-Scatter,
         Device-Bounded Causal GQA Verify Attention, Draft KV-Norm+RoPE+Write, Draft Block Attn)
      3. Zero-compile-overhead Raw `torch.cuda.CUDAGraph` capture (`RawCUDAGraphTargetRunner`)
         capturing all 36 target layers into ONE `cudaGraphLaunch` (~0.05 ms CPU dispatch!).
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dflash_engine.ablations.zero_sync_verify import greedy_verify_gpu
from dflash_engine.audit import audit_run, write_audited_run
from dflash_engine.cuda_graph_engine import (
    RawCUDAGraphTargetRunner,
    StaticGraphTargetStep,
    patch_hf_qwen3_target_qkv_and_mlp,
)
from dflash_engine.datasets import load_cohort
from dflash_engine.hf_speedrun import (
    HFStaticKVCache,
    patch_hf_dflash_draft_fused,
    patch_hf_mlp_gate_up,
    patch_hf_rmsnorm_triton,
)
from dflash_engine.profiling.nvtx_ranges import nvtx_range
from dflash_engine.speedrun.kernels import (
    fused_causal_gqa_verify_attn,
    fused_qkv_norm_rope_scatter,
    fused_residual_rms_norm,
    fused_rms_norm,
    fused_swiglu_gate_up,
)
from dflash_engine.stats import paired_bootstrap_latency


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_ms(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    _sync()
    ts = []
    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts), min(ts)


@torch.inference_mode()
def check_triton_kernel_parity(device: torch.device) -> dict[str, float]:
    """Verify numerical parity of all 5 new custom Triton kernels against PyTorch references on CUDA BF16."""
    torch.manual_seed(42)
    b, q_len, d, inter = 1, 16, 4096, 12288
    hq, hkv, hd, max_len = 32, 8, 128, 512

    x = torch.randn((b, q_len, d), device=device, dtype=torch.bfloat16)
    delta = torch.randn((b, q_len, d), device=device, dtype=torch.bfloat16)
    w = torch.randn((d,), device=device, dtype=torch.bfloat16)
    gu = torch.randn((b, q_len, 2 * inter), device=device, dtype=torch.bfloat16)

    y_ref = fused_rms_norm(x, w, 1e-6, force_reference=True)
    y_tri = fused_rms_norm(x, w, 1e-6, force_reference=False)
    err_rms = (y_ref.float() - y_tri.float()).abs().max().item()

    h_ref, ry_ref = fused_residual_rms_norm(x, delta, w, 1e-6, force_reference=True)
    h_tri, ry_tri = fused_residual_rms_norm(x, delta, w, 1e-6, force_reference=False)
    err_res_rms = max(
        (h_ref.float() - h_tri.float()).abs().max().item(),
        (ry_ref.float() - ry_tri.float()).abs().max().item(),
    )

    sw_ref = fused_swiglu_gate_up(gu, force_reference=True)
    sw_tri = fused_swiglu_gate_up(gu, force_reference=False)
    err_swiglu = (sw_ref.float() - sw_tri.float()).abs().max().item()

    qkv = torch.randn((b, q_len, (hq + 2 * hkv) * hd), device=device, dtype=torch.bfloat16)
    qw = torch.randn((hd,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((hd,), device=device, dtype=torch.bfloat16)
    pos = torch.arange(128, 128 + q_len, device=device, dtype=torch.float32)
    inv_f = 1.0 / (1_000_000.0 ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    emb = torch.cat([torch.outer(pos, inv_f)] * 2, dim=-1).unsqueeze(0)
    cos, sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)
    slots = torch.arange(128, 128 + q_len, device=device, dtype=torch.long)

    kc_ref = torch.randn((b, hkv, max_len, hd), device=device, dtype=torch.bfloat16)
    vc_ref = torch.randn((b, hkv, max_len, hd), device=device, dtype=torch.bfloat16)
    kc_tri, vc_tri = kc_ref.clone(), vc_ref.clone()

    q_ref = fused_qkv_norm_rope_scatter(qkv, qw, kw, cos, sin, kc_ref, vc_ref, slots, hq, hkv, hd, 1e-6, force_reference=True)
    q_tri = fused_qkv_norm_rope_scatter(qkv, qw, kw, cos, sin, kc_tri, vc_tri, slots, hq, hkv, hd, 1e-6, force_reference=False)
    err_qkv = max(
        (q_ref.float() - q_tri.float()).abs().max().item(),
        (kc_ref.float() - kc_tri.float()).abs().max().item(),
        (vc_ref.float() - vc_tri.float()).abs().max().item(),
    )

    kv_end_t = torch.tensor(128 + q_len, device=device, dtype=torch.long)
    q_pos = torch.arange(128, 128 + q_len, device=device, dtype=torch.long).unsqueeze(0)
    a_ref = fused_causal_gqa_verify_attn(q_ref, kc_ref, vc_ref, q_pos, kv_end_t, force_reference=True)
    a_tri = fused_causal_gqa_verify_attn(q_ref, kc_ref, vc_ref, q_pos, kv_end_t, force_reference=False)
    err_attn = (a_ref.float() - a_tri.float()).abs().max().item()

    errs = {
        "rms_norm_max_err": err_rms,
        "residual_rms_norm_max_err": err_res_rms,
        "swiglu_max_err": err_swiglu,
        "qkv_norm_rope_scatter_max_err": err_qkv,
        "causal_gqa_verify_attn_max_err": err_attn,
    }
    print("=== TRITON KERNEL CUDA BF16 PARITY CHECK ===", flush=True)
    for k, v in errs.items():
        print(f"  {k:36s}: {v:.6f}", flush=True)
        assert v < 0.08, f"Parity check failed for {k}: {v}"
    return errs


@torch.inference_mode()
def run_triton_cudagraph_dflash(
    graph_target: StaticGraphTargetStep,
    verify_runner,
    fused_draft,
    draft_arena: HFStaticKVCache,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_ids: list[int],
    block_size: int = 16,
    use_triton_fusion: bool = True,
    use_triton_attn: bool = True,
    nvtx_prefix: str = "r5_triton_cg",
    use_nvtx: bool = False,
) -> dict:
    """Execute DFlash using Custom Triton Fused Kernels + Raw CUDA Graph target verifier."""
    device = input_ids.device
    num_in = int(input_ids.shape[1])
    max_len = num_in + max_new_tokens
    bs = block_size

    graph_target.reset_cache()
    draft_arena.reset()

    output_ids = torch.full((1, max_len + bs + 1), fused_draft.mask_token_id, dtype=torch.long, device=device)
    position_ids = torch.arange(max_len + bs + 2, device=device).unsqueeze(0)
    slots_all = torch.arange(max_len + bs + 2, device=device, dtype=torch.long)
    kv_ends_all = torch.arange(max_len + bs + 2, device=device, dtype=torch.long)
    block_workspace = torch.full((1, bs), fused_draft.mask_token_id, dtype=torch.long, device=device)
    stop_set = set(stop_ids)

    _sync()
    t0 = time.perf_counter()
    with nvtx_range(f"{nvtx_prefix}.prefill", enabled=use_nvtx):
        logits, target_hidden = graph_target(
            input_ids,
            position_ids[:, :num_in],
            slots_all[:num_in],
            kv_end_t=kv_ends_all[num_in],
            capture_features=(bs > 1),
            logits_to_keep=1,
            use_triton_fusion=use_triton_fusion,
            use_triton_attn=False,  # Flash/xFormers SDPA is fastest for long prefill
        )
        output_ids[:, :num_in] = input_ids
        output_ids[:, num_in : num_in + 1] = torch.argmax(logits, dim=-1)
    _sync()
    prefill_s = time.perf_counter() - t0

    t_dec = time.perf_counter()
    start = num_in
    accs: list[int] = []
    blocks: list[int] = []
    stopped = int(output_ids[0, start].item()) in stop_set

    while start + 1 < max_len and not stopped:
        remaining = max_len - start
        vsize = min(bs, remaining)
        blocks.append(vsize)

        if vsize == bs:
            block_ids = block_workspace
            block_ids.fill_(fused_draft.mask_token_id)
            block_ids[:, 0].copy_(output_ids[:, start])
            block_pos = position_ids[:, start : start + bs]
            block_slots = slots_all[start : start + bs]
            kv_end_t = kv_ends_all[start + bs]

            if bs > 1:
                with nvtx_range(f"{nvtx_prefix}.draft_b{bs}", enabled=use_nvtx):
                    noise_emb = F.embedding(block_ids, graph_target.inner.embed_tokens.weight)
                    dpos = position_ids[:, start - target_hidden.shape[1] : start + bs]
                    dh = fused_draft(
                        target_hidden=target_hidden,
                        noise_embedding=noise_emb,
                        position_ids=dpos,
                        past_key_values=draft_arena,
                        use_cache=True,
                    )[:, 1 - bs :, :]
                    draft_logits = graph_target.lm_head(dh)
                    block_ids[:, 1:].copy_(torch.argmax(draft_logits, dim=-1))

            with nvtx_range(f"{nvtx_prefix}.verify_b{bs}", enabled=use_nvtx):
                logits, new_hidden = verify_runner(block_ids, block_pos, block_slots, kv_end_t)
        else:
            block_ids = output_ids[:, start : start + vsize].clone()
            block_ids[:, 1:].fill_(fused_draft.mask_token_id)
            block_pos = position_ids[:, start : start + vsize]
            block_slots = slots_all[start : start + vsize]
            kv_end_t = kv_ends_all[start + vsize]
            if vsize > 1:
                with nvtx_range(f"{nvtx_prefix}.draft_b{vsize}", enabled=use_nvtx):
                    noise_emb = F.embedding(block_ids, graph_target.inner.embed_tokens.weight)
                    dpos = position_ids[:, start - target_hidden.shape[1] : start + vsize]
                    dh = fused_draft(
                        target_hidden=target_hidden,
                        noise_embedding=noise_emb,
                        position_ids=dpos,
                        past_key_values=draft_arena,
                        use_cache=True,
                    )[:, 1 - vsize :, :]
                    draft_logits = graph_target.lm_head(dh)
                    block_ids[:, 1:].copy_(torch.argmax(draft_logits, dim=-1))
            with nvtx_range(f"{nvtx_prefix}.verify_b{vsize}", enabled=use_nvtx):
                logits, new_hidden = graph_target(
                    block_ids,
                    block_pos,
                    block_slots,
                    kv_end_t=kv_end_t,
                    capture_features=(bs > 1),
                    use_triton_fusion=use_triton_fusion,
                    use_triton_attn=use_triton_attn,
                )

        acc_t, bonus_t = greedy_verify_gpu(block_ids, logits)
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
        accs.append(produced)
        if bs > 1 and new_hidden is not None:
            target_hidden = new_hidden[:, :produced, :].clone()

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--datasets", default="math500,gsm8k,aime25,humaneval,mbpp,mt-bench")
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument("--mode", default="all", choices=["microbench", "all", "nsys_after"])
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from scripts.run_gpu_qwen3_8b_bench import run_hf_dflash_variant

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Verify all 5 new custom Triton kernels against PyTorch references first!
    parity = check_triton_kernel_parity(device)

    print(f"\nLoading {args.model} + {args.draft} on {gpu_name} (BF16) ...", flush=True)
    load_kwargs = dict(
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        use_kernels=False,
    )
    target = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, **load_kwargs).eval()
    draft = AutoModel.from_pretrained(args.draft, trust_remote_code=True, **load_kwargs).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = target.generation_config.eos_token_id or tokenizer.eos_token_id
    stop_ids = [eos] if isinstance(eos, int) else list(eos)

    upstream_draft = copy.deepcopy(draft).eval()
    n_da = patch_hf_dflash_draft_fused(draft)
    n_dm = patch_hf_mlp_gate_up(draft)
    n_dn = patch_hf_rmsnorm_triton(draft)
    print(f"Fused draft: {n_da} attn + {n_dm} Triton-SwiGLU MLPs + {n_dn} Triton-RMSNorms | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Single-step microbenchmark comparing upstream eager vs packed vs Triton vs Raw CUDAGraph
    micro = {"gpu": gpu_name, "kernel_parity": parity}
    if args.mode in {"microbench", "all"}:
        with torch.inference_mode():
            prefill_ids = torch.randint(10, 1000, (1, 256), device=device)
            b_ids = torch.randint(10, 1000, (1, 16), device=device)
            b_pos = torch.arange(256, 272, device=device).unsqueeze(0)
            b_slots = torch.arange(256, 272, device=device)
            kv_end_t = torch.tensor(272, device=device, dtype=torch.long)

            # Upstream eager verify (DynamicCache, 3QKV+2MLP, all hidden)
            dc = DynamicCache(config=target.config)
            _ = target(prefill_ids, position_ids=torch.arange(256, device=device).unsqueeze(0), cache=dc, use_cache=True)
            def _r0_v():
                if dc.get_seq_length() > 256:
                    dc.crop(-(dc.get_seq_length() - 256))
                return target(b_ids, position_ids=b_pos, cache=dc, use_cache=True, output_hidden_states=True).logits
            r0_v_logits = _r0_v().clone()
            r0_v_med, r0_v_min = _bench_ms(_r0_v)

            # Upstream eager draft
            ctx_h = torch.randn((1, 7, 5 * target.config.hidden_size), device=device, dtype=torch.bfloat16) * 0.05
            noise_e = F.embedding(b_ids, target.get_input_embeddings().weight)
            dpos = torch.arange(256 - 7, 272, device=device).unsqueeze(0)
            ddc = DynamicCache(config=upstream_draft.config)
            def _r0_d():
                ddc.crop(-ddc.get_seq_length()) if ddc.get_seq_length() > 0 else None
                dh = upstream_draft(target_hidden=ctx_h, noise_embedding=noise_e, position_ids=dpos, past_key_values=ddc, use_cache=True)[:, -15:, :]
                return target.lm_head(dh)
            r0_d_med, r0_d_min = _bench_ms(_r0_d)

            # Fused Triton draft
            d_cfg = draft.config
            d_arena = HFStaticKVCache(d_cfg.num_hidden_layers, 1, d_cfg.num_key_value_heads, 512, getattr(d_cfg, "head_dim", 128), device=device, dtype=torch.bfloat16)
            def _tri_d():
                d_arena.reset()
                dh = draft(target_hidden=ctx_h, noise_embedding=noise_e, position_ids=dpos, past_key_values=d_arena, use_cache=True)[:, -15:, :]
                return target.lm_head(dh)
            tri_d_med, tri_d_min = _bench_ms(_tri_d)
            del dc, ddc, d_arena

            print(f"\n=== MICROBENCH (B=16, prefix=256, RTX A6000 BF16) ===", flush=True)
            print(f"  0. Upstream r0_baseline verify:   {r0_v_med:.2f} ms (min {r0_v_min:.2f} ms)", flush=True)
            print(f"  0b. Upstream r0_baseline draft:   {r0_d_med:.2f} ms -> Triton fused draft: {tri_d_med:.2f} ms ({r0_d_med/tri_d_med:.2f}x)", flush=True)
            micro["r0_verify_ms"] = r0_v_med
            micro["r0_draft_ms"] = r0_d_med
            micro["triton_draft_ms"] = tri_d_med

    # Stage 1: Untouched upstream controls BEFORE in-place packing target weights!
    dataset_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    baseline_cache: dict[str, tuple[str, list[dict]]] = {}
    if args.mode == "all":
        print("\n=== STAGE 1: UNMODIFIED UPSTREAM CONTROLS (ar_baseline + r0_baseline) ===", flush=True)
        warm_text = tokenizer.apply_chat_template([{"role": "user", "content": "What is 17*23?"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        warm_ids = tokenizer.encode(warm_text, return_tensors="pt", add_special_tokens=False).to(device)
        for v in ("ar_baseline", "r0_baseline"):
            run_hf_dflash_variant(target, upstream_draft, warm_ids, max_new_tokens=32, stop_ids=stop_ids, variant=v, model_dtype=torch.bfloat16)

        for ds in dataset_list:
            items, csha = load_cohort(ds, max_samples=args.max_samples, offline=False)
            recs = []
            for item in items:
                txt = tokenizer.apply_chat_template([{"role": "user", "content": item.turns[0]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=False).to(device)
                req_new = min(args.max_new_tokens, max(32, args.max_cache_len - int(ids.shape[1]) - 32))
                ar_r = run_hf_dflash_variant(target, upstream_draft, ids, max_new_tokens=req_new, stop_ids=stop_ids, variant="ar_baseline", model_dtype=torch.bfloat16)
                r0_r = run_hf_dflash_variant(target, upstream_draft, ids, max_new_tokens=req_new, stop_ids=stop_ids, variant="r0_baseline", model_dtype=torch.bfloat16)
                recs.append({"cohort_index": item.cohort_index, "item_id": item.item_id, "ids": ids, "req_new": req_new, "runs": {"ar_baseline": ar_r, "r0_baseline": r0_r}})
            baseline_cache[ds] = (csha, recs)
            ar_m = statistics.median(r["runs"]["ar_baseline"]["tpot_ms"] for r in recs)
            r0_m = statistics.median(r["runs"]["r0_baseline"]["tpot_ms"] for r in recs)
            print(f"  [Control {ds:10s}] AR={ar_m:.2f}ms ({1000/ar_m:.1f} t/s) | r0={r0_m:.2f}ms ({ar_m/r0_m:.2f}x)", flush=True)

    # Free untouched draft, pack target QKV + MLP in-place (zero extra VRAM!)
    del upstream_draft
    torch.cuda.empty_cache()
    n_ta, n_tm = patch_hf_qwen3_target_qkv_and_mlp(target)
    print(f"\n=== STAGE 2: PACKED TARGET ({n_ta} QKV + {n_tm} Triton-SwiGLU MLP) + CUSTOM TRITON + RAW CUDAGRAPH ===", flush=True)

    graph_target = StaticGraphTargetStep(
        target,
        target_layer_ids=tuple(draft.target_layer_ids),
        max_cache_len=args.max_cache_len,
        batch_size=1,
    ).eval()
    d_cfg = draft.config
    draft_arena = HFStaticKVCache(
        d_cfg.num_hidden_layers,
        1,
        d_cfg.num_key_value_heads,
        args.max_cache_len,
        getattr(d_cfg, "head_dim", d_cfg.hidden_size // d_cfg.num_attention_heads),
        device=device,
        dtype=torch.bfloat16,
    )

    # Microbenchmark Triton eager vs Raw CUDAGraph (both SDPA and Triton Causal GQA!)
    best_use_triton_attn = True
    if args.mode in {"microbench", "all"}:
        with torch.inference_mode():
            graph_target.reset_cache()
            _ = graph_target(prefill_ids, torch.arange(256, device=device).unsqueeze(0), torch.arange(256, device=device), kv_end_t=torch.tensor(256, device=device), capture_features=True, use_triton_fusion=True, use_triton_attn=False)

            m_e_tri, _ = _bench_ms(lambda: graph_target(b_ids, b_pos, b_slots, kv_end_t=kv_end_t, capture_features=True, use_triton_fusion=True, use_triton_attn=True))
            tri_logits, _ = graph_target(b_ids, b_pos, b_slots, kv_end_t=kv_end_t, capture_features=True, use_triton_fusion=True, use_triton_attn=True)
            diff_vs_r0 = (r0_v_logits.float() - tri_logits.float()).abs().max().item()
            top1_vs_r0 = (r0_v_logits.argmax(-1) == tri_logits.argmax(-1)).float().mean().item()

            # Capture Raw CUDAGraph with Triton Causal GQA
            t_cap0 = time.perf_counter()
            cg_triton_attn = RawCUDAGraphTargetRunner(graph_target, block_size=16, use_triton_fusion=True, use_triton_attn=True)
            cg_triton_attn.capture()
            cap_s = time.perf_counter() - t_cap0
            _ = graph_target(prefill_ids, torch.arange(256, device=device).unsqueeze(0), torch.arange(256, device=device), kv_end_t=torch.tensor(256, device=device), capture_features=True, use_triton_fusion=True, use_triton_attn=False)
            m_cg_tri, mn_cg_tri = _bench_ms(lambda: cg_triton_attn(b_ids, b_pos, b_slots, kv_end_t))

            # Capture Raw CUDAGraph with Triton Fusion + SDPA
            cg_sdpa = RawCUDAGraphTargetRunner(graph_target, block_size=16, use_triton_fusion=True, use_triton_attn=False)
            cg_sdpa.capture()
            _ = graph_target(prefill_ids, torch.arange(256, device=device).unsqueeze(0), torch.arange(256, device=device), kv_end_t=torch.tensor(256, device=device), capture_features=True, use_triton_fusion=True, use_triton_attn=False)
            m_cg_sdpa, mn_cg_sdpa = _bench_ms(lambda: cg_sdpa(b_ids, b_pos, b_slots, kv_end_t))

            # Capture Raw CUDAGraph WITHOUT Triton fusion (control)
            cg_plain = RawCUDAGraphTargetRunner(graph_target, block_size=16, use_triton_fusion=False, use_triton_attn=False)
            cg_plain.capture()
            _ = graph_target(prefill_ids, torch.arange(256, device=device).unsqueeze(0), torch.arange(256, device=device), kv_end_t=torch.tensor(256, device=device), capture_features=True, use_triton_fusion=False, use_triton_attn=False)
            m_cg_plain, _ = _bench_ms(lambda: cg_plain(b_ids, b_pos, b_slots, kv_end_t))

            print(f"  1. r4_triton_eager verify:                 {m_e_tri:.2f} ms (max_diff_vs_r0={diff_vs_r0:.4f}, top1={top1_vs_r0*100:.1f}%)", flush=True)
            print(f"  2. Raw CUDAGraph (packed, no Triton):      {m_cg_plain:.2f} ms (vs r0: {r0_v_med/m_cg_plain:.3f}x)", flush=True)
            print(f"  3. Raw CUDAGraph + Triton + SDPA:          {m_cg_sdpa:.2f} ms (min {mn_cg_sdpa:.2f} ms, vs r0: {r0_v_med/m_cg_sdpa:.3f}x)", flush=True)
            print(f"  4. Raw CUDAGraph + Triton + Triton-Attn:   {m_cg_tri:.2f} ms (min {mn_cg_tri:.2f} ms, vs r0: {r0_v_med/m_cg_tri:.3f}x) | capture={cap_s:.2f}s", flush=True)
            best_use_triton_attn = m_cg_tri <= m_cg_sdpa
            best_v_ms = min(m_cg_tri, m_cg_sdpa)
            print(f"  >>> TOTAL STEP (verify+draft): Upstream={r0_v_med + r0_d_med:.2f} ms -> DFlash Engine={best_v_ms + tri_d_med:.2f} ms ({(r0_v_med + r0_d_med)/(best_v_ms + tri_d_med):.3f}x FASTER!)", flush=True)

            micro.update(
                {
                    "triton_eager_verify_ms": m_e_tri,
                    "raw_cg_plain_verify_ms": m_cg_plain,
                    "raw_cg_triton_sdpa_verify_ms": m_cg_sdpa,
                    "raw_cg_triton_attn_verify_ms": m_cg_tri,
                    "best_use_triton_attn": best_use_triton_attn,
                    "capture_wall_s": cap_s,
                    "verify_speedup_vs_r0": r0_v_med / best_v_ms,
                    "draft_speedup_vs_r0": r0_d_med / tri_d_med,
                    "total_step_speedup_vs_r0": (r0_v_med + r0_d_med) / (best_v_ms + tri_d_med),
                    "max_logit_diff_vs_r0": diff_vs_r0,
                    "top1_match_vs_r0": top1_vs_r0,
                }
            )
            (args.out / "microbench_triton_cudagraph.json").write_text(json.dumps(micro, indent=2) + "\n")
            del cg_triton_attn, cg_sdpa, cg_plain
            torch.cuda.empty_cache()

        if args.mode == "microbench":
            return

    # Capture the winning Raw CUDAGraph runner for full benchmark or nsys_after!
    t_cap0 = time.perf_counter()
    cg_runner = RawCUDAGraphTargetRunner(
        graph_target,
        block_size=16,
        use_triton_fusion=True,
        use_triton_attn=best_use_triton_attn,
    )
    cg_runner.capture()
    capture_s = time.perf_counter() - t_cap0
    print(f"Captured RawCUDAGraphTargetRunner (use_triton_attn={best_use_triton_attn}) in {capture_s:.2f}s!", flush=True)

    # Warmup draft + target runner end-to-end
    warm_text = tokenizer.apply_chat_template([{"role": "user", "content": "What is 17 * 23? Solve step by step."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    warm_ids = tokenizer.encode(warm_text, return_tensors="pt", add_special_tokens=False).to(device)
    for _ in range(2):
        _ = run_triton_cudagraph_dflash(graph_target, cg_runner, draft, draft_arena, warm_ids, max_new_tokens=48, stop_ids=stop_ids, use_triton_fusion=True, use_triton_attn=best_use_triton_attn)
    _sync()

    if args.mode == "nsys_after":
        items, _ = load_cohort("math500", max_samples=2, offline=False)
        for item in items:
            txt = tokenizer.apply_chat_template([{"role": "user", "content": item.turns[0]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=False).to(device)
            res = run_triton_cudagraph_dflash(
                graph_target,
                cg_runner,
                draft,
                draft_arena,
                ids,
                max_new_tokens=256,
                stop_ids=stop_ids,
                use_triton_fusion=True,
                use_triton_attn=best_use_triton_attn,
                nvtx_prefix="r5_triton_cg",
                use_nvtx=args.nvtx,
            )
            print(f"  [nsys_after {item.item_id}] tpot={res['tpot_ms']:.2f}ms tau={res['mean_tau']:.2f}", flush=True)
        return

    # Full Table 1 paired benchmark: ar_baseline, r0_baseline, r4_triton_eager, r5_triton_cudagraph!
    def _eager_runner(b_ids, b_pos, b_slots, kv_end):
        logits, ctx = graph_target(
            b_ids,
            b_pos,
            b_slots,
            kv_end_t=kv_end,
            capture_features=True,
            use_triton_fusion=True,
            use_triton_attn=best_use_triton_attn,
        )
        return logits, ctx

    for ds in dataset_list:
        csha, recs = baseline_cache[ds]
        final_recs = []
        for r in recs:
            ids = r["ids"]
            req_new = r["req_new"]
            r4_r = run_triton_cudagraph_dflash(
                graph_target, _eager_runner, draft, draft_arena, ids,
                max_new_tokens=req_new, stop_ids=stop_ids,
                use_triton_fusion=True, use_triton_attn=best_use_triton_attn,
            )
            r5_r = run_triton_cudagraph_dflash(
                graph_target, cg_runner, draft, draft_arena, ids,
                max_new_tokens=req_new, stop_ids=stop_ids,
                use_triton_fusion=True, use_triton_attn=best_use_triton_attn,
            )
            runs = dict(r["runs"])
            runs["r4_triton_eager"] = r4_r
            runs["r5_triton_cudagraph"] = r5_r
            final_recs.append({"cohort_index": r["cohort_index"], "item_id": r["item_id"], "runs": runs})

        ds_out = args.out / "triton_cudagraph_table1" / ds
        write_audited_run(
            ds_out,
            experiment=f"triton_cudagraph_{ds}",
            hardware=f"{gpu_name} (BF16)",
            cohort_sha256=csha,
            variants=["ar_baseline", "r0_baseline", "r4_triton_eager", "r5_triton_cudagraph"],
            requests=final_recs,
            extra_meta={
                "capture_wall_s": capture_s,
                "use_triton_attn": best_use_triton_attn,
                "max_new_tokens": args.max_new_tokens,
            },
        )
        aud = audit_run(ds_out, require_greedy_exact=False)
        (ds_out / "audit.json").write_text(json.dumps(aud, indent=2) + "\n")

        ar_v = [r["runs"]["ar_baseline"]["tpot_ms"] for r in final_recs]
        r0_v = [r["runs"]["r0_baseline"]["tpot_ms"] for r in final_recs]
        r4_v = [r["runs"]["r4_triton_eager"]["tpot_ms"] for r in final_recs]
        r5_v = [r["runs"]["r5_triton_cudagraph"]["tpot_ms"] for r in final_recs]
        b_vs_r0 = paired_bootstrap_latency(r0_v, r5_v, num_resamples=5000)
        b_vs_ar = paired_bootstrap_latency(ar_v, r5_v, num_resamples=5000)
        b_r0_ar = paired_bootstrap_latency(ar_v, r0_v, num_resamples=5000)
        r4_vs_r5 = aud["comparisons"]["r4_triton_eager_vs_r5_triton_cudagraph"]
        print(
            f">>> TRITON+CG {ds:10s} | AR={1000/b_vs_ar.control_median:5.1f} t/s | "
            f"r0_DFlash={b_r0_ar.median_speedup:4.2f}x ({b_r0_ar.treatment_median:.2f}ms) | "
            f"r4_Triton={statistics.median(r4_v):.2f}ms | "
            f"r5_TritonCG={b_vs_ar.median_speedup:4.2f}x ({b_vs_ar.treatment_median:.2f}ms) | "
            f"VS_UPSTREAM={b_vs_r0.median_speedup:.3f}x [{b_vs_r0.speedup_ci95_low:.3f}, {b_vs_r0.speedup_ci95_high:.3f}] (p={b_vs_r0.wilcoxon_p:.4g}) | "
            f"r4==r5:{r4_vs_r5['exact_matching_requests']}/{r4_vs_r5['total_requests']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
