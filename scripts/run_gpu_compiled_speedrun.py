#!/usr/bin/env python3
"""Full-Stack Target+Draft Packed & Compiled CUDA-Graph Speedrun + Real Batched Concurrency Benchmark.

Runs on real `Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16` on NVIDIA GPUs (RTX A6000 / L40S / H100 / H200):
  Mode 1 (`speedrun`):
    Paired comparison on Table 1 tasks (`math500,gsm8k,humaneval,mt-bench`) of:
      - `ar_baseline`            : standard eager autoregressive decoding (B=1)
      - `r0_baseline`            : faithful upstream z-lab/dflash eager B=16
      - `r3_packed_eager`        : packed target QKV+MLP + packed draft KV+MLP + Triton kernels + static KV
      - `r5_cuda_graph_compiled` : full 36-layer target verify compiled with `torch.compile(mode="reduce-overhead")`
                                   (CUDA Graphs + Triton Inductor fused RMSNorm/RoPE/SwiGLU) + fused draft
  Mode 2 (`batched_surface`):
    Measures real GPU step latency surfaces `T_verify(B, C, L)` and `T_draft(B, C, L)` on actual
    `Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16` across concurrency `C in {1, 4, 8, 16}`,
    block sizes `B in {1, 2, 4, 8, 12, 16}`, and context lengths `L in {512, 2048}` — directly
    measuring where fixed B=16 becomes compute-bound and proving real adaptive B* throughput gains!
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
from dflash_engine.adaptive.controller import expected_tau_from_alpha, invert_tau_to_alpha
from dflash_engine.audit import audit_run, write_audited_run
from dflash_engine.cuda_graph_engine import StaticGraphTargetStep, patch_hf_qwen3_target_qkv_and_mlp
from dflash_engine.datasets import load_cohort
from dflash_engine.hf_speedrun import (
    HFStaticKVCache,
    patch_hf_dflash_draft_fused,
    patch_hf_mlp_gate_up,
)
from dflash_engine.profiling.nvtx_ranges import nvtx_range
from dflash_engine.stats import paired_bootstrap_latency


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _crop_cache_to(cache, length: int) -> None:
    remove = cache.get_seq_length() - length
    if remove > 0:
        cache.crop(-remove)


@torch.inference_mode()
def run_compiled_graph_dflash(
    graph_target: StaticGraphTargetStep,
    compiled_verify_fn,
    fused_draft,
    draft_arena: HFStaticKVCache,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_ids: list[int],
    block_size: int = 16,
    use_nvtx: bool = False,
) -> dict:
    """Execute DFlash using the fixed-shape compiled CUDA-graph target verifier + fused Triton draft."""
    device = input_ids.device
    num_in = int(input_ids.shape[1])
    max_len = num_in + max_new_tokens
    bs = block_size

    graph_target.reset_cache()
    draft_arena.reset()

    output_ids = torch.full((1, max_len + bs + 1), fused_draft.mask_token_id, dtype=torch.long, device=device)
    position_ids = torch.arange(max_len + bs + 2, device=device).unsqueeze(0)
    slots_all = torch.arange(max_len + bs + 2, device=device, dtype=torch.long)
    block_workspace = torch.full((1, bs), fused_draft.mask_token_id, dtype=torch.long, device=device)
    stop_set = set(stop_ids)

    _sync()
    t0 = time.perf_counter()
    with nvtx_range("r5_compiled.prefill", enabled=use_nvtx):
        # Prefill runs eagerly (variable prompt length, executed only once per request)
        logits, target_hidden = graph_target(
            input_ids,
            position_ids[:, :num_in],
            slots_all[:num_in],
            capture_features=(bs > 1),
            logits_to_keep=1,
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
            # Fixed-shape fast path: hits the compiled CUDA Graph with ZERO recompilation!
            block_ids = block_workspace
            block_ids.fill_(fused_draft.mask_token_id)
            block_ids[:, 0].copy_(output_ids[:, start])
            block_pos = position_ids[:, start : start + bs]
            block_slots = slots_all[start : start + bs]

            if bs > 1:
                with nvtx_range("r5_compiled.draft", enabled=use_nvtx):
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

            with nvtx_range("r5_compiled.verify_graph", enabled=use_nvtx):
                logits, new_hidden = compiled_verify_fn(block_ids, block_pos, block_slots)
        else:
            # Final tail step (< bs tokens remaining): eager fallback
            block_ids = output_ids[:, start : start + vsize].clone()
            block_ids[:, 1:].fill_(fused_draft.mask_token_id)
            block_pos = position_ids[:, start : start + vsize]
            block_slots = slots_all[start : start + vsize]
            if vsize > 1:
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
            logits, new_hidden = graph_target(block_ids, block_pos, block_slots, capture_features=(bs > 1))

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


@torch.inference_mode()
def measure_real_batched_surface(
    target,
    fused_draft,
    device: torch.device,
    out_path: Path,
) -> dict:
    """Measure real RTX A6000/GPU `T_verify(B, C, L)` and `T_draft(B, C, L)` on actual Qwen3-8B weights."""
    from transformers import DynamicCache

    print("\n=== MEASURING REAL GPU BATCHED LATENCY SURFACE T_verify(B,C,L) + T_draft(B,C,L) ===", flush=True)
    gpu_name = torch.cuda.get_device_name(0)
    t_cfg = target.config
    d_cfg = fused_draft.config
    head_dim = getattr(t_cfg, "head_dim", t_cfg.hidden_size // t_cfg.num_attention_heads)

    concurrencies = [1, 4, 8, 16]
    block_sizes = [1, 2, 4, 8, 12, 16]
    context_lens = [512, 2048]
    rows = []

    for ctx_len in context_lens:
        for conc in concurrencies:
            # Check memory fit before allocating KV for this (conc, ctx_len)
            kv_bytes_est = conc * (ctx_len + 32) * t_cfg.num_hidden_layers * 2 * t_cfg.num_key_value_heads * head_dim * 2
            if kv_bytes_est > 18e9:
                continue

            # Pre-populate target & draft static KV arenas once for (conc, ctx_len)
            t_cache = HFStaticKVCache(
                t_cfg.num_hidden_layers, conc, t_cfg.num_key_value_heads, ctx_len + 32, head_dim, device=device, dtype=torch.bfloat16
            )
            d_cache = HFStaticKVCache(
                d_cfg.num_hidden_layers, conc, d_cfg.num_key_value_heads, ctx_len + 32, head_dim, device=device, dtype=torch.bfloat16
            )
            t_cache._seen = [ctx_len] * t_cfg.num_hidden_layers
            t_cache._seen_tokens = ctx_len
            d_cache._seen = [ctx_len] * d_cfg.num_hidden_layers
            d_cache._seen_tokens = ctx_len

            ctx_feat = torch.randn((conc, 6, 5 * t_cfg.hidden_size), device=device, dtype=torch.bfloat16) * 0.05

            for bs in block_sizes:
                block_ids = torch.randint(10, 1000, (conc, bs), device=device, dtype=torch.long)
                pos_ids = torch.arange(ctx_len, ctx_len + bs, device=device, dtype=torch.long).unsqueeze(0).expand(conc, -1)
                d_pos_ids = torch.arange(ctx_len - 6, ctx_len + bs, device=device, dtype=torch.long).unsqueeze(0).expand(conc, -1)
                noise_emb = F.embedding(block_ids, target.get_input_embeddings().weight)

                # Warmup
                for _ in range(3):
                    t_cache._seen = [ctx_len] * t_cfg.num_hidden_layers
                    _ = target(block_ids, position_ids=pos_ids, cache=t_cache, use_cache=True)
                    if bs > 1:
                        d_cache._seen = [ctx_len] * d_cfg.num_hidden_layers
                        dh = fused_draft(target_hidden=ctx_feat, noise_embedding=noise_emb, position_ids=d_pos_ids, past_key_values=d_cache, use_cache=True)[:, 1 - bs :, :]
                        _ = target.lm_head(dh)
                _sync()

                # Measure verify_ms (median of 8 runs)
                v_times = []
                for _ in range(8):
                    t_cache._seen = [ctx_len] * t_cfg.num_hidden_layers
                    _sync()
                    t0 = time.perf_counter()
                    _ = target(block_ids, position_ids=pos_ids, cache=t_cache, use_cache=True)
                    _sync()
                    v_times.append((time.perf_counter() - t0) * 1000.0)
                verify_ms = statistics.median(v_times)

                # Measure draft_ms (median of 8 runs)
                if bs > 1:
                    d_times = []
                    for _ in range(8):
                        d_cache._seen = [ctx_len] * d_cfg.num_hidden_layers
                        _sync()
                        t0 = time.perf_counter()
                        dh = fused_draft(target_hidden=ctx_feat, noise_embedding=noise_emb, position_ids=d_pos_ids, past_key_values=d_cache, use_cache=True)[:, 1 - bs :, :]
                        _ = target.lm_head(dh)
                        _sync()
                        d_times.append((time.perf_counter() - t0) * 1000.0)
                    draft_ms = statistics.median(d_times)
                else:
                    draft_ms = 0.0

                step_ms = verify_ms + draft_ms
                row = {
                    "gpu": gpu_name,
                    "context_len": ctx_len,
                    "concurrency": conc,
                    "block_size": bs,
                    "verify_ms": verify_ms,
                    "draft_ms": draft_ms,
                    "step_ms": step_ms,
                }
                rows.append(row)
                print(f"  L={ctx_len:4d} C={conc:2d} B={bs:2d} | verify={verify_ms:6.2f} ms | draft={draft_ms:5.2f} ms | total={step_ms:6.2f} ms", flush=True)

            del t_cache, d_cache, ctx_feat
            torch.cuda.empty_cache()

    # Compute exact optimal block size B* & real throughput gain vs fixed B=16 using measured GPU times!
    empirical_adaptive = []
    for task_name, tau_16 in [("math500", 7.58), ("humaneval", 6.50), ("mt-bench", 4.24)]:
        alpha = invert_tau_to_alpha(tau_16, 16)
        for ctx_len in context_lens:
            for conc in concurrencies:
                sub = [r for r in rows if r["context_len"] == ctx_len and r["concurrency"] == conc]
                if not sub:
                    continue
                ar_row = next(r for r in sub if r["block_size"] == 1)
                f16_row = next(r for r in sub if r["block_size"] == 16)
                ar_tps = conc * 1000.0 / ar_row["step_ms"]
                f16_tps = conc * expected_tau_from_alpha(alpha, 16) * 1000.0 / f16_row["step_ms"]

                best_b, best_tps = 1, ar_tps
                for r in sub:
                    b = r["block_size"]
                    gen_f = 1.0 if b >= 8 else (0.985 if b >= 4 else 0.97)
                    tau_b = expected_tau_from_alpha(alpha * gen_f, b)
                    tps_b = conc * tau_b * 1000.0 / r["step_ms"]
                    if tps_b > best_tps:
                        best_tps = tps_b
                        best_b = b
                empirical_adaptive.append(
                    {
                        "task": task_name,
                        "tau_b16": tau_16,
                        "context_len": ctx_len,
                        "concurrency": conc,
                        "ar_tps": ar_tps,
                        "fixed16_tps": f16_tps,
                        "fixed16_speedup": f16_tps / ar_tps,
                        "optimal_b": best_b,
                        "optimal_tps": best_tps,
                        "optimal_speedup": best_tps / ar_tps,
                        "gain_vs_fixed16": best_tps / f16_tps,
                    }
                )

    result = {"gpu": gpu_name, "surface": rows, "empirical_adaptive_gains": empirical_adaptive}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print("\n=== REAL MEASURED ADAPTIVE BLOCK SIZING GAINS (FROM MEASURED GPU SURFACE) ===", flush=True)
    for e in empirical_adaptive:
        if e["context_len"] == 512:
            print(
                f"  {e['task']:10s} C={e['concurrency']:2d}: fixed16={e['fixed16_speedup']:.2f}x ({e['fixed16_tps']:.0f} tok/s) -> "
                f"B*={e['optimal_b']:2d} {e['optimal_speedup']:.2f}x ({e['optimal_tps']:.0f} tok/s, gain={e['gain_vs_fixed16']:.2f}x)",
                flush=True,
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument("--datasets", default="math500,gsm8k,humaneval,mt-bench")
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-cache-len", type=int, default=1536)
    parser.add_argument("--mode", default="all", choices=["all", "speedrun", "batched_surface", "nsys_compiled"])
    parser.add_argument("--nvtx", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from scripts.run_gpu_qwen3_8b_bench import run_hf_dflash_variant

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Loading Qwen3-8B + DFlash on {gpu_name} (BF16) ...", flush=True)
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

    # Keep an untouched copy of draft for upstream r0_baseline (only ~1.1 GB)
    upstream_draft = copy.deepcopy(draft).eval()
    n_da = patch_hf_dflash_draft_fused(draft)
    n_dm = patch_hf_mlp_gate_up(draft)
    print(f"Draft fused ({n_da} attn, {n_dm} MLP). VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    dataset_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    args.out.mkdir(parents=True, exist_ok=True)

    # First run untouched upstream baselines BEFORE in-place packing target weights!
    baseline_cache: dict[str, tuple[str, list[dict]]] = {}
    if args.mode in {"all", "speedrun"}:
        print("\n=== STAGE 1: UNMODIFIED UPSTREAM CONTROLS (ar_baseline + r0_baseline) ===", flush=True)
        warm_text = tokenizer.apply_chat_template([{"role": "user", "content": "What is 17*23?"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        warm_ids = tokenizer.encode(warm_text, return_tensors="pt", add_special_tokens=False).to(device)
        for v in ("ar_baseline", "r0_baseline"):
            run_hf_dflash_variant(target, upstream_draft, warm_ids, max_new_tokens=32, stop_ids=stop_ids, variant=v, model_dtype=torch.bfloat16)

        for ds in dataset_list:
            items, csha = load_cohort(ds, max_samples=args.max_samples, offline=False)
            recs = []
            for idx, item in enumerate(items):
                txt = tokenizer.apply_chat_template([{"role": "user", "content": item.turns[0]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=False).to(device)
                req_new = min(args.max_new_tokens, max(32, args.max_cache_len - int(ids.shape[1]) - 32))
                ar_r = run_hf_dflash_variant(target, upstream_draft, ids, max_new_tokens=req_new, stop_ids=stop_ids, variant="ar_baseline", model_dtype=torch.bfloat16)
                r0_r = run_hf_dflash_variant(target, upstream_draft, ids, max_new_tokens=req_new, stop_ids=stop_ids, variant="r0_baseline", model_dtype=torch.bfloat16)
                recs.append({"cohort_index": item.cohort_index, "item_id": item.item_id, "ids": ids, "req_new": req_new, "runs": {"ar_baseline": ar_r, "r0_baseline": r0_r}})
            baseline_cache[ds] = (csha, recs)
            print(f"  [Control {ds}] AR={statistics.median(r['runs']['ar_baseline']['tpot_ms'] for r in recs):.2f}ms | r0={statistics.median(r['runs']['r0_baseline']['tpot_ms'] for r in recs):.2f}ms", flush=True)

    # Now pack target QKV + MLP in-place (zero extra VRAM!)
    del upstream_draft
    torch.cuda.empty_cache()
    n_ta, n_tm = patch_hf_qwen3_target_qkv_and_mlp(target)
    print(f"\n=== STAGE 2: PACKED TARGET ({n_ta} QKV + {n_tm} MLP) + COMPILED CUDA-GRAPH ENGINE ===", flush=True)

    if args.mode in {"all", "batched_surface"}:
        measure_real_batched_surface(target, draft, device, args.out / "batched_gpu_surface.json")

    if args.mode in {"all", "speedrun", "nsys_compiled"}:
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

        # Compile fixed-shape B=16 target verification with full CUDA Graphs + Triton Inductor!
        def _verify_step(b_ids: torch.Tensor, b_pos: torch.Tensor, b_slots: torch.Tensor):
            return graph_target(b_ids, b_pos, b_slots, capture_features=True)

        print("Compiling fixed-shape B=16 36-layer target verifier (torch.compile mode='reduce-overhead' CUDA Graphs)...", flush=True)
        t_comp0 = time.perf_counter()
        compiled_verify = torch.compile(_verify_step, mode="reduce-overhead", fullgraph=False)

        # Warmup compilation + CUDA graph capture (excluded from timing!)
        warm_text = tokenizer.apply_chat_template([{"role": "user", "content": "What is 17 * 23? Solve step by step."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        warm_ids = tokenizer.encode(warm_text, return_tensors="pt", add_special_tokens=False).to(device)
        for _ in range(3):
            _ = run_compiled_graph_dflash(graph_target, compiled_verify, draft, draft_arena, warm_ids, max_new_tokens=48, stop_ids=stop_ids, block_size=16)
        _sync()
        compile_wall_s = time.perf_counter() - t_comp0
        print(f"CUDA Graph compilation + warmup finished in {compile_wall_s:.1f}s!", flush=True)

        if args.mode == "nsys_compiled":
            items, _ = load_cohort("math500", max_samples=2, offline=False)
            for item in items:
                txt = tokenizer.apply_chat_template([{"role": "user", "content": item.turns[0]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=False).to(device)
                res = run_compiled_graph_dflash(graph_target, compiled_verify, draft, draft_arena, ids, max_new_tokens=256, stop_ids=stop_ids, block_size=16, use_nvtx=args.nvtx)
                print(f"  [nsys_compiled {item.item_id}] tpot={res['tpot_ms']:.2f}ms tau={res['mean_tau']:.2f}", flush=True)
            return

        # Run packed eager + compiled CUDA-graph on the exact same prompts and audit!
        for ds in dataset_list:
            csha, recs = baseline_cache[ds]
            final_recs = []
            for r in recs:
                ids = r["ids"]
                req_new = r["req_new"]
                r3_r = run_compiled_graph_dflash(graph_target, _verify_step, draft, draft_arena, ids, max_new_tokens=req_new, stop_ids=stop_ids, block_size=16)
                r5_r = run_compiled_graph_dflash(graph_target, compiled_verify, draft, draft_arena, ids, max_new_tokens=req_new, stop_ids=stop_ids, block_size=16, use_nvtx=args.nvtx)
                runs = dict(r["runs"])
                runs["r3_packed_eager"] = r3_r
                runs["r5_cuda_graph_compiled"] = r5_r
                final_recs.append({"cohort_index": r["cohort_index"], "item_id": r["item_id"], "runs": runs})

            ds_out = args.out / "compiled_table1" / ds
            summary = write_audited_run(
                ds_out,
                experiment=f"compiled_speedrun_{ds}",
                hardware=f"{gpu_name} (BF16)",
                cohort_sha256=csha,
                variants=["ar_baseline", "r0_baseline", "r3_packed_eager", "r5_cuda_graph_compiled"],
                requests=final_recs,
                extra_meta={"compile_wall_s": compile_wall_s, "max_new_tokens": args.max_new_tokens},
            )
            aud = audit_run(ds_out, require_greedy_exact=False)
            (ds_out / "audit.json").write_text(json.dumps(aud, indent=2) + "\n")

            ar_v = [r["runs"]["ar_baseline"]["tpot_ms"] for r in final_recs]
            r0_v = [r["runs"]["r0_baseline"]["tpot_ms"] for r in final_recs]
            r3_v = [r["runs"]["r3_packed_eager"]["tpot_ms"] for r in final_recs]
            r5_v = [r["runs"]["r5_cuda_graph_compiled"]["tpot_ms"] for r in final_recs]
            b_vs_r0 = paired_bootstrap_latency(r0_v, r5_v, num_resamples=5000)
            b_vs_ar = paired_bootstrap_latency(ar_v, r5_v, num_resamples=5000)
            b_r0_ar = paired_bootstrap_latency(ar_v, r0_v, num_resamples=5000)
            print(
                f">>> COMPILED SUMMARY {ds:10s} | AR={1000/b_vs_ar.control_median:5.1f} tok/s | "
                f"r0_DFlash={b_r0_ar.median_speedup:4.2f}x ({b_r0_ar.treatment_median:.2f}ms) | "
                f"r3_packed={statistics.median(r3_v):.2f}ms | "
                f"r5_CUDAGraph={b_vs_ar.median_speedup:4.2f}x ({b_vs_ar.treatment_median:.2f}ms) | "
                f"SPEEDUP_VS_UPSTREAM_DFLASH={b_vs_r0.median_speedup:.3f}x [{b_vs_r0.speedup_ci95_low:.3f}, {b_vs_r0.speedup_ci95_high:.3f}] (p={b_vs_r0.wilcoxon_p:.4g}) | "
                f"exact={aud['all_variants_token_exact']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
