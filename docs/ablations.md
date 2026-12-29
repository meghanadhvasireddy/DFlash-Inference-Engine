# Bottleneck Taxonomy & Paired-Ablation Protocol

Every rung in `dflash_engine/ablations/` isolates a single structural bottleneck observed directly
in upstream `z-lab/dflash/dflash/model.py` (655 LOC) and `dflash/model_mlx.py` (904 LOC).

## Upstream Bottlenecks Identified in Source Code

| Rung | Module | Upstream Bottleneck in `z-lab/dflash` | DFlash Engine Mechanism | Exactness Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| `r0_baseline` | `ablations/baseline.py` | Faithful eager reference (`output_hidden_states=True`, `DynamicCache` concat+crop, 4 K/V GEMMs, `.item()` syncs) | Control baseline | Exact reference |
| `r1_layer_hooks` | `ablations/layer_hooks.py` | `output_hidden_states=True` retains all 37 target layer tensors on GPU every step | Forward hooks on ONLY `target_layer_ids = [1, 9, 17, 25, 33]` + reusable decode scratch buffer | Bitwise / Token exact |
| `r2_static_kv` | `ablations/static_kv_arena.py` | `DynamicCache.update` (`torch.cat`) + `.crop(-remove)` reallocates & copies KV across 41 layers every step; draft cache writes ephemeral noise KV then crops it away | Pre-allocated contiguous KV arenas `[L, B, H_kv, max_len, D]` with O(1) pointer rollback & non-polluting adjacent ephemeral noise KV | Bitwise / Token exact |
| `r3_fused_kv_proj` | `ablations/fused_kv_proj.py` | 4 separate linear GEMMs (`k_proj(ctx)`, `k_proj(noise)`, `v_proj(ctx)`, `v_proj(noise)`) + 2 `torch.cat` ops per draft layer | Packed `[W_k; W_v]` single GEMM over `[ctx; noise]` + native GQA SDPA (no `repeat_interleave` KV expansion) | Token exact (FP32 max diff < 1e-5) |
| `r4_zero_sync` | `ablations/zero_sync_verify.py` | Per-step `.item()` host stalls for `acceptance_length` and `stop_indices` | Pure-tensor GPU greedy & rejection verification + masked device-side ring commit | Bitwise / Token exact |
| `r5_compiled_graph` | `ablations/compiled_graph.py` | ~450 tiny eager kernel launches per verify+draft cycle | `torch.compile(mode="reduce-overhead")` + bucketed `CUDAGraph` replay for `B ∈ {2,4,8,12,16}` | Token exact |
| `speedrun` | `speedrun/{model,kernels,engine}.py` | Unpacked target QKV / Gate-Up + separate RMSNorm/RoPE/KV-write launches | Packed target `qkv_proj` & `gate_up_proj`, Triton fused QK-norm+RoPE+KV-write, folded-query-head non-causal block attention | Token exact |

## Paired Measurement Protocol

1. **Deterministic cohort hashing**: Prompts are shuffled with `random.Random(42)` (matching `z-lab/dflash/benchmark.py`) and hashed with SHA-256 before measurement.
2. **Alternating execution order**: Within each prompt index `i`, variants execute in forward order on even `i` and reverse order on odd `i` to cancel thermal or frequency throttling bias.
3. **Excluded warmup**: Warmup iterations (and CUDA graph capture / `torch.compile` compilation) are executed prior to timing and logged separately.
4. **Independent post-hoc audit**: `dflash_engine audit` independently checks SHA-256 manifests, recomputes median & p95 TPOT to `1e-12` relative tolerance, verifies 100% token-for-token greedy parity across every variant, and computes 10,000-resample paired bootstrap 95% CIs and Wilcoxon signed-rank p-values.
