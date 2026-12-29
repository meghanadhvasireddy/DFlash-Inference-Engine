# NVIDIA Nsight Systems (`nsys`) & Nsight Compute (`ncu`) Profiling Methodology

DFlash Engine instruments both the standalone engine and GPU benchmarks with zero-overhead NVTX
ranges (`dflash_engine/profiling/nvtx_ranges.py`) and ships an automated `nsys stats` bottleneck
classifier (`dflash_engine/profiling/nsys_analyzer.py`).

## NVTX Range Hierarchy
- `speedrun.prefill` / `r0_baseline.prefill`: target prompt prefill + context feature capture.
- `speedrun.draft_b{B}`: 5-layer parallel block-diffusion draft forward + `lm_head` argmax.
- `speedrun.verify_b{B}`: 36-layer target verification forward + acceptance prefix scan + KV rollback.

## Distinguishing GPU Work from Host Launch/Sync Gaps

Following RapidTinyRec's profiling discipline, wall-clock step time is decomposed into:
1. **Active GPU kernel buckets** (from `cuda_gpu_kern_sum`):
   - `gemm`: cuBLAS/CUTLASS linear projections (`qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`, `lm_head`).
   - `attention`: FlashAttention / FlashInfer / SDPA / `_triton_dflash_block_attn_kernel`.
   - `kv_memory`: `CatArrayBatchedCopy`, `DynamicCache` concat/crop copies, scatter KV writes.
   - `norm_rope`: RMSNorm, `rotate_half`, elementwise SiLU/mul glue.
   - `verify_sample`: argmax, cumprod, topk, rejection sampling.
2. **Host-sync & launch idle gap** (wall time minus active GPU time, cross-checked against `cuda_api_sum`):
   - `cudaStreamSynchronize` and `cudaMemcpyDtoH` stalls triggered by `.item()` inside the decode loop.
   - Host Python dispatch bubbles between ~450 small eager kernels per step.

## Commands

```bash
# Capture nsys traces & automated JSON bottleneck breakdown on NVIDIA GPU:
./scripts/run_nsight_profile.sh

# Analyze any existing nsys CSV export offline:
python -m dflash_engine nsys-analyze \
  --kern-csv results/nsight_profile/r0_baseline_kern.csv \
  --api-csv  results/nsight_profile/r0_baseline_api.csv \
  --out      results/nsight_profile/r0_baseline_breakdown.json
```
