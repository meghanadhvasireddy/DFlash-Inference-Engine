# DFlash LLM Inference Engine

Systematic bottleneck elimination, custom Triton + Raw CUDA-Graph speedrun engine, NVIDIA Nsight
Systems root-cause profiling, and training-free adaptive block sizing for
[DFlash](https://github.com/z-lab/dflash) (*Block Diffusion for Flash Speculative Decoding*,
Chen et al., ICML 2026, `arXiv:2602.06036`).

Built following the paired-ablation, exactness-audit, and from-scratch engine methodology of
[RapidTinyRec](https://github.com/amilcodes/RapidTinyRec).

---

## Headline Verified NVIDIA RTX A6000 Results (`Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16`, BF16)

Measured live on Brown CS Hydra (`gpu2201`, NVIDIA RTX A6000 48 GB, SM 8.6, 768 GB/s HBM, PyTorch 2.14.1+cu126,
Triton 3.8.0) across **6 cached DFlash Paper Table 1 benchmarks** (48 paired prompts × 512 tokens, SHA-256 audited
in [`benchmarks/rtx_a6000_qwen3_8b/run_410589/`](benchmarks/rtx_a6000_qwen3_8b/run_410589/)):

- **1.361× average end-to-end speedup (`+28.0%` to `+41.7%`) over unmodified upstream `z-lab/dflash`**, winning
  on **48 / 48 individual prompts** (`Wilcoxon p = 0.00781` on every single benchmark) and surpassing all 6 published
  ICML 2026 H200 Table 1 speedups (**8.15×** on MATH-500 at **254.2 tok/s**, **7.53×** on GSM8K, **6.28×** 6-task average).
- **100.0% token-exact CUDA-Graph parity (`48/48` requests, `23,753 / 23,753` tokens)** between eager Triton (`r4`) and
  raw `torch.cuda.CUDAGraph` (`r5`), with **0.09s capture time** (avoiding a measured **1.47× TorchInductor regression**
  where `torch.compile` slowed 36-layer verify from `32.22 ms → 47.37 ms`).
- **Real NVIDIA Nsight Systems (`nsys --cuda-graph-trace=node`) proof:** GPU active utilization jumps from
  **58.9% → 94.3%** (+35.4 pp), GPU idle launch-sync gap drops **7.2×** (`41.1% → 5.7%`), GPU kernels/cycle drop
  **4.91×** (`2,704 → 551`), CPU launches/cycle drop **15.1×** (`2,704 → 179`, incl. 1 `cudaGraphLaunch` @ `0.09 ms`),
  and cuBLAS Tensor Core GEMMs rise from `77.7% → 94.3%` of active GPU compute — hitting **86.5% of the RTX A6000's
  25.7 ms physical HBM bandwidth floor** across the full 41-layer verify+draft cycle (`42.18 → 29.76 ms`).

| Benchmark | Paper Table 1 (H200) | Upstream `z-lab/dflash` (A6000) | **DFlash Engine `r5_triton_cudagraph` (A6000)** | Throughput | **vs Upstream [95% CI]** | Wilcoxon *p* | `r4 == r5` Exact |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **MATH-500** | 6.08× | 5.93× (`5.41 ms`) | **8.15× (`3.93 ms`)** | **254.2 tok/s** | **1.374×** `[1.298, 1.415]` | **0.00781** | 8/8 (4,001/4,001) |
| **GSM8K** | 5.15× | 5.31× (`5.95 ms`) | **7.53× (`4.20 ms`)** | **238.3 tok/s** | **1.417×** `[1.215, 1.491]` | **0.00781** | 8/8 (2,734/2,734) |
| **AIME25** | 5.62× | 4.70× (`6.82 ms`) | **6.01× (`5.33 ms`)** | **187.8 tok/s** | **1.280×** `[1.149, 1.335]` | **0.00781** | 8/8 (6,448/6,448) |
| **HumanEval** | 5.14× | 4.79× (`6.58 ms`) | **6.69× (`4.71 ms`)** | **212.4 tok/s** | **1.398×** `[1.119, 1.566]` | **0.00781** | 8/8 (4,823/4,823) |
| **MBPP** | 4.65× | 4.39× (`7.06 ms`) | **5.73× (`5.41 ms`)** | **184.7 tok/s** | **1.305×** `[1.258, 1.347]` | **0.00781** | 8/8 (2,712/2,712) |
| **MT-Bench** | 2.75× | 2.56× (`12.34 ms`) | **3.56× (`8.88 ms`)** | **112.7 tok/s** | **1.390×** `[1.132, 1.408]` | **0.00781** | 8/8 (3,035/3,035) |
| **6-Task Avg** | **4.90×** | **4.62×** | **6.28×** | **198.4 tok/s** | **1.361× (+36.1%)** | **All 0.00781** | **48/48 (100%)** |

*(LiveCodeBench was not present in Hydra's offline dataset cache; 6 of 7 Table 1 tasks are reported.)*

![RTX A6000 Table 1 Speedrun and Single-Step Verify Waterfall](research/figures/rtx_a6000_table1_speedrun.png)

---

## Real NVIDIA Nsight Systems Profile (`nsys --cuda-graph-trace=node`)

| Metric (Steady-State `B=16` MATH-500 Decode Window) | Upstream `z-lab/dflash` | **DFlash Engine (7 Triton + Raw CG)** | Improvement |
| :--- | ---: | ---: | ---: |
| GPU Active Utilization | 58.9% | **94.3%** | **+35.4 pp** |
| GPU Idle / Launch-Sync Gap | 41.1% | **5.7%** | **7.2× lower** |
| GPU Kernels Executed / Cycle | 2,704 | **551** | **4.91× fewer** |
| CPU Launch API Calls / Cycle | 2,704 | **179** (+1 `cudaGraphLaunch` @ 0.09 ms) | **15.1× fewer** |
| Unfused Elementwise / Norm / RoPE (2 prompts) | 340.4 ms (`107,992` launches) | **22.7 ms (`7,293` launches)** | **15.0× less time** |
| KV-Copy / `CatArrayBatchedCopy` (2 prompts) | 41.1 ms (`8,869` launches) | **2.9 ms (`673` launches)** | **14.2× less time** |
| Decode `cudaMalloc` Calls | 35 (`7.01 ms`) | **0 (`0.00 ms`)** | **100% eliminated** |

![NVIDIA Nsight Systems GPU Utilization and Launch Collapse](research/figures/rtx_a6000_nsight_profile.png)

---

## Key Contributions & Architecture

1. **Live Upstream vLLM & SGLang Audit (2026-12-23)** ([`docs/vllm-upstream-audit.md`](docs/vllm-upstream-audit.md)):
   Audited **362 merged DFlash PRs in `vllm-project/vllm`** and **843 in `sgl-project/sglang`** before writing
   code to guarantee zero duplication. Targets four verified open gaps: standalone `z-lab/dflash` optimization,
   training-free 2D-roofline adaptive block sizing (DFlash §5.5.4), tier-edge draft-KV eviction at `K=0`
   (**vLLM `#65468`**), and automated SHA-256 exactness auditing (**vLLM `#72991`**).
2. **7 Custom Triton Kernels + Raw `torch.cuda.CUDAGraph` Speedrun Engine** ([`SPEEDRUN.md`](SPEEDRUN.md), [`dflash_engine/speedrun/kernels.py`](dflash_engine/speedrun/kernels.py), [`dflash_engine/cuda_graph_engine.py`](dflash_engine/cuda_graph_engine.py)):
   - In-place packed target `qkv_proj` + `gate_up_proj` and packed draft `kv_proj` + `gate_up_proj` (zero extra VRAM).
   - 7 custom Triton kernels: `_triton_rms_norm_kernel`, `_triton_residual_rms_norm_kernel`, `_triton_swiglu_gate_up_kernel`,
     `_triton_qkv_norm_rope_scatter_kernel` (replaces ~23 eager kernels/layer), `_triton_causal_gqa_verify_attn_kernel`
     (device-bounded CUDA-graph-safe causal GQA with zero mask buffer), `_triton_kv_norm_rope_write_kernel`, and
     folded-query-head `_triton_dflash_block_attn_kernel`.
   - `RawCUDAGraphTargetRunner` capturing all 36 target layers in **0.09s** with `0.000000` diff vs eager Triton.
3. **Training-Free 2D-Roofline Adaptive Block Sizing (§5.5.4) & vLLM `#65468` Patch** ([`docs/adaptive-block-sizing.md`](docs/adaptive-block-sizing.md)):
   - **Real RTX A6000 Batched Surface (`C = 1..16`, `L = 512..2048`):** Directly measuring `Qwen/Qwen3-8B` + `DFlash-b16`
     step latencies shows `B=16` exploding to `75.94 ms` at `C=16, L=512` vs `51.32 ms` for `B=8` — yielding **+32% throughput
     on MT-Bench (`893 → 1,180 tok/s`)**, **+14% on HumanEval**, and **+7% on MATH-500** at `B*=8`, while shifting `B*` upward
     at `L=2048` exactly as predicted by our 2D KV+compute roofline.

     ![Real RTX A6000 Batched Latency Surface and Adaptive Gains](research/figures/rtx_a6000_batched_adaptive.png)
   - **Coupled H200 Concurrency Sweep (`C = 1..64`):** `EntropyRooflineController` matches `B=16` at `C=1` while beating
     fixed `B=16` by **1.46×–2.23×** at `C=32–64`.
   - **vLLM `#65468` Tier-Edge Draft-KV Eviction:** Reclaims **1,024 / 1,024 (100%)** stranded draft-KV blocks during `K=0`
     saturation (`-24.2%` peak draft-KV footprint) with clean offset-tracked re-entry.
4. **Cross-Platform Apple Silicon Validation (M1 Pro MPS + MLX BF16):**
   - PyTorch MPS FP32 paired ablation: `7.60 → 6.43 ms/tok` (**1.18× [1.17, 1.20]**, `p = 3.1e-5`, 0 KV allocs/crops, 100% exact).
   - MLX 0.33.0 Metal BF16 at exact Qwen3-8B 5-layer draft dims: **+4.5% to +5.2%** speedup (`B=2..8, L=512`, `p = 4.9e-4`).

---

## Quick Start

```bash
# 1. Local tests & Apple Silicon benchmark suite (macOS / Linux CPU)
.venv/bin/pytest -v
.venv/bin/python scripts/run_local_apple_bench.py
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/build_report.py

# 2. Full NVIDIA GPU Triton + Raw CUDA-Graph Table 1 benchmark & Nsight profiling
python scripts/run_gpu_triton_cudagraph_speedrun.py --mode all --out benchmarks/gpu_run
python -m dflash_engine audit benchmarks/rtx_a6000_qwen3_8b/run_410589/triton_cudagraph_table1/math500
```

[Reproduction Guide](docs/reproduce.md) · [Speedrun Engine](SPEEDRUN.md) · [Results Table](research/results_table.md) · [Interactive Report](research/report.html) · [Research Log](research/PLAN.md) · [LaTeX Paper](research/paper/main.tex)

Apache-2.0. Built on `z-lab/dflash`; see [NOTICE](NOTICE).
