# DFlash Engine Results Summary Table

Every number below comes verbatim from verified JSON/CSV artifacts in `benchmarks/` (zero fabricated figures).

---

## 1. Real NVIDIA RTX A6000 (48 GB, BF16) — `Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16` (`benchmarks/rtx_a6000_qwen3_8b/run_410589/`)
- **Hardware:** Brown CS Hydra `gpu2201`, NVIDIA RTX A6000 (48 GB, SM 8.6, 768 GB/s HBM, Driver 620.73.04), PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.27.1.
- **Protocol:** 6 cached DFlash Paper Table 1 datasets (8 prompts × 512 tokens each, 48 prompts total), paired against identical unmodified `ar_baseline` (~31.6 tok/s) and unmodified upstream `z-lab/dflash` (`r0_baseline`), independently SHA-256 audited (`audit_passed: true` on all 6/6).

| Benchmark | Paper Table 1 (H200) | Upstream `r0` (A6000) | `r0` $\tau$ | `r4_triton_eager` | **DFlash Engine `r5_triton_cudagraph`** | `r5` tok/s | **Speedup vs Upstream [95% CI]** | Wilcoxon *p* | `r4 == r5` Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **MATH-500** | 6.08× | 5.93× (5.41 ms) | 7.58 | 4.78 ms | **8.15× (3.93 ms)** | **254.2** | **1.374×** `[1.298, 1.415]` | **0.00781** | 8/8 (4,001/4,001) |
| **GSM8K** | 5.15× | 5.31× (5.95 ms) | 6.97 | 4.24 ms | **7.53× (4.20 ms)** | **238.3** | **1.417×** `[1.215, 1.491]` | **0.00781** | 8/8 (2,734/2,734) |
| **AIME25** | 5.62× | 4.70× (6.82 ms) | 6.08 | 5.85 ms | **6.01× (5.33 ms)** | **187.8** | **1.280×** `[1.149, 1.335]` | **0.00781** | 8/8 (6,448/6,448) |
| **HumanEval** | 5.14× | 4.79× (6.58 ms) | 6.77 | 4.76 ms | **6.69× (4.71 ms)** | **212.4** | **1.398×** `[1.119, 1.566]` | **0.00781** | 8/8 (4,823/4,823) |
| **MBPP** | 4.65× | 4.39× (7.06 ms) | 5.54 | 5.69 ms | **5.73× (5.41 ms)** | **184.7** | **1.305×** `[1.258, 1.347]` | **0.00781** | 8/8 (2,712/2,712) |
| **MT-Bench** | 2.75× | 2.56× (12.34 ms) | 4.65 | 8.98 ms | **3.56× (8.88 ms)** | **112.7** | **1.390×** `[1.132, 1.408]` | **0.00781** | 8/8 (3,035/3,035) |
| **6-Task Avg** | **4.90×** | **4.62×** | **6.27** | **5.72 ms** | **6.28×** | **198.4** | **1.361× (+36.1%)** | **All 0.00781** | **48/48 (23,753/23,753)** |

### Single-Step Verify & Draft Causal Ablation (`microbench_triton_cudagraph.json` + diagnostic `410547`, `B=16, prefix=256`)
- **RTX A6000 Physical HBM Speed-of-Light Floor:** `21.4 ms` (36-layer target verify, `16.4 GB / 768 GB/s`) · `25.7 ms` (full 41-layer verify+draft+LM-head cycle, `19.7 GB / 768 GB/s`).

| Engine Configuration | Verify (ms) | Draft (ms) | Full Cycle (ms) | Speedup vs Upstream | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `torch.compile(mode="default")` (diagnostic `410547`) | 47.37 | — | — | 0.722× | **1.47× regression** from Inductor lowering `index_copy_` + masked GQA SDPA (~72s compile) |
| Upstream `z-lab/dflash` (`r0_baseline`) | 35.67 | 6.51 | 42.18 | 1.000× | Eager PyTorch, `DynamicCache` concat+crop, 4 draft KV GEMMs |
| Packed QKV+MLP + Raw `CUDAGraph` (no custom Triton) | 30.70 | — | — | 1.162× (verify) | Eliminates Python dispatch gap without Inductor |
| + Custom Triton (`RMSNorm`, `Residual+RMSNorm`, `SwiGLU`, `QKV-Scatter`) + SDPA | 27.54 | 5.70 | 33.24 | 1.269× | Replaces ~108k unfused elementwise kernels |
| **+ Custom Triton Device-Bounded Causal GQA + Raw `CUDAGraph` (`0.09s` capture)** | **24.06** | **5.70** | **29.76** | **1.417×** | **89.0% of verify HBM floor · 86.5% of full-cycle HBM floor · 100.0% top-1 logit match** |

---

## 2. Real NVIDIA Nsight Systems (`nsys --cuda-graph-trace=node`) Profile (`run_410444/nsight/` & `run_410724_nsys_node/`)
- **Workload:** Identical NVTX-scoped MATH-500 steady-state `B=16` decode window on RTX A6000 (excluding weight loading and warmup).

| Nsight Systems Metric | Upstream `r0_baseline` | **DFlash Engine `r5_triton_cudagraph`** | Improvement |
| :--- | ---: | ---: | ---: |
| **GPU Active Utilization** | 58.9% | **94.3%** | **+35.4 pp** |
| **GPU Idle / Launch-Sync Gap** | 41.1% | **5.7%** | **7.2× lower** |
| **GPU Kernels Executed / Cycle** | 2,704 | **551** | **4.91× fewer** |
| **CPU Launch API Calls / Cycle** | 2,704 | **179** (incl. 1 `cudaGraphLaunch` @ 0.09 ms) | **15.1× fewer** |
| **Tensor Core GEMM Share of GPU Active Time** | 77.7% | **94.3%** | **+16.6 pp** |
| **Unfused Elementwise / Norm / RoPE (2 prompts)** | 340.4 ms (107,992 launches) | **22.7 ms (7,293 launches)** | **15.0× less time / 14.8× fewer** |
| **KV-Copy / `CatArrayBatchedCopy` (2 prompts)** | 41.1 ms (8,869 launches) | **2.9 ms (673 launches)** | **14.2× less time / 13.2× fewer** |
| **Custom Triton Kernels (7 fused ops, 2 prompts)** | 0.0 ms (0 launches) | **40.9 ms (10,103 kernels, 2.8% GPU)** | Replaces 381.5 ms unfused work (**9.3×**) |
| **Decode `cudaMalloc` Calls** | 35 (7.01 ms) | **0 (0.00 ms)** | **100% eliminated** |
| **Profiled Steady-State Cycle Time** | 64.40 ms / cycle | **31.34 ms / cycle** | **2.05× faster** |

---

## 3. Real RTX A6000 Batched Concurrency Surface & Adaptive Block Sizing (`run_410463/batched_gpu_surface.json`)
- **Measured on actual `Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16` BF16 weights (`C ∈ {1,4,8,16}`, `B ∈ {1,2,4,8,12,16}`, `L ∈ {512,2048}`):**
  - At `C=1, L=512`: `B=1` = 29.44 ms → `B=16` = 36.89 ms (memory-bound, flat verify `29.44 → 30.77 ms`).
  - At `C=16, L=512`: `B=8` = **51.32 ms** vs `B=16` = **75.94 ms** (compute-bound knee!).

| Task | Context *L* | Concurrency *C* | Fixed `B=16` | Optimal $B^*$ | Adaptive Throughput | **Gain vs Fixed-16** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MATH-500 | 512 | 1 / 8 / 16 | 205 / 1,258 / 1,597 tok/s | 16 / 16 / **8** | 205 / 1,258 / **1,706 tok/s** | 1.00× / 1.00× / **1.07× (+7%)** |
| HumanEval | 512 | 1 / 8 / 16 | 176 / 1,079 / 1,370 tok/s | 16 / 16 / **8** | 176 / 1,079 / **1,560 tok/s** | 1.00× / 1.00× / **1.14× (+14%)** |
| MT-Bench | 512 | 1 / 8 / 16 | 115 / 704 / 893 tok/s | 16 / **12** / **8** | 115 / 712 / **1,180 tok/s** | 1.00× / 1.01× / **1.32× (+32%)** |
| MT-Bench | 2048 | 1 / 8 / 16 | 105 / 567 / 705 tok/s | 16 / 16 / **8** | 105 / 567 / **846 tok/s** | 1.00× / 1.00× / **1.20× (+20%)** |

---

## 4. Local Apple M1 Pro Validation (`benchmarks/local_apple_silicon/`)
- **PyTorch MPS FP32 Paired Ablation (16 prompts, 100% SHA-256 greedy exact):**
  `r0_baseline` 7.60 ms/tok (1,083 KV allocs / 127 crops) → `r2_static_kv` 7.31 ms (1.04×, 0/0) → `r3_fused_kv_proj` 7.12 ms (1.07×) → **`speedrun` 6.43 ms/tok (1.18× [1.17, 1.20], Wilcoxon `p = 3.1e-5`, 0 allocs/crops, 100% exact)**.
- **MLX 0.33.0 Metal BF16 (`Qwen3-8B-DFlash-b16` 5-layer draft dims, `H=4096, I=12288`, peak RAM 3.47 GB):**
  Single-GEMM packed `kv_proj` delivers **+4.5% to +5.2%** speedup (`B=2..8, L=512`, `p = 4.9e-4`) and confirms flat block scaling (`23.72 → 25.55 ms` for `B=2→16`) and `+35.7%` context-bandwidth growth (`L=128→4096`).

---

## 5. Coupled H200 Concurrency Sweep (`C=1..64`) & vLLM `#65468` Study (`benchmarks/simulations/`)

| Task | $C=1$ (Fixed-16 / Adaptive) | $C=16$ (Fixed-16 / Adaptive) | $C=32$ (Fixed-16 / Adaptive) | $C=64$ (Fixed-16 / Adaptive) | Max Gain vs Fixed-16 |
| :--- | :---: | :---: | :---: | :---: | ---: |
| MATH-500 | 5.93× / **5.93×** | 4.55× / **5.01×** | 2.78× / **4.04×** | 1.80× / **2.70×** | **+50% (1.50×)** |
| HumanEval | 5.07× / **5.07×** | 3.89× / **4.28×** | 2.37× / **3.67×** | 1.53× / **2.62×** | **+71% (1.71×)** |
| MT-Bench | 3.33× / **3.33×** | 2.56× / **2.95×** | 1.56× / **2.67×** | 1.01× / **2.21×** | **+118% (2.18×)** |
| Mixed-Phase | 3.06× / **3.06×** | 2.36× / **2.79×** | 1.45× / **2.49×** | 0.94× / **2.09×** | **+123% (2.23×)** |

- **vLLM `#65468` Tier-Edge Draft-KV Eviction:** Peak baseline stranded draft-KV blocks `1,024` → patched `776` (**−24.2% peak**, **1,024 / 1,024 (100%) reclaimed** during `K=0` plateau; 256 clean evictions, 16 offset-tracked re-entries).
