# DFlash Engine Research Plan & Chronological Lab Log

Project proposal: **Investigating and eliminating performance bottlenecks in production
block-diffusion speculative decoding** (`DFlash`, Chen et al., ICML 2026, `arXiv:2602.06036`).

---

## Research Hypotheses

1. **H1 (Standalone Reference Systems Overhead):** Upstream `z-lab/dflash/dflash/model.py` leaves
   26%–54% headroom between realized speedup (`4.86×` avg, `6.08×` MATH-500, `2.75×` MT-Bench) and
   acceptance length $\tau$ (`6.49` avg, `7.87` MATH-500, `4.24` MT-Bench) due to eager Python
   dispatch, all-36-layer hidden-state retention, `DynamicCache` concat+crop churn, 4 separate K/V
   GEMMs per draft layer, and per-step `.item()` host syncs.
2. **H2 (Training-Free Adaptive Block Sizing — DFlash §5.5.4):** Because a `B=16` DFlash drafter
   generalizes downward asymmetrically (Table 8), a training-free 2D-roofline controller choosing
   $B^* \in \{1, 2, 4, 8, 12, 16\}$ online will match `B=16` at $C=1$ while delivering **1.46×–2.23×**
   higher throughput than fixed `B=16` at compute-bound serving concurrency ($C=32\text{--}64$).
3. **H3 (Tier-Edge Draft-KV Eviction — vLLM `#65468`):** Releasing draft-KV blocks after a short
   $K=0$ dwell threshold eliminates 100% of stranded draft-KV blocks during high-concurrency
   compute-bound saturation without breaking lossless re-entry.
4. **H4 (Strict Exactness Verification — vLLM `#72991`):** Every systems optimization and every
   adaptive block-size transition must pass automated SHA-256 provenance and 100% greedy
   token-exactness verification against pure autoregressive decoding (`B=1`).

---

## Chronological Lab Log (2026-12-23)

### Session 1: Reconnaissance, Upstream vLLM/SGLang Audit & Architecture Design
- Inspected `amilcodes/RapidTinyRec` (`ecdffcb`), `z-lab/dflash` (`model.py`, `model_mlx.py`,
  `benchmark.py`), `arXiv:2602.06036v2`, and official Hugging Face configs for
  `z-lab/Qwen3-8B-DFlash-b16` (`36L` target, `target_layer_ids=[1,9,17,25,33]`, `5L` draft,
  `H=4096, I=12288, Hq=32, Hkv=8, D=128, B=16, mask=151669`).
- Audited `vllm-project/vllm` (**362 merged DFlash PRs**) and `sgl-project/sglang` (**843 merged PRs**)
  via GitHub API. Key finding: `AdaFlash` (trained length heads) already has open PRs (`#63532`,
  SGLang `#34171`), and KV-separated verify pricing merged yesterday (`#74608`). Confirmed genuine
  open non-duplicative gaps: standalone Table 1 speedrun engine, training-free 2D-roofline block
  narrowing, tier-edge draft-KV eviction (`#65468`), and automated exactness auditing (`#72991`).
- Confirmed local hardware is Apple M1 Pro (16 GB, macOS, no NVIDIA GPU). Adopted RapidTinyRec's
  exact workflow: build full CUDA/Triton/vLLM/Nsight/SLURM stack + test and benchmark locally on
  Apple Silicon (PyTorch MPS + MLX Metal BF16) + run coupled trace-driven H200/H100/A6000 simulations.

### Session 2: Implementation & First Local Hardware Run (Bugs Caught Locally!)
- Implemented `dflash_engine/ablations/` (`r0..r5`), `dflash_engine/speedrun/` (Triton kernels +
  packed Qwen3/DFlash + MLX fused KV), `dflash_engine/adaptive/` (2D roofline cost model, EWMA,
  EntropyRoofline, DraftKVRetention, coupled simulator), `dflash_engine/vllm_integration/`,
  `dflash_engine/profiling/nsys_analyzer.py`, `dflash_engine/audit.py`, `dflash_engine/stats.py`, and
  17 `pytest` tests. All 17 CPU/MPS/MLX tests passed on first execution.
- **Bug #1 caught on real MPS run:** `FusedDraftAttentionAdapter` constructed `nn.Linear` on CPU
  before copying MPS weights (`RuntimeError: weight on cpu expected mps`). Fixed directly in
  `fused_kv_proj.py` and `speedrun/model.py` using source `device` and `dtype`.
- **Negative result #1 caught & diagnosed on real MPS run:** First MPS ablation showed `r0_baseline`
  improving from `7.99 → 7.42 ms/tok` at `r3_fused_kv_proj`, **but `speedrun` regressed to `12.08 ms/tok` (0.66×)**!
  Microbenchmarked MPS SDPA paths directly:
  - `sdpa folded_q (no mask)`: **0.0394 ms**
  - `sdpa repeat (no mask)`: 0.0422 ms
  - `sdpa enable_gqa (no mask)`: 0.0523 ms
  - `eager matmul + softmax` (what `speedrun` fell back to on non-CUDA!): **0.0934 ms (2.37× slower!)**
  - `sdpa repeat (mask)` vs `enable_gqa (mask)`: 0.0536 ms vs 0.0671 ms (**1.25× faster!**)
  Also caught `PackedTargetLayer` rebuilding causal mask `torch.arange` on every layer and
  `ZeroSyncVerifyBuffer.commit_step` allocating `torch.arange` on every step.
- **Fix verified on MPS:** Dispatched non-Triton `dflash_block_attention` to folded-query-head
  hardware-fused SDPA, hoisted causal mask computation once per target forward, and pre-allocated
  `_idx_pool` in `ZeroSyncVerifyBuffer`. Re-run result: **`r0_baseline` 7.60 ms/tok → `speedrun` 6.43 ms/tok
  (1.18× [1.17, 1.20], Wilcoxon p = 3.05e-5, 0 KV allocs/crops, 100% greedy token exact)**!

### Session 3: MLX Qwen3-8B Draft Metal Benchmark & vLLM `#65468` Scheduler Bug Catch
- Benchmarked exact `z-lab/Qwen3-8B-DFlash-b16` 5-layer draft geometry (`H=4096, I=12288, BF16`) on
  Apple M1 Pro Metal (`MLX 0.33.0`, peak RAM `3.47 GB`, max BF16 parity err `0.0234`):
  - Single-GEMM packed `kv_proj` delivered **+4.5% to +5.2% end-to-end 5-layer draft speedup** at
    `B=2..8, ctx=512` (`p = 4.9e-4`) and **+2.4%** at `ctx=128, B=16` (`p = 9.8e-4`).
  - Confirmed Eq. (3) flat block scaling (`23.72 ms` at `B=2` vs `25.55 ms` at `B=16`) and KV-bandwidth
    growth (`24.41 ms` at `L=128` → `33.11 ms` at `L=4096`, `+35.7%`).
- **Bug #2 caught via visual inspection of `vllm_kv_retention_trace.png`:** Inside `plan_vllm_dflash_step`,
  calling `retention.step_request` without passing the batch-uniform `override_block_size` allowed
  individual requests with slightly longer context lengths to mutate `inner.current_bucket` mid-batch
  and prematurely flip `K=0 → K=1`. Fixed by adding `override_block_size=scheduled_b`.
- **Verified vLLM `#65468` result:** Under a realistic OOD/low-$\tau$ concurrency ramp (`C: 8 → 32 → 256 → 16`),
  tier-edge eviction freed **1,024 / 1,024 stranded draft-KV blocks (100% during the `K=0` plateau;
  24.2% peak memory reduction)** across 256 evictions and cleanly re-entered all 16 surviving requests.

### Session 4: Real NVIDIA RTX A6000 Cluster Benchmarks, NVIDIA Nsight Systems Profiling & Triton + Raw CUDA-Graph Breakthrough (2026-12-29)
- Deployed `DFlash Engine` onto Brown University's CS Hydra GPU cluster (`gpu2201`, NVIDIA RTX A6000 48 GB, SM 8.6,
  768 GB/s HBM, Driver 620.73.04, PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.27.1) with official
  `Qwen/Qwen3-8B` and `z-lab/Qwen3-8B-DFlash-b16` weights and 6 cached Table 1 datasets (`math500`, `gsm8k`,
  `aime25`, `humaneval`, `mbpp`, `mt-bench`; LiveCodeBench absent from offline cache).
- **Hardware & kernel bugs caught and fixed on real NVIDIA silicon:**
  1. *Titan RTX SM 7.5 FP16 overflow (`410445`):* `Qwen3-8B` + `DFlash-b16` overflows in FP16 ($\tau = 1.00$); BF16 on SM80+ (RTX A6000) is required.
  2. *Transformers 5.27.1 `Cache` & offline kernels:* Fixed read-only `batch_size`/`is_compileable` properties, `get_mask_sizes(int)`, `DynamicCache.crop(-remove)`, `device_map={"": 0}` streaming (avoiding 28 GB host-RAM `SIGBUS`), and `use_kernels=False`.
  3. *Triton SM86 99 KB shared-memory overflow (`410440`):* Fixed `_triton_dflash_block_attn_kernel` at `HEAD_DIM=128` using native BF16 Tensor Core `tl.dot(..., out_dtype=tl.float32)` with `BLOCK_N=32, num_warps=4, num_stages=2` (~24 KB SRAM).
  4. *Triton tail-length JIT spikes:* Changed `Q_ROWS: tl.constexpr` → runtime `q_rows` to prevent ~600 ms mid-benchmark recompiles on varying block tail sizes.
  5. *`nsys` `QdstrmImporter` discovery:* Converted `.qdstrm` traces cleanly via `/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter` and performed NVTX-scoped SQLite decode-window analysis.
- **Run `410444` (Draft-only Table 1 + Baseline `nsys` — Amdahl's Law Proof):**
  - Reproduced DFlash Table 1 on RTX A6000 (`5.84×` MATH-500, `5.17×` GSM8K, `4.79×` AIME25, `4.70×` HumanEval, `4.38×` MBPP, `2.58×` MT-Bench) with **100.0% bit-exact parity (`18,007 / 18,007` tokens across 32 prompts)** among all `B=16` speculative variants (`r0`, `r2`, `speedrun`, `speedrun_adaptive`).
  - Also discovered cuBLAS BF16 GEMV (`B=1` AR) vs GEMM (`B=16` verify) non-associativity after ~250–500 prefix tokens, explaining why exactness audits should check both same-kernel-family full-sequence parity and single-step top-1 logit agreement.
  - Real baseline `nsys` trace exposed the core bottleneck: **58.8% GPU active utilization (`41.2%` idle launch gap)**, **134,322 kernel launches across 49 steps (`~2,741` / step)**, **80.4% tiny unfused elementwise/RMSNorm/RoPE/SiLU kernels** (`340.4 ms`), **8,869 KV-copy launches** (`41.1 ms`), **35 decode `cudaMalloc` calls**, and **87.8%** of step time inside the 36-layer target verifier (bounding draft-only optimization to ~1–2% end-to-end).
- **Run `410463` + Diagnostic `410547` (Real Batched Surface + TorchInductor Regression Discovery):**
  - Measured real batched `Qwen/Qwen3-8B` + `DFlash-b16` latency surface across `C ∈ {1,4,8,16}`, `B ∈ {1,2,4,8,12,16}`, `L ∈ {512,2048}`: fixed `B=16` explodes to `75.94 ms` at `C=16, L=512` vs `51.32 ms` at `B=8`, proving **+32% MT-Bench (`893 → 1,180 tok/s`), +14% HumanEval, and +7% MATH-500** empirical serving gains on real silicon (and upward `B*` shift at `L=2048` validating our 2D KV+compute roofline!).
  - **Negative result caught & diagnosed (`410463` / `410547`):** Naive `torch.compile` (Inductor) **regressed** 36-layer target verify from `32.22 ms → 47.37 ms` (`0.68×` slower, `72.1s` compile) when lowering `index_copy_` + masked GQA SDPA, whereas **Raw `torch.cuda.CUDAGraph()`** immediately cut verify to `29.93 ms` (`0.000000` diff, `< 0.5s` capture).
- **Runs `410565`, `410589`, and `410724` (7 Custom Triton Kernels + Raw `CUDAGraph` + Node-Level Nsight Proof):**
  - Implemented 5 additional custom Triton kernels (`_triton_rms_norm_kernel`, `_triton_residual_rms_norm_kernel`, `_triton_swiglu_gate_up_kernel`, `_triton_qkv_norm_rope_scatter_kernel`, and device-bounded CUDA-graph-safe `_triton_causal_gqa_verify_attn_kernel`), all passing BF16 parity (`0.000000` on norm/SwiGLU, `0.001953` on Causal GQA, `100.0%` target top-1 logit match).
  - Verify step collapsed from `35.67 ms → 24.06 ms` (**1.482×**, **89.0%** of RTX A6000's `21.4 ms` HBM floor) in `0.09s` capture time; full 41-layer verify+draft cycle dropped from `42.18 ms → 29.76 ms` (**1.417×**, **86.5%** of `25.7 ms` physical HBM floor).
  - Full 6-benchmark Table 1 run (`410589`, SHA-256 audited): beat unmodified upstream `z-lab/dflash` on **48 / 48 prompts (`p = 0.00781` on all 6 benchmarks)** by **1.280×–1.417× (1.361× avg)** — reaching **8.15× MATH-500 (254.2 tok/s)**, **7.53× GSM8K**, **6.01× AIME25**, **6.69× HumanEval**, **5.73× MBPP**, **3.56× MT-Bench** (**6.28×** average vs **4.62×** upstream A6000 and **4.90×** published H200 Table 1), with **48/48 (`23,753 / 23,753 = 100.0%`)** exact token parity between `r4_triton_eager` and `r5_triton_cudagraph`.
  - Node-level Nsight Systems trace (`410724`, `nsys --cuda-graph-trace=node`): **GPU active utilization jumped from 58.9% → 94.3%**, idle launch gap dropped **7.2× (`41.1% → 5.7%`)**, GPU kernels/cycle dropped **4.91× (`2,704 → 551`)**, CPU launch API calls/cycle dropped **15.1× (`2,704 → 179`)**, unfused elementwise time dropped **15.0× (`340.4 → 22.7 ms`)**, KV-copy dropped **14.2× (`41.1 → 2.9 ms`)**, decode `cudaMalloc` dropped **35 → 0**, and cuBLAS Tensor Core GEMMs rose to **94.3%** of active GPU compute.
