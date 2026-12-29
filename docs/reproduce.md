# Reproduce

DFlash Engine follows a strict paired-comparison and provenance discipline inspired by
[RapidTinyRec](https://github.com/amilcodes/RapidTinyRec). Every run writes a
SHA-256-signed `manifest.json`, per-request `requests.json` (including full generated
token ID sequences), and `summary.json`, verified independently by `dflash_engine audit`.

## 1. Local Verification & Apple Silicon Benchmark (macOS M1/M2/M3/M4)

Runs end-to-end with zero external GPU requirements:
- 17 unit, exactness, kernel-parity, vLLM-patch, Nsight-analyzer, and MLX tests.
- Paired PyTorch MPS ablation ladder (`r0_baseline` → `speedrun`) audited for 100% greedy token exactness.
- Real Apple Silicon Metal (MLX BF16) benchmark at exact `z-lab/Qwen3-8B-DFlash-b16` 5-layer draft dimensions (`H=4096, I=12288, Hq=32, Hkv=8, D=128`).
- Coupled common-random-numbers adaptive block-size policy sweep across H200, H100, A6000, and M1 Pro rooflines.

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[mlx,dev]"
.venv/bin/pytest -v
.venv/bin/python scripts/run_local_apple_bench.py
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/build_report.py
```

## 2. Full NVIDIA H200 / H100 Table 1 Reproduction (`Qwen/Qwen3-8B` + `z-lab/Qwen3-8B-DFlash-b16`)

Requires Linux, Python 3.11+, CUDA 12.6+, PyTorch 2.6+, Triton 3.1+, and ≥24 GB GPU memory (H200 141 GB matches DFlash Paper Table 1).

```bash
pip install -e ".[cuda,dev]"
./scripts/run_table1_repro.sh
```

This runs paired autoregressive baseline (`B=1`), upstream eager DFlash (`B=16`),
DFlash Engine optimized hooks/fused-KV, and adaptive block sizing across all 7 Table 1 tasks
(`gsm8k`, `math500`, `aime25`, `humaneval`, `mbpp`, `livecodebench`, `mt-bench`),
and audits every task directory with `python -m dflash_engine audit`.

## 3. NVIDIA Nsight Systems (`nsys`) & Nsight Compute (`ncu`) Profiling

```bash
./scripts/run_nsight_profile.sh
```

Captures CUDA kernel, NVTX (`speedrun.prefill`, `speedrun.draft_b*`, `speedrun.verify_b*`),
and OS runtime traces, exports `cuda_gpu_kern_sum` and `cuda_api_sum` CSVs, and classifies
every kernel launch and host synchronization gap via `python -m dflash_engine nsys-analyze`.

## 4. Production vLLM Concurrent Serving (`C = 1..32`)

```bash
pip install -e ".[cuda,vllm]"
ADAPTIVE=0 ./scripts/run_vllm_server.sh   # Fixed B=16 control
ADAPTIVE=1 ./scripts/run_vllm_server.sh   # Adaptive verification + tier-edge draft KV
```

## 5. SLURM Cluster Execution (H200 / H100 / A6000)

```bash
SLURM_HOST=user@cluster.edu SLURM_ROOT=/scratch/$USER/dflash_engine \
  ./scripts/slurm_gpu.sh submit table1_qwen3_8b gpu-h200 h200 04:00:00 -- ./scripts/run_table1_repro.sh
./scripts/slurm_gpu.sh status
./scripts/slurm_gpu.sh fetch table1_qwen3_8b
```
