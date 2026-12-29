#!/bin/bash
# Capture NVIDIA Nsight Systems (nsys) & Nsight Compute (ncu) profiles for DFlash
# (both upstream eager baseline and DFlash Engine speedrun engine) and run automated bottleneck analysis.
set -euo pipefail

PY="${PY:-python3}"
OUT="${OUT:-results/nsight_profile}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
DRAFT="${DRAFT:-z-lab/Qwen3-8B-DFlash-b16}"

mkdir -p "$OUT"

for VARIANT in r0_baseline speedrun; do
  echo "=== Nsight Systems profile: $VARIANT ==="
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --cuda-memory-usage=true \
    --force-overwrite=true \
    -o "$OUT/${VARIANT}" \
    "$PY" scripts/run_gpu_qwen3_8b_bench.py \
      --model "$MODEL" \
      --draft "$DRAFT" \
      --dataset math500 \
      --max-samples 4 \
      --max-new-tokens 256 \
      --variants "$VARIANT" \
      --nvtx \
      --out "$OUT/${VARIANT}_run"

  nsys stats --report cuda_gpu_kern_sum --format csv "$OUT/${VARIANT}.nsys-rep" > "$OUT/${VARIANT}_kern.csv"
  nsys stats --report cuda_api_sum      --format csv "$OUT/${VARIANT}.nsys-rep" > "$OUT/${VARIANT}_api.csv"

  "$PY" -m dflash_engine nsys-analyze \
    --kern-csv "$OUT/${VARIANT}_kern.csv" \
    --api-csv "$OUT/${VARIANT}_api.csv" \
    --out "$OUT/${VARIANT}_breakdown.json"
done

echo "=== Optional Nsight Compute (ncu) kernel roofline on DFlash Triton kernels ==="
if command -v ncu >/dev/null 2>&1; then
  ncu --set roofline --kernel-name-base demangled \
    --kernel-name "regex:_triton_dflash_block_attn_kernel|_triton_kv_norm_rope_write_kernel" \
    -f -o "$OUT/triton_roofline" \
    "$PY" -m dflash_engine kernel-check --device cuda
fi
