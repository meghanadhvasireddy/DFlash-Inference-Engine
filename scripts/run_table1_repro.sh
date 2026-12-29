#!/bin/bash
# Reproduce all 7 Qwen3-8B greedy benchmarks from DFlash Paper Table 1 (arXiv:2602.06036)
# and run paired comparisons against DFlash Engine optimizations + SHA-256 exactness audit.
set -euo pipefail

PY="${PY:-python3}"
OUT="${OUT:-results/table1_qwen3_8b}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
DRAFT="${DRAFT:-z-lab/Qwen3-8B-DFlash-b16}"
MAX_SAMPLES="${MAX_SAMPLES:-128}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

mkdir -p "$OUT"
echo "=== DFlash Engine Table 1 Reproduction (Model=$MODEL, Draft=$DRAFT) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

for TASK in gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench; do
  echo "--- Benchmarking task: $TASK ---"
  "$PY" scripts/run_gpu_qwen3_8b_bench.py \
    --model "$MODEL" \
    --draft "$DRAFT" \
    --dataset "$TASK" \
    --max-samples "$MAX_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --temperature 0.0 \
    --out "$OUT/$TASK"
  "$PY" -m dflash_engine audit "$OUT/$TASK" --out "$OUT/$TASK/audit.json"
done

echo "=== All 7 Table 1 benchmarks completed and audited in $OUT ==="
