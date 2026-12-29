#!/bin/bash
# Launch vLLM with Qwen3-8B + z-lab/Qwen3-8B-DFlash-b16 and benchmark concurrency 1..32.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
DRAFT="${DRAFT:-z-lab/Qwen3-8B-DFlash-b16}"
PORT="${PORT:-8000}"
OUT="${OUT:-results/vllm_serving}"
ADAPTIVE="${ADAPTIVE:-0}"

mkdir -p "$OUT"

SPEC_CFG="{\"method\":\"dflash\",\"model\":\"${DRAFT}\",\"num_speculative_tokens\":15}"
if [ "$ADAPTIVE" = "1" ]; then
  SPEC_CFG="{\"method\":\"dflash\",\"model\":\"${DRAFT}\",\"num_speculative_tokens\":15,\"enable_adaptive_verification\":true}"
fi

echo "Launching vLLM server on port $PORT with speculative_config=$SPEC_CFG ..."
vllm serve "$MODEL" \
  --port "$PORT" \
  --dtype bfloat16 \
  --speculative-config "$SPEC_CFG" \
  > "$OUT/vllm_server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "Waiting for vLLM readiness..."
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; then
    break
  fi
  sleep 2
done

for TASK in math500 humaneval mt-bench; do
  for CONC in 1 4 8 16 32; do
    echo "Benchmarking vLLM task=$TASK concurrency=$CONC"
    python3 -m dflash_engine vllm-bench \
      --base-url "http://127.0.0.1:${PORT}" \
      --model "$MODEL" \
      --dataset "$TASK" \
      --max-samples 64 \
      --concurrency "$CONC" \
      --max-new-tokens 2048 \
      --temperature 0.0 \
      --out "$OUT/vllm_${TASK}_c${CONC}_adapt${ADAPTIVE}.json"
  done
done
