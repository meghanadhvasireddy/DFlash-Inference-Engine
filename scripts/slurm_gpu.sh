#!/bin/bash
# Minimal SLURM GPU cluster runner (modeled directly on RapidTinyRec's scripts/oscar.sh).
#
# Usage:
#   SLURM_HOST=user@cluster.edu SLURM_ROOT=/scratch/$USER/dflash_engine \
#     ./scripts/slurm_gpu.sh submit table1_qwen3_8b gpu-h200 h200 04:00:00 -- ./scripts/run_table1_repro.sh
#   ./scripts/slurm_gpu.sh status
#   ./scripts/slurm_gpu.sh log table1_qwen3_8b 60
#   ./scripts/slurm_gpu.sh fetch table1_qwen3_8b
set -euo pipefail

HOST="${SLURM_HOST:?Set SLURM_HOST=user@login.cluster.edu}"
ROOT="${SLURM_ROOT:-/scratch/$USER/dflash_engine}"
PY_BIN="${SLURM_PYTHON:-python3}"
CM="$HOME/.ssh/cm-%r@%h:%p"
SSHO="-o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=20 -o ControlPath=$CM"
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOCAL_RUNS="$REPO/runs"

case "${1:-}" in
submit)
  name=$2; part=$3; gpu=$4; tlim=$5; shift 6
  run="$ROOT/runs/$name"
  ssh $SSHO "$HOST" "test ! -e $run/out/slurm.log || { echo 'run exists: $name' >&2; exit 3; }; mkdir -p $run/code $run/out"
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .venv --exclude __pycache__ --exclude runs \
    "$REPO/dflash_engine" "$REPO/scripts" "$REPO/benchmarks" "$REPO/pyproject.toml" "$HOST:$run/code/"
  GRES="gpu:$gpu:1"; [ "$gpu" = "any" ] && GRES="gpu:1"
  cat > "/tmp/rdf-$name.sbatch" <<EOF
#!/bin/bash
#SBATCH -J rdf-$name
#SBATCH -p $part
#SBATCH --gres=$GRES
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t $tlim
#SBATCH -o $run/out/slurm.log
set -euo pipefail
export PY=$PY_BIN
export OUT=$run/out
export TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_CACHE_DIR=/tmp/rdf-\$SLURM_JOB_ID/inductor
export TRITON_CACHE_DIR=/tmp/rdf-\$SLURM_JOB_ID/triton
export CUDA_MODULE_LOADING=EAGER
cd $run/code
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "START \$(date -u +%FT%TZ)"
$*
echo "END \$(date -u +%FT%TZ)"
EOF
  scp -q $SSHO "/tmp/rdf-$name.sbatch" "$HOST:$run/job.sbatch"
  ssh $SSHO "$HOST" "sbatch --parsable $run/job.sbatch"
  ;;
fetch)
  name=$2
  mkdir -p "$LOCAL_RUNS/$name"
  rsync -az -e "ssh $SSHO" --exclude '*.pt' --exclude '*.safetensors' "$HOST:$ROOT/runs/$name/out/" "$LOCAL_RUNS/$name/"
  echo "$LOCAL_RUNS/$name"
  ;;
status)
  ssh $SSHO "$HOST" "squeue -u \$USER -o '%.10i %.28j %.10T %.10M %.12l %.18R %.15b'"
  ;;
log)
  ssh $SSHO "$HOST" "tail -n ${3:-50} $ROOT/runs/$2/out/slurm.log"
  ;;
*)
  echo "Usage: $0 {submit|fetch|status|log} ..." >&2
  exit 2
  ;;
esac
