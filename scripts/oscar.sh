#!/bin/bash
# Brown University CCV Oscar job runner for DFlash Engine (modeled on RapidTinyRec/scripts/oscar.sh).
#
# One-time auth per session (off-campus without VPN; enter Brown password + Duo 2FA once):
#   ssh -fN -o ControlMaster=yes -o ControlPersist=12h \
#       -o ControlPath=~/.ssh/cm-%r@%h:%p <brown_user>@ssh.ccv.brown.edu
# (On campus / Brown VPN, use <brown_user>@sshcampus.ccv.brown.edu)
#
# Usage:
#   export OSCAR_USER=<your_brown_username>
#   ./scripts/oscar.sh check
#   ./scripts/oscar.sh setup                            # one-time venv + HF cache in /oscar/scratch/$USER
#   ./scripts/oscar.sh submit smoke gpu-debug any 00:30:00 -- '$PY -m dflash_engine kernel-check --device cuda'
#   ./scripts/oscar.sh submit table1 gpu a6000 04:00:00 -- ./scripts/run_table1_repro.sh
#   ./scripts/oscar.sh submit nsight gpu-he h100 01:00:00 -- ./scripts/run_nsight_profile.sh
#   ./scripts/oscar.sh status
#   ./scripts/oscar.sh log table1 60
#   ./scripts/oscar.sh fetch table1
set -euo pipefail

USER_ID="${OSCAR_USER:?Set OSCAR_USER=<your_brown_username>}"
CM="$HOME/.ssh/cm-%r@%h:%p"
if [ -n "${OSCAR_HOST:-}" ]; then
  HOST="$OSCAR_HOST"
elif [ -S "$HOME/.ssh/cm-${USER_ID}@ssh.ccv.brown.edu:22" ]; then
  HOST="${USER_ID}@ssh.ccv.brown.edu"
elif [ -S "$HOME/.ssh/cm-${USER_ID}@sshcampus.ccv.brown.edu:22" ]; then
  HOST="${USER_ID}@sshcampus.ccv.brown.edu"
else
  HOST="${USER_ID}@ssh.ccv.brown.edu"
fi

ROOT="${OSCAR_ROOT:-/oscar/scratch/${USER_ID}/dflash_engine}"
SSHO="-o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=20 -o ControlPath=$CM"
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOCAL_RUNS="$REPO/runs"

case "${1:-}" in
check)
  echo "Testing Oscar connection to $HOST ..."
  ssh $SSHO "$HOST" "hostname; id; sinfo -s -p gpu,gpu-debug,gpu-he 2>/dev/null || sinfo -s | head -n 20"
  ;;
setup)
  echo "Creating DFlash Engine workspace & Python environment on Oscar ($ROOT)..."
  ssh $SSHO "$HOST" "mkdir -p $ROOT/code $ROOT/hf_cache $ROOT/runs"
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .venv --exclude __pycache__ --exclude runs \
    "$REPO/dflash_engine" "$REPO/scripts" "$REPO/benchmarks" "$REPO/pyproject.toml" "$HOST:$ROOT/code/"
  ssh $SSHO "$HOST" "bash -lc '
    module load python/3.11 2>/dev/null || module load python 2>/dev/null || true
    cd $ROOT
    if [ ! -d venv ]; then python3 -m venv venv; fi
    source venv/bin/activate
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install -e \"$ROOT/code[cuda,dev]\"
    echo OSCAR_SETUP_OK
  '"
  ;;
submit)
  name=$2; part=$3; gpu=$4; tlim=$5; shift 6
  run="$ROOT/runs/$name"
  ssh $SSHO "$HOST" "test ! -e $run/out/slurm.log || { echo 'run exists: $name' >&2; exit 3; }; mkdir -p $run/code $run/out"
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .venv --exclude __pycache__ --exclude runs \
    "$REPO/dflash_engine" "$REPO/scripts" "$REPO/benchmarks" "$REPO/pyproject.toml" "$HOST:$run/code/"
  qos_line=""
  [ "$part" = "gpu-debug" ] && qos_line="#SBATCH -q gpu-debug"
  acct_line=""
  [ -n "${OSCAR_ACCOUNT:-}" ] && acct_line="#SBATCH --account=${OSCAR_ACCOUNT}"
  GRES="gpu:$gpu:1"; [ "$gpu" = "any" ] && GRES="gpu:1"
  cat > "/tmp/rdf-oscar-$name.sbatch" <<EOF
#!/bin/bash
#SBATCH -J rdf-$name
#SBATCH -p $part
${qos_line}
${acct_line}
#SBATCH --gres=$GRES
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t $tlim
#SBATCH -o $run/out/slurm.log
set -euo pipefail
module load cuda 2>/dev/null || true
export PY=$ROOT/venv/bin/python
export PATH="$ROOT/venv/bin:\$PATH"
export OUT=$run/out
export HF_HOME=$ROOT/hf_cache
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
  scp -q $SSHO "/tmp/rdf-oscar-$name.sbatch" "$HOST:$run/job.sbatch"
  ssh $SSHO "$HOST" "sbatch --parsable $run/job.sbatch"
  ;;
fetch)
  name=$2
  mkdir -p "$LOCAL_RUNS/$name"
  rsync -az -e "ssh $SSHO" --exclude '*.pt' --exclude '*.safetensors' "$HOST:$ROOT/runs/$name/out/" "$LOCAL_RUNS/$name/"
  echo "$LOCAL_RUNS/$name"
  ;;
status)
  ssh $SSHO "$HOST" "squeue -u $USER_ID -o '%.10i %.28j %.10T %.10M %.12l %.18R %.15b'"
  ;;
log)
  ssh $SSHO "$HOST" "tail -n ${3:-50} $ROOT/runs/$2/out/slurm.log"
  ;;
*)
  echo "Usage: $0 {check|setup|submit|fetch|status|log} ..." >&2
  exit 2
  ;;
esac
