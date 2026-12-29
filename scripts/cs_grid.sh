#!/bin/bash
# Brown University CS Department Hydra / GPU Grid runner for DFlash Engine.
#
# One-time auth per session (run ONCE in your Mac Terminal; completes Duo 2FA once and stays alive 12h):
#   ssh -fN -o ControlMaster=yes -o ControlPersist=12h \
#       -o ControlPath=~/.ssh/cm-%r@%h:%p mvasired@ssh.cs.brown.edu
#
# Available high-VRAM nodes seen on Hydra (`-p gpus`):
#   - nvidia_rtxpro6k_blackwell (gpu2601, 96 GB Blackwell SM120)
#   - nvidia_l40s               (gpu2501, 48 GB Ada Lovelace)
#   - nvidia_l40                (gpu2301, 48 GB Ada Lovelace)
#   - nvidia_rtx_a6000          (gpu2201, 48 GB Ampere)
#
# Usage:
#   ./scripts/cs_grid.sh check
#   ./scripts/cs_grid.sh setup
#   ./scripts/cs_grid.sh submit smoke  nvidia_l40s 00:20:00 -- '$PY -m dflash_engine kernel-check --device cuda'
#   ./scripts/cs_grid.sh submit table1 nvidia_l40s 03:00:00 -- 'MAX_SAMPLES=32 ./scripts/run_table1_repro.sh'
#   ./scripts/cs_grid.sh submit nsight nvidia_l40s 00:45:00 -- './scripts/run_nsight_profile.sh'
#   ./scripts/cs_grid.sh status
#   ./scripts/cs_grid.sh log table1 60
#   ./scripts/cs_grid.sh fetch table1
set -euo pipefail

CS_USER="${CS_USER:-mvasired}"
HOST="${CS_HOST:-${CS_USER}@ssh.cs.brown.edu}"
CM="$HOME/.ssh/cm-%r@%h:%p"
SSHO="-o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=15 -o ControlPath=$CM"
ROOT="${CS_ROOT:-}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOCAL_RUNS="$REPO/runs"

# Default to shared /cs/home/$USER/dflash_engine (100 GB NFS visible on all Hydra GPU nodes)
resolve_root() {
  if [ -n "$ROOT" ]; then
    echo "$ROOT"
  else
    ssh $SSHO "$HOST" 'echo "$HOME/dflash_engine"'
  fi
}

case "${1:-}" in
check)
  echo "Checking Brown CS Hydra connection ($HOST)..."
  ssh $SSHO "$HOST" "hostname; df -h ~ /tmp /scratch /local/scratch 2>/dev/null | head -n 15 || true; echo '--- HIGH-VRAM GPUS ---'; sinfo -p gpus -N -o '%10N %32G %8t %10m' | grep -E '2201|2301|2501|2601|NODELIST'; which python3 uv nsys ncu nvidia-smi 2>&1 || true"
  ;;
setup)
  R=$(resolve_root)
  echo "Setting up DFlash Engine environment on Hydra at $R ..."
  ssh $SSHO "$HOST" "mkdir -p $R/code $R/hf_cache $R/runs"
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .venv --exclude __pycache__ --exclude runs \
    "$REPO/dflash_engine" "$REPO/scripts" "$REPO/benchmarks" "$REPO/pyproject.toml" "$HOST:$R/code/"
  ssh $SSHO "$HOST" "bash -lc '
    cd $R
    if [ ! -d venv ]; then python3 -m venv venv; fi
    source venv/bin/activate
    pip install --upgrade pip
    pip install torch --index-url https://download.pytorch.org/whl/cu126
    pip install -e \"$R/code[cuda,dev]\"
    echo HYDRA_SETUP_OK:$R
  '"
  ;;
submit)
  name=$2; gputype=$3; tlim=$4; shift 5
  R=$(resolve_root)
  run="$R/runs/$name"
  ssh $SSHO "$HOST" "test ! -e $run/out/slurm.log || { echo 'run exists: $name' >&2; exit 3; }; mkdir -p $run/code $run/out"
  rsync -az -e "ssh $SSHO" --exclude .git --exclude .venv --exclude __pycache__ --exclude runs \
    "$REPO/dflash_engine" "$REPO/scripts" "$REPO/benchmarks" "$REPO/pyproject.toml" "$HOST:$run/code/"
  GRES="gpu:${gputype}:1"; [ "$gputype" = "any" ] && GRES="gpu:1"
  cat > "/tmp/rdf-hydra-$name.sbatch" <<EOF
#!/bin/bash
#SBATCH -J rdf-$name
#SBATCH -p gpus
#SBATCH --gres=$GRES
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t $tlim
#SBATCH -o $run/out/slurm.log
set -euo pipefail
export PY=$R/venv/bin/python
export PATH="$R/venv/bin:\$PATH"
export OUT=$run/out
export HF_HOME=$R/hf_cache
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
  scp -q $SSHO "/tmp/rdf-hydra-$name.sbatch" "$HOST:$run/job.sbatch"
  ssh $SSHO "$HOST" "sbatch --parsable $run/job.sbatch"
  ;;
fetch)
  name=$2
  R=$(resolve_root)
  mkdir -p "$LOCAL_RUNS/$name"
  rsync -az -e "ssh $SSHO" --exclude '*.pt' --exclude '*.safetensors' "$HOST:$R/runs/$name/out/" "$LOCAL_RUNS/$name/"
  echo "$LOCAL_RUNS/$name"
  ;;
status)
  ssh $SSHO "$HOST" "squeue -u $CS_USER -o '%.10i %.24j %.10T %.10M %.12l %.16R %.24b'"
  ;;
log)
  R=$(resolve_root)
  ssh $SSHO "$HOST" "tail -n ${3:-50} $R/runs/$2/out/slurm.log"
  ;;
*)
  echo "Usage: $0 {check|setup|submit|fetch|status|log} ..." >&2
  exit 2
  ;;
esac
