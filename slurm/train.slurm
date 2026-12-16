#!/bin/bash
# Train ChessNet on ACES (H100). Auto-resumes and auto-requeues on time limit.
#
# Usage (from the repo root; ${SCRATCH} must be set):
#   sbatch slurm/train.slurm configs/large.yaml                       # 1 GPU
#   sbatch --gres=gpu:h100:2 --cpus-per-task=16 slurm/train.slurm configs/large.yaml
#   NGPUS=2 EXTRA_ARGS="train.total_steps=1000 run.name=test" sbatch --gres=gpu:h100:2 ... slurm/train.slurm configs/large.yaml
# logs/ MUST exist before sbatch (Slurm opens --output/--error before the script runs):
#   mkdir -p logs        (logs/.gitkeep keeps it in the repo)
# Keep NGPUS (default: SLURM_GPUS_ON_NODE) == the GPU count in --gres, and ~8 CPUs per GPU.
#SBATCH --job-name=chess-train
#SBATCH --partition=gpu                # ACES H100 nodes (2-day limit); gpu_debug (2h) for quick tests
#SBATCH --gres=gpu:h100:1              # override on the sbatch command line for >1 GPU (H100 nodes have 2,3,4,4,7,8 GPUs)
##SBATCH --account=ACCOUNT        # optional: your default ACES account is used when omitted (see `myproject`)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8              # ~8 per GPU
#SBATCH --mem=160G                     # dataset is read into host RAM before moving to GPU; raise for big datasets / more GPUs
#SBATCH --time=02:00:00                # short chained jobs backfill far sooner on the busy gpu partition;
                                       # the run checkpoints + requeues itself until total_steps (max 2 days/job)
#SBATCH --signal=B:USR1@300            # USR1 to the batch script 5 min before the time limit
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -u
CONFIG="${1:-${CONFIG:-configs/large.yaml}}"
NGPUS="${NGPUS:-${SLURM_GPUS_ON_NODE:-1}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# ---- environment
module purge
module load GCCcore/13.3.0 Python/3.12.3               # ACES modules (verified 2026-12); no CUDA module: pip torch wheels bundle CUDA
source "${SCRATCH}/chess/venv/bin/activate"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(( ${SLURM_CPUS_PER_TASK:-8} / NGPUS > 1 ? ${SLURM_CPUS_PER_TASK:-8} / NGPUS : 1 ))}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# torch.compile / inductor cache on $SCRATCH (shared filesystem): persists across requeues, so
# recompiles after a requeue hit the cache. Point it at node-local $TMPDIR for faster IO instead
# (then it is lost with the job).
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${SCRATCH}/chess/inductor_cache}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

# stable run dir (out_dir/name) so requeued jobs auto-resume from checkpoints/latest.pt
RUN_DIR=$(python - "$CONFIG" $EXTRA_ARGS <<'PY'
import os, sys
from chessnet.config import load_config
c = load_config(sys.argv[1], sys.argv[2:])
print(os.path.join(c["run"]["out_dir"], c["run"]["name"]))
PY
)
mkdir -p "$RUN_DIR"
echo "[slurm] job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0} config=$CONFIG ngpus=$NGPUS run_dir=$RUN_DIR"
nvidia-smi -L || true

# ---- signal handling
# Send USR1 to the python *worker* processes only. The anchored regex matches
# "python -u -m chessnet.train ..." (torchrun workers) but NOT the torchrun launcher
# ("python .../torchrun ... -m chessnet.train"), which would be killed by the default USR1 action.
forward_stop() {
    echo "[slurm] $(date +%T) caught $1 -> asking trainer to checkpoint and stop"
    pkill -USR1 -f '^[^ ]*python[^ ]* (-u )?-m chessnet\.train' || true
}
trap 'forward_stop USR1' USR1
trap 'forward_stop TERM' TERM

# ---- launch in the background so the shell can handle traps
SET_ARGS=()
[ -n "$EXTRA_ARGS" ] && SET_ARGS=(--set $EXTRA_ARGS)
torchrun --standalone --nproc_per_node="$NGPUS" -m chessnet.train --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} &
PID=$!

# `wait` returns early (status >128) whenever a trapped signal arrives, so keep waiting
# until the child is really gone. A wait interrupted by a trap returns 128+n while the child still runs; once the child is gone,
# one more `wait` returns its true exit status.
RC=0
while kill -0 "$PID" 2>/dev/null; do
    wait "$PID"
    RC=$?
done
wait "$PID" 2>/dev/null; R2=$?
[ "$R2" -ne 127 ] && RC=$R2   # 127 = already reaped by the loop's last wait (RC is then correct)
echo "[slurm] trainer exited rc=$RC"

# ---- requeue if the trainer stopped early (time limit / signal) and did not finish
# Safety limits so a run can never requeue itself indefinitely:
#   MAX_RESTARTS  max number of requeues of this job (default 30 x 2h)
#   SU_BUDGET     stop requeueing once this user's SUs on the account exceed it (default ~half the
#                 shared allocation balance as of 2026-12-06). Reads `myproject -j <account>`.
MAX_RESTARTS="${MAX_RESTARTS:-30}"
SU_BUDGET="${SU_BUDGET:-413000}"
if [ -f "$RUN_DIR/STOPPED_EARLY" ] && [ ! -f "$RUN_DIR/DONE" ]; then
    restarts="${SLURM_RESTART_COUNT:-0}"
    acct="${SLURM_JOB_ACCOUNT:-}"
    used=$(myproject -j "$acct" -c 2>/dev/null | grep -oE "Total Usage: *[0-9.]+" | grep -oE "[0-9.]+" | head -1)
    echo "[slurm] restarts=$restarts/$MAX_RESTARTS  my SUs used=${used:-unknown}/$SU_BUDGET"
    if [ "$restarts" -ge "$MAX_RESTARTS" ]; then
        echo "[slurm] NOT requeueing: MAX_RESTARTS reached"
    elif [ -n "$used" ] && awk -v u="$used" -v b="$SU_BUDGET" 'BEGIN{exit !(u >= b)}'; then
        echo "[slurm] NOT requeueing: SU budget reached"
    else
        echo "[slurm] STOPPED_EARLY present -> requeueing job $SLURM_JOB_ID"
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
fi
[ -f "$RUN_DIR/DONE" ] && echo "[slurm] training DONE"
exit "$RC"
