#!/bin/bash
# Train ChessNet on Intel PVC cards (Intel Data Center GPU Max 1100). Default: one whole 8-card node.
#   1 card : sbatch --job-name=chess-pvc1 --gres=gpu:pvc:1 --cpus-per-task=2 --mem=32G --time=48:00:00 \
#                   slurm/train_pvc.slurm configs/large_pvc.yaml
#   8 cards, taking the run over from the 1-card job when it starts:
#            TAKEOVER_NAME=chess-pvc1 TAKEOVER_MIN_POS=17000 EXTRA_ARGS="train.batch_size=512 data.max_positions=450000000" \
#            sbatch --job-name=chess-pvc8 slurm/train_pvc.slurm configs/large_pvc.yaml
# train.max_hours is set from the job's own end time. touch <run_dir>/HOLD to stop requeueing.
# A multi-card XPU job must hold EVERY card of its node (oneCCL opens them all), and
# --gres=gpu:pvc:8 on one node only fits the 8-card nodes. 2 cores per card (measured: 8 ranks need 16).
# Cost: 8 x 30.56 + max(16 cores, 96 GB / 5.08) ~ 264 SU per hour.
#SBATCH --job-name=chess-pvc
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:8
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600            # USR1 to this script 10 min before the limit -> checkpoint + stop
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -u
CONFIG="${1:-${CONFIG:-configs/large_pvc.yaml}}"
NGPUS="${NGPUS:-${SLURM_GPUS_ON_NODE:-8}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
STARTUP_MIN="${STARTUP_MIN:-60}"     # watchdog: max minutes from job start to the first new metrics line
STALL_MIN="${STALL_MIN:-20}"         # watchdog: max minutes without a new metrics line afterwards
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
source slurm/xpu_env.sh

RUN_DIR=$(python - "$CONFIG" $EXTRA_ARGS <<'PY'
import os, sys
from chessnet.config import load_config
c = load_config(sys.argv[1], sys.argv[2:])
print(os.path.join(c["run"]["out_dir"], c["run"]["name"]))
PY
)
mkdir -p "$RUN_DIR"
echo "[slurm] job=$SLURM_JOB_ID node=$(hostname) restart=${SLURM_RESTART_COUNT:-0} config=$CONFIG ngpus=$NGPUS run_dir=$RUN_DIR"

# ---- every card answers, and all 8 are visible (a node can silently lose a card)
if ! timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect "$NGPUS"; then
    echo "[slurm] PREFLIGHT FAILED on $(hostname): not training, not requeueing. Exclude this node and resubmit."
    exit 1
fi

SET_ARGS0=()
[ -n "$EXTRA_ARGS" ] && SET_ARGS0=(--set $EXTRA_ARGS)   # overrides as given (before max_hours is added)

# ---- stop before the job's own time limit (trainer checkpoints and exits; USR1 is the backup)
if [ -n "${SLURM_JOB_END_TIME:-}" ]; then
    MAXH=$(python -c "import time; print(round(max(($SLURM_JOB_END_TIME - time.time()) / 3600 - 0.25, 0.1), 2))")
    EXTRA_ARGS="$EXTRA_ARGS train.max_hours=$MAXH"
    echo "[slurm] train.max_hours=$MAXH (job ends $(date -d @$SLURM_JOB_END_TIME +%F_%T))"
fi

# ---- take the run over from a smaller job of ours on the same run dir (e.g. the 1-card job):
# HOLD stops it from requeueing, USR1 makes it checkpoint and exit, then we resume from that checkpoint.
if [ -n "${TAKEOVER_NAME:-}" ]; then
    # trial first: the real train step on all our cards with synthetic data (also warms the compile
    # cache). Below TAKEOVER_MIN_POS pos/s the smaller job keeps the run and we leave.
    if [ -n "${TAKEOVER_MIN_POS:-}" ]; then
        PB=$(python - "$CONFIG" $EXTRA_ARGS <<'PY'
import sys
from chessnet.config import load_config
print(load_config(sys.argv[1], sys.argv[2:])["train"]["batch_size"])
PY
)
        TRIAL="$RUN_DIR/takeover_trial_${SLURM_JOB_ID}.jsonl"
        timeout 900 torchrun --standalone --nproc_per_node="$NGPUS" scripts/device_probe.py --config "$CONFIG" \
            ${SET_ARGS0[@]+"${SET_ARGS0[@]}"} --batch-sizes "$PB" --warmup 20 --steps 60 --out "$TRIAL"
        PPS=$(python -c "import json,sys; print(int(json.loads(open(sys.argv[1]).read().splitlines()[-1])['pos_per_s']))" "$TRIAL" 2>/dev/null || echo 0)
        echo "[slurm] trial on $NGPUS cards x batch $PB: $PPS pos/s (need >= $TAKEOVER_MIN_POS)"
        if [ "$PPS" -lt "$TAKEOVER_MIN_POS" ]; then
            echo "[slurm] NOT taking over: too slow. Leaving the run with $TAKEOVER_NAME."
            exit 0
        fi
    fi
    for jid in $(squeue -u "$USER" -h -t RUNNING -n "$TAKEOVER_NAME" -o %i); do
        [ "$jid" = "$SLURM_JOB_ID" ] && continue
        echo "[slurm] $(date +%T) taking over from job $jid ($TAKEOVER_NAME)"
        touch "$RUN_DIR/HOLD"
        scancel --signal=USR1 --batch "$jid"
        for _ in $(seq 60); do squeue -j "$jid" -h -t RUNNING 2>/dev/null | grep -q . || break; sleep 15; done
        if squeue -j "$jid" -h -t RUNNING 2>/dev/null | grep -q .; then
            echo "[slurm] job $jid did not stop in 15 min -> cancelling it (resume from its last 15-min checkpoint)"
            scancel "$jid"; sleep 30
        fi
        echo "[slurm] $(date +%T) job $jid gone"
    done
    # pending jobs of that name would come back and fight over the run dir
    for jid in $(squeue -u "$USER" -h -t PENDING -n "$TAKEOVER_NAME" -o %i); do echo "[slurm] cancelling pending $jid"; scancel "$jid"; done
    rm -f "$RUN_DIR/HOLD"
fi

forward_stop() {
    echo "[slurm] $(date +%T) caught $1 -> asking trainer to checkpoint and stop"
    pkill -USR1 -f '^[^ ]*python[^ ]* (-u )?-m chessnet\.train' || true
}
trap 'forward_stop USR1' USR1
trap 'forward_stop TERM' TERM

SET_ARGS=()
[ -n "$EXTRA_ARGS" ] && SET_ARGS=(--set $EXTRA_ARGS)
torchrun --standalone --nproc_per_node="$NGPUS" -m chessnet.train --config "$CONFIG" ${SET_ARGS[@]+"${SET_ARGS[@]}"} &
PID=$!

# ---- watchdog inside the job (nothing on a laptop counts): kill a trainer that stops logging,
# and one that hangs after it has finished.
(
    METRICS="$RUN_DIR/metrics.jsonl"; t0=$(date +%s); done_seen=0
    while kill -0 "$PID" 2>/dev/null; do
        sleep 60
        now=$(date +%s)
        m=0; [ -f "$METRICS" ] && m=$(stat -c %Y "$METRICS")
        if [ "$m" -gt "$t0" ]; then age=$(( now - m )); lim=$(( STALL_MIN * 60 )); what="no metrics for"
        else age=$(( now - t0 )); lim=$(( STARTUP_MIN * 60 )); what="no first metrics after"; fi
        if [ -f "$RUN_DIR/DONE" ] || [ -f "$RUN_DIR/STOPPED_EARLY" -a "$(stat -c %Y "$RUN_DIR/STOPPED_EARLY")" -gt "$t0" ]; then
            done_seen=$(( done_seen + 1 )); [ "$done_seen" -ge 5 ] && { age=1; lim=0; what="trainer finished but did not exit after"; }
        fi
        if [ "$age" -gt "$lim" ]; then
            echo "[watchdog] $(date +%T) $what $(( age / 60 )) min -> killing trainer"
            echo "$(date) job $SLURM_JOB_ID $(hostname): $what $(( age / 60 )) min" >> "$RUN_DIR/WATCHDOG_KILLED"
            kill -TERM "$PID" 2>/dev/null; sleep 60; kill -KILL "$PID" 2>/dev/null
            pkill -KILL -f 'chessnet\.train' 2>/dev/null
            exit 0
        fi
    done
) &
WD=$!

RC=0
while kill -0 "$PID" 2>/dev/null; do wait "$PID"; RC=$?; done
wait "$PID" 2>/dev/null; R2=$?; [ "$R2" -ne 127 ] && RC=$R2
kill "$WD" 2>/dev/null
echo "[slurm] trainer exited rc=$RC"

# ---- requeue only after a clean early stop (time limit), within the restart and SU limits
MAX_RESTARTS="${MAX_RESTARTS:-6}"
SU_BUDGET="${SU_BUDGET:-413000}"
if [ -f "$RUN_DIR/STOPPED_EARLY" ] && [ ! -f "$RUN_DIR/DONE" ] && [ ! -f "$RUN_DIR/HOLD" ]; then
    restarts="${SLURM_RESTART_COUNT:-0}"
    acct="${SLURM_JOB_ACCOUNT:-}"
    used=$(myproject -j "$acct" -c 2>/dev/null | grep -oE "Total Usage: *[0-9.]+" | grep -oE "[0-9.]+" | head -1)
    echo "[slurm] restarts=$restarts/$MAX_RESTARTS  my SUs used=${used:-unknown}/$SU_BUDGET"
    if [ "$restarts" -ge "$MAX_RESTARTS" ]; then echo "[slurm] NOT requeueing: MAX_RESTARTS reached"
    elif [ -n "$used" ] && awk -v u="$used" -v b="$SU_BUDGET" 'BEGIN{exit !(u >= b)}'; then echo "[slurm] NOT requeueing: SU budget reached"
    else echo "[slurm] requeueing job $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; exit 0; fi
fi
[ -f "$RUN_DIR/DONE" ] && echo "[slurm] training DONE"
exit "$RC"
