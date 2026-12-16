#!/bin/bash
# Hold a whole 8-card PVC node and run command files dropped into $SCRATCH/chess/agent/<jobid>/, one at a time
# (sorted by name). Lets probes and training run back to back in one allocation without re-queueing.
#   sbatch slurm/node_agent.slurm
#   cp my_step.sh $SCRATCH/chess/agent/<jobid>/010_probe.sh      # picked up within 10 s; log: 010_probe.sh.log
#   touch $SCRATCH/chess/agent/<jobid>/STOP                      # exit after the current command
# Safety: exits after IDLE_MIN minutes with nothing to run, and at the job time limit.
# Cost: 8 x 30.56 + max(32 cores, 200 GB / 5.08) ~ 284 SU per hour while held.
#SBATCH --job-name=chess-agent8
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
IDLE_MIN="${IDLE_MIN:-20}"
DIR="$SCRATCH/chess/agent/$SLURM_JOB_ID"
mkdir -p "$DIR"
echo "[agent] job=$SLURM_JOB_ID node=$(hostname) dir=$DIR idle_min=$IDLE_MIN $(date)"
idle=0
while true; do
    ran=0
    for f in $(ls "$DIR"/*.sh 2>/dev/null | sort); do
        echo "[agent] $(date +%T) run $(basename "$f")"
        mv "$f" "$f.running"
        bash "$f.running" > "$f.log" 2>&1
        rc=$?
        mv "$f.running" "$f.done"
        echo "[agent] $(date +%T) done $(basename "$f") rc=$rc"
        ran=1
        [ -f "$DIR/STOP" ] && break
    done
    [ -f "$DIR/STOP" ] && { echo "[agent] STOP $(date)"; exit 0; }
    if [ $ran -eq 1 ]; then idle=0; else idle=$((idle + 10)); sleep 10; fi
    [ $idle -ge $((IDLE_MIN * 60)) ] && { echo "[agent] idle ${IDLE_MIN} min, exiting $(date)"; exit 0; }
done
