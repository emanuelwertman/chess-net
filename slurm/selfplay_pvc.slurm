#!/bin/bash
# AlphaZero-style self-play data generation (chessnet.selfplay) on Intel PVC cards.  ONE inference server per card
# (bf16 + torch.compile, merges the requests of all workers) and PROCS_PER_CARD CPU-only worker processes per card,
# each playing GAMES games in lockstep.  Several processes on one card are catastrophic (154 -> 56 forwards/s with 2),
# so only the servers touch the GPUs.  Tune PROCS_PER_CARD x GAMES with scripts/serve_bench.py first.
#   4-card node (default):
#       RUN=gen1 sbatch slurm/selfplay_pvc.slurm
#   1-card throughput test (20 min; watch the "[launch]" lines: pos/s, nodes/s; server logs in $OUT/logs/server*.log):
#       RUN=speedtest sbatch --gres=gpu:pvc:1 --cpus-per-task=24 --mem=48G --time=00:20:00 slurm/selfplay_pvc.slurm
#   old layout (every worker owns an Evaluator on the card): PROCS_PER_CARD=10 GAMES=32 and pass `--use-server off`.
#   extra chessnet.selfplay options go after the script name, e.g. `... slurm/selfplay_pvc.slurm --full-nodes 400`.
# Env: MODEL (default $SCRATCH/chess/runs/large_pvc/export.pt), RUN (output $SCRATCH/chess/selfplay/$RUN),
#   PROCS_PER_CARD (20; ~1 core each, workers are CPU-bound), GAMES (games in flight per worker, 8), SEED (base seed;
#   use a new one for every job writing into the same RUN), NODES_FULL/NODES_FAST/P_FULL (800/100/0.25).
# Output: $OUT/train/*.npz, $OUT/val/*.npz (shards), $OUT/games/*.jsonl, $OUT/stats_total.json, $OUT/logs/.
# Shard names carry a timestamp, so jobs may share a RUN; resubmitting just adds data.
# Cost on 4 cards: 4 x 30.56 + max(88 cores, 100 GB / 5.08) ~ 210 SU/h (cores dominate; memory is ~free at this size).
#SBATCH --job-name=selfplay
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:4
#SBATCH --cpus-per-task=88            # 4 x (20 workers + 1 server) + launcher
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@420            # USR1 7 min before the limit -> workers stop starting games and flush
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs
NGPUS="${NGPUS:-${SLURM_GPUS_ON_NODE:-4}}"
source slurm/xpu_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

MODEL="${MODEL:-$SCRATCH/chess/runs/large_pvc/export.pt}"
RUN="${RUN:-gen1}"
OUT="${OUT:-$SCRATCH/chess/selfplay/$RUN}"
PROCS_PER_CARD="${PROCS_PER_CARD:-20}"
GAMES="${GAMES:-8}"
SEED="${SEED:-$(( SLURM_JOB_ID % 100000 * 1000 ))}"
NODES_FULL="${NODES_FULL:-800}"
NODES_FAST="${NODES_FAST:-100}"
P_FULL="${P_FULL:-0.25}"
mkdir -p "$OUT"
[ -f "$MODEL" ] || { echo "[selfplay] model $MODEL not found"; exit 1; }
echo "[selfplay] job=${SLURM_JOB_ID:-local} node=$(hostname) cards=$NGPUS procs/card=$PROCS_PER_CARD games/proc=$GAMES model=$MODEL out=$OUT seed=$SEED"

timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect "$NGPUS" || { echo "[selfplay] PREFLIGHT FAILED"; exit 1; }

# workers stop starting games 7 min before the job's end, drain 60 s, flush shards; `timeout` is the hard backstop
END=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 3600 ))}
NOW=$(date +%s)
DEADLINE=$(( END - 420 ))
HARD=$(( END - NOW - 150 )); [ "$HARD" -lt 300 ] && HARD=300
DEVICES=""; for i in $(seq 0 $(( NGPUS - 1 ))); do DEVICES="$DEVICES xpu:$i"; done

timeout -s TERM -k 60 "$HARD" python -u -m chessnet.selfplay --model "$MODEL" --out-dir "$OUT" \
    --devices "$DEVICES" --procs-per-device "$PROCS_PER_CARD" --games-in-flight "$GAMES" --seed "$SEED" \
    --full-nodes "$NODES_FULL" --fast-nodes "$NODES_FAST" --p-full "$P_FULL" --deadline "$DEADLINE" \
    --drain-seconds 60 "$@" &
PID=$!
trap 'echo "[selfplay] $(date +%T) USR1/TERM -> stopping workers"; kill -TERM "$PID" 2>/dev/null' USR1 TERM
while kill -0 "$PID" 2>/dev/null; do wait "$PID"; RC=$?; done
wait "$PID" 2>/dev/null; R2=$?; [ "$R2" -ne 127 ] && RC=$R2
echo "[selfplay] launcher exited rc=$RC"
cat "$OUT/stats_total.json" 2>/dev/null
exit "${RC:-0}"
