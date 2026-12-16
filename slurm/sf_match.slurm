#!/bin/bash
# Bot vs Stockfish UCI_Elo rating games (scripts/sf_match.py) on one Intel PVC card: the bot's network on the GPU,
# Stockfish (1 thread per game) on the job's CPU cores.  One inference server owns the card; WORKERS CPU-only worker
# processes play games in parallel (each = a bot process + a 1-thread Stockfish, both mostly alternating, so about
# 1.3 cores per game) and send their positions to the server.
#   NODES=800 GAMES=300 START=3100 sbatch slurm/sf_match.slurm
# Optional: SEARCH="solver=1,draw_score=0.1,tree_reuse=1" changes the bot's search (recorded in $OUT/config.json;
# use a separate OUT per variant).
# Resumable: games are appended to $OUT/games.jsonl; rerun the same command to continue.
#SBATCH --job-name=sf-match
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=32            # ~WORKERS x 1.3 cores + server
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/xpu_env.sh
export OMP_NUM_THREADS=1
MODEL="${MODEL:-$SCRATCH/chess/runs/large_pvc/export.pt}"
SF="${SF:-$SCRATCH/chess/tools/stockfish/src/stockfish}"
OUT="${OUT:-$SCRATCH/chess/sfmatch/n${NODES}}"
WORKERS="${WORKERS:-24}"
mkdir -p "$OUT"
timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect 1 || { echo "[sf_match] PREFLIGHT FAILED"; exit 1; }
END=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 14400 ))}
SECS=$(( END - $(date +%s) - 300 )); [ "$SECS" -lt 300 ] && SECS=300
timeout "$SECS" python -u scripts/sf_match.py --model "$MODEL" --stockfish "$SF" --device xpu:0 --server on \
    --settings "${NODES}:${GAMES}:${START}" --workers "$WORKERS" --torch-threads 1 --out "$OUT" \
    ${SEARCH:+--search "$SEARCH"}
rc=$?
echo "[sf_match] done rc=$rc"; cat "$OUT/summary.json" 2>/dev/null
exit $rc
