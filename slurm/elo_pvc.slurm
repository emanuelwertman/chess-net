#!/bin/bash
# Puzzle-based Elo estimate (chessnet.elo rate) on one Intel PVC card.
#   sbatch slurm/elo_pvc.slurm
# Env overrides: MODELS (space separated .pt files), NODES (default "0 50 200 800"), RUN (default large_pvc),
#   PUZZLES, SAMPLE. Searches use MCTS min_rounds (batch <= ceil(nodes/32), max 64), like the web server.
#   0 50 200 800 1600 nodes take ~1.3 h per model on one card: sbatch --time=02:00:00 for that.
#   Default MODELS: $SCRATCH/chess/runs/$RUN/export.pt plus every exports/step_*.pt whose
#   step is a multiple of 100000. Results are merged into $SCRATCH/chess/runs/$RUN/elo.json with keys like
#   "$RUN/exports/step_0400000.pt" (the names the web UI uses locally; fetch with scripts/fetch_models.sh).
#SBATCH --job-name=elo-pvc
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/xpu_env.sh
RUN="${RUN:-large_pvc}"
RUN_DIR="$SCRATCH/chess/runs/$RUN"
PUZZLES="${PUZZLES:-$SCRATCH/chess/raw/lichess_db_puzzle.csv.zst}"
SAMPLE="${SAMPLE:-$SCRATCH/chess/elo/puzzle_sample_1000.csv}"
NODES="${NODES:-0 50 200 800}"
mkdir -p "$(dirname "$SAMPLE")"

if [ -z "${MODELS:-}" ]; then
    MODELS=""
    [ -f "$RUN_DIR/export.pt" ] && MODELS="$RUN_DIR/export.pt"
    for f in "$RUN_DIR"/exports/step_*.pt; do
        [ -f "$f" ] || continue
        s=$(basename "$f" .pt); s=$((10#${s#step_}))
        [ $((s % 100000)) -eq 0 ] && MODELS="$MODELS $f"
    done
fi
[ -n "$MODELS" ] || { echo "[elo] no models found under $RUN_DIR"; exit 1; }
echo "[elo] models: $MODELS"; echo "[elo] nodes: $NODES"

timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect 1 || { echo "[elo] PREFLIGHT FAILED"; exit 1; }

# stop 3 min before the job's end (sbatch --time sets the budget) so the python call can never hang past the job
END=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 5400 ))}
SECS=$(( END - $(date +%s) - 180 )); [ "$SECS" -lt 300 ] && SECS=300
timeout "$SECS" python -m chessnet.elo rate --puzzles "$PUZZLES" --sample-n 1000 --sample-file "$SAMPLE" \
    --model $MODELS --nodes $NODES --batch-size 64 --device auto \
    --out "$RUN_DIR/elo.json" --name-root "$RUN_DIR" --key-prefix "$RUN/"
rc=$?
echo "[elo] done rc=$rc"; cat "$RUN_DIR/elo.json" 2>/dev/null
exit $rc
