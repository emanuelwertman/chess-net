#!/bin/bash
#SBATCH --job-name=chess-eval
#SBATCH --partition=gpu                # ACES H100 nodes (2-day limit); gpu_debug (2h) for quick tests
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
##SBATCH --account=ACCOUNT        # optional: your default ACES account is used when omitted (see `myproject`)
#SBATCH --output=%x_%j.out

# Usage: sbatch slurm/evaluate.slurm [RUN_DIR_OR_EXPORT]
#   Arg is an export.pt file or a run dir containing export.pt; default $SCRATCH/chess/runs/large/export.pt
#   Overrides (env): VAL_DIR (one or more dirs, space separated), PUZZLES, OUT, LIMIT, STOCKFISH
set -euo pipefail

module purge
module load GCCcore/13.3.0 Python/3.12.3               # ACES modules (verified 2026-12); no CUDA module: pip torch wheels bundle CUDA
source "$SCRATCH/chess/venv/bin/activate"

MODEL="${1:-$SCRATCH/chess/runs/large/export.pt}"
[[ -d "$MODEL" ]] && MODEL="${MODEL%/}/export.pt"
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL"; exit 1; }
PUZZLES="${PUZZLES:-$SCRATCH/chess/raw/lichess_db_puzzle.csv.zst}"
VAL_DIR="${VAL_DIR:-$SCRATCH/chess/shards/games/2026-11/val}"
OUT="${OUT:-$SCRATCH/chess/eval/$(basename "$(dirname "$MODEL")")}"
LIMIT="${LIMIT:-20000}"
mkdir -p "$OUT"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "${SLURM_SUBMIT_DIR:-.}"

echo "== validation shards"
python -m chessnet.evaluate val --model "$MODEL" --device cuda --data $VAL_DIR \
    --max-positions 2000000 | tee "$OUT/val.json"

echo "== puzzles, policy only"
python -m chessnet.evaluate puzzles --model "$MODEL" --device cuda --puzzles "$PUZZLES" \
    --limit "$LIMIT" --nodes 0 | tee "$OUT/puzzles_policy.json"

echo "== puzzles, 800 nodes"
python -m chessnet.evaluate puzzles --model "$MODEL" --device cuda --puzzles "$PUZZLES" \
    --limit 5000 --nodes 800 | tee "$OUT/puzzles_n800.json"

# Optional: Stockfish match (needs a stockfish binary, e.g. STOCKFISH=/path/to/stockfish)
if [[ -n "${STOCKFISH:-}" ]]; then
  echo "== match vs Stockfish"
  python -m chessnet.evaluate match --model "$MODEL" --device cuda --stockfish "$STOCKFISH" \
      --elo "${ELO:-1800}" --games "${GAMES:-50}" --nodes 800 --pgn-out "$OUT/match.pgn" | tee "$OUT/match.json"
fi
