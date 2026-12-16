#!/bin/bash
# Array job: one Lichess month (.pgn.zst) per array task.
#   ls $SCRATCH/chess/raw/lichess_db_standard_rated_*.pgn.zst > $SCRATCH/chess/month_files.txt
#   N=$(wc -l < $SCRATCH/chess/month_files.txt)
#   sbatch --array=1-$N slurm/prepare_pgn.slurm $SCRATCH/chess/month_files.txt
# SLURM_ARRAY_TASK_ID (1-based) selects the line of the list file.
#
# Output per month: $SCRATCH/chess/shards/games/<month>/train/<month>_*.npz and .../val/<month>_*.npz
# Shard names carry the month prefix so they never collide. The training config lists directories
# (the loader reads *.npz non-recursively in each listed dir), e.g.
#   data.train_dirs: [$SCRATCH/chess/shards/games/2024-01/train, $SCRATCH/chess/shards/games/2024-02/train]
#   data.val_dirs:   [$SCRATCH/chess/shards/games/2024-01/val]
#SBATCH --job-name=prep_pgn
#SBATCH --partition=cpu            # ACES CPU partition (96 cores/node)
##SBATCH --account=ACCOUNT        # optional: your default ACES account is used when omitted (see `myproject`)
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%A_%a.out

set -euo pipefail
LIST=${1:?usage: sbatch --array=1-N prepare_pgn.slurm FILE_LIST.txt [extra pgn.py args]}
shift || true
module purge
module load GCCcore/13.3.0 Python/3.12.3               # ACES modules (verified 2026-12); no CUDA module: pip torch wheels bundle CUDA
source "$SCRATCH/chess/venv/bin/activate"

IN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
[[ -n "$IN" ]] || { echo "no line $SLURM_ARRAY_TASK_ID in $LIST"; exit 1; }
MONTH=$(basename "$IN" | sed -E 's/.*([0-9]{4}-[0-9]{2}).*/\1/')
OUT="$SCRATCH/chess/shards/games/$MONTH"
echo "input=$IN month=$MONTH out=$OUT workers=$SLURM_CPUS_PER_TASK"

# Main process only decompresses/splits; give workers all but ~1 core? Main is mostly idle-waiting on
# decompress, so using all cores for workers is fine.
python -m chessnet.prepare.pgn --input "$IN" --out-dir "$OUT" --prefix "$MONTH" \
  --workers "$SLURM_CPUS_PER_TASK" --min-elo 2000 --min-base-time 180 \
  --val-fraction 0.01 --shard-size 1000000 "$@"
