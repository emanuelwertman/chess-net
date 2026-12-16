#!/bin/bash
# Game-rating fit only (chessnet.gamerating fit) on a CPU node: combines every $DATA/botmoves_<RUN>_*.json, merges
# "game" into $SCRATCH/chess/runs/$RUN/elo.json and writes $DATA/report_<RUN>.md.
#   sbatch --dependency=afterany:<bot jobs> slurm/gamerating_fit.slurm
#SBATCH --job-name=gamerating-fit
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module purge >/dev/null 2>&1
source slurm/xpu_env.sh >/dev/null 2>&1 || true   # venv only; no GPU used
export CHESSNET_DEVICE=cpu
RUN="${RUN:-large_pvc}"
RUN_DIR="$SCRATCH/chess/runs/$RUN"
DATA="${DATA:-$SCRATCH/chess/gamerating}"
timeout 1500 python -u -m chessnet.gamerating fit --joined "$DATA/joined.jsonl.zst" --bot "$DATA/botmoves_${RUN}_"*.json \
    --elo-json "$RUN_DIR/elo.json" --report "$DATA/report_$RUN.md" --pov "${POV:-white}"
rc=$?
echo "[gamerating] fit rc=$rc"; cat "$RUN_DIR/elo.json" 2>/dev/null
exit $rc
