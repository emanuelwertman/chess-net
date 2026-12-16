#!/bin/bash
# Single CPU job: Lichess eval DB (.jsonl.zst) -> shards.
#   sbatch slurm/prepare_evals.slurm [extra evals.py args, e.g. --max-lines 200000000]
# Output: $SCRATCH/chess/shards/evals/{train,val}/evals_*.npz  (list these dirs in the training config)
#SBATCH --job-name=prep_evals
#SBATCH --partition=cpu            # ACES CPU partition (96 cores/node)
##SBATCH --account=ACCOUNT        # optional: your default ACES account is used when omitted (see `myproject`)
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out

set -euo pipefail
module purge
module load GCCcore/13.3.0 Python/3.12.3               # ACES modules (verified 2026-12); no CUDA module: pip torch wheels bundle CUDA
source "$SCRATCH/chess/venv/bin/activate"
IN=${EVALS_IN:-$SCRATCH/chess/raw/lichess_db_eval.jsonl.zst}
OUT=${EVALS_OUT:-$SCRATCH/chess/shards/evals}
# Optional speedup: pip install orjson (used automatically when importable).
python -m chessnet.prepare.evals --input "$IN" --out-dir "$OUT" --prefix evals \
  --workers "$SLURM_CPUS_PER_TASK" --val-fraction 0.01 --min-depth 20 --shard-size 1000000 "$@"
