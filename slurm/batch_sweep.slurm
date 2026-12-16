#!/bin/bash
# MCTS batch-size sweep (scripts/batch_sweep.py) on one Intel PVC card.
#   RUNS="200:8 200:16 200:32 200:64" sbatch slurm/batch_sweep.slurm
#SBATCH --job-name=batch-sweep
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/xpu_env.sh
MODEL="${MODEL:-$SCRATCH/chess/runs/large_pvc/exports/step_0400000.pt}"
SAMPLE="${SAMPLE:-$SCRATCH/chess/elo/puzzle_sample_1000.csv}"
mkdir -p "$SCRATCH/chess/elo"
timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect 1 || { echo "[sweep] PREFLIGHT FAILED"; exit 1; }
timeout 6900 python scripts/batch_sweep.py --model "$MODEL" --sample "$SAMPLE" --runs $RUNS \
    --out "$SCRATCH/chess/elo/batch_sweep.jsonl"
echo "[sweep] done rc=$?"
