#!/bin/bash
#SBATCH --job-name=serve-bench
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
cd $SCRATCH/chess/code && source slurm/xpu_env.sh
export OMP_NUM_THREADS=1
timeout 2700 python scripts/serve_bench.py --model $SCRATCH/chess/runs/large_pvc/export.pt --device xpu:0 \
    --workers 8,16,28 --games 4,8,16 --seconds 75
