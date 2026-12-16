#!/bin/bash
#SBATCH --job-name=cov-probe
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
module purge; module load GCCcore/13.3.0 Python/3.12.3
source "$SCRATCH/chess/venv/bin/activate"
timeout 3400 python -u scripts/coverage_probe.py 20000
