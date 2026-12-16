#!/bin/bash
# Speed probe on Intel PVC cards (no dataset needed: synthetic batches through the real train step).
#   1 card : sbatch --gres=gpu:pvc:1 --cpus-per-task=2  --mem=32G --time=00:30:00 slurm/pvc_probe.slurm
#   8 cards: sbatch --gres=gpu:pvc:8 --cpus-per-task=16 --mem=64G --time=00:30:00 slurm/pvc_probe.slurm
# BATCHES (per rank) and BUCKETS (DDP bucket MB; multi-card only) can be overridden via env.
# Results: logs/pvc-probe-<job>.out and $SCRATCH/chess/probe/<job>.jsonl
#SBATCH --job-name=pvc-probe
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
NGPUS="${SLURM_GPUS_ON_NODE:-1}"
source slurm/xpu_env.sh
OUT="${SCRATCH}/chess/probe/${SLURM_JOB_ID}.jsonl"; mkdir -p "$(dirname "$OUT")"
CONFIG="${CONFIG:-configs/large.yaml}"
BATCHES="${BATCHES:-}"
python -c "import torch; print('torch', torch.__version__, 'xpu', torch.xpu.is_available(), torch.xpu.device_count())"

# every card answers within 2 minutes, and all cards Slurm gave us are visible
timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect "$NGPUS" || { echo "[probe] PREFLIGHT FAILED"; exit 1; }

if [ "$NGPUS" -eq 1 ]; then
    B="${BATCHES:-512,1024,2048,4096}"
    echo "[probe] 1 card, compile default, batches $B"
    timeout 1200 python scripts/device_probe.py --config "$CONFIG" --batch-sizes "$B" --warmup 15 --steps 40 \
        --compile-mode default --out "$OUT" || echo "[probe] compiled run failed rc=$?"
    echo "[probe] 1 card, eager, batch 2048"
    timeout 300 python scripts/device_probe.py --config "$CONFIG" --batch-sizes 2048 --warmup 5 --steps 20 \
        --no-compile --out "$OUT" || echo "[probe] eager run failed rc=$?"
else
    B="${BATCHES:-512,1024,2048}"
    for bucket in ${BUCKETS:-25 128}; do
        echo "[probe] $NGPUS cards, bucket ${bucket}MB, batches/rank $B"
        timeout 900 torchrun --standalone --nproc_per_node="$NGPUS" scripts/device_probe.py --config "$CONFIG" \
            --batch-sizes "$B" --warmup 15 --steps 40 --compile-mode default --bucket-mb "$bucket" --out "$OUT" \
            || echo "[probe] ddp run (bucket $bucket) failed rc=$?"
    done
fi
echo "[probe] done"; cat "$OUT" 2>/dev/null
