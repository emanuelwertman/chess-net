#!/bin/bash
# Short end-to-end GPU check before the real run: CUDA/bf16, torch.compile (same mode as
# large.yaml), 20x256 training throughput, checkpoint resume, optional 2-GPU DDP, GPU eval and
# MCTS nodes/s. Uses the small debug shards, so it needs no prepared Lichess months.
#
#   rsync data/debug* to $SCRATCH/chess/data_debug*/ first (see README), then:
#   sbatch slurm/gpu_smoke.slurm                                   # 1 GPU
#   sbatch --gres=gpu:h100:2 --cpus-per-task=16 slurm/gpu_smoke.slurm   # also tests DDP
#
# Short time limit on purpose: short jobs get backfilled much sooner on the busy gpu partition.
#SBATCH --job-name=chess-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module purge
module load GCCcore/13.3.0 Python/3.12.3
source "$SCRATCH/chess/venv/bin/activate"
export PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/chess/inductor_cache"
NGPUS="${SLURM_GPUS_ON_NODE:-1}"
D="$SCRATCH/chess"
OUT="$D/runs_smoke"
rm -rf "$OUT"; mkdir -p "$OUT"

declare -A RC
step() { local name=$1; shift; echo; echo "================ $name  ($(date +%T))"; local t0=$SECONDS; "$@"; RC[$name]=$?; echo "---- $name rc=${RC[$name]} in $((SECONDS-t0))s"; }

COMMON=(
  "data.train_dirs=[$D/data_debug/train,$D/data_debug_evals/train]"
  "data.val_dirs=[$D/data_debug/val]"
  data.max_positions=null data.max_val_positions=20000
  train.warmup_steps=50 train.val_every=200 train.log_every=50 train.max_hours=null
  "run.out_dir=$OUT" run.tensorboard=false
)

step env nvidia-smi
step torch python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
PY

# 20x256 (large.yaml) on 1 GPU with compile: throughput of the real model.
step train_1gpu python -m chessnet.train --config configs/large.yaml --no-resume \
  --set "${COMMON[@]}" train.total_steps=400 run.name=gpu1
# Auto-resume: must start from step 400, not 0.
step resume_1gpu python -m chessnet.train --config configs/large.yaml \
  --set "${COMMON[@]}" train.total_steps=500 run.name=gpu1

if [ "$NGPUS" -ge 2 ]; then
  step train_ddp torchrun --standalone --nproc_per_node="$NGPUS" -m chessnet.train \
    --config configs/large.yaml --no-resume --set "${COMMON[@]}" train.total_steps=300 run.name=gpu$NGPUS
fi

EXPORT="$OUT/gpu1/export.pt"
step eval_val python -m chessnet.evaluate val --model "$EXPORT" --data "$D/data_debug/val" --device cuda
if [ -f "$D/raw/lichess_db_puzzle.csv.zst" ]; then
  step puzzles_policy python -m chessnet.evaluate puzzles --model "$EXPORT" \
    --puzzles "$D/raw/lichess_db_puzzle.csv.zst" --limit 5000 --nodes 0 --device cuda
  step puzzles_mcts python -m chessnet.evaluate puzzles --model "$EXPORT" \
    --puzzles "$D/raw/lichess_db_puzzle.csv.zst" --limit 300 --nodes 200 --device cuda
fi
step mcts_nps python - "$EXPORT" <<'PY'
import sys, time, chess
from chessnet.search import Evaluator, MCTS
ev = Evaluator.from_export(sys.argv[1], "cuda")
board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8")
for bs in (16, 32, 64):
    ev.cache.clear() if hasattr(ev, "cache") else None
    m = MCTS(ev, batch_size=bs)
    t = time.time(); r = m.search(board.copy(), nodes=4000); dt = time.time() - t
    print(f"batch {bs:3d}: {r.nodes} nodes in {dt:.2f}s = {r.nodes/dt:,.0f} nodes/s  best {r.best_move}")
PY

echo; echo "================ SUMMARY"
for k in "${!RC[@]}"; do echo "$k rc=${RC[$k]}"; done | sort
grep -h "pos/s" "$OUT"/gpu*/metrics.jsonl >/dev/null 2>&1 || true
