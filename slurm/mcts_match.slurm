#!/bin/bash
# A/B match of two engine configurations at fixed nodes/move (scripts/mcts_match.py) on one Intel PVC card:
# one inference server owns the card (bf16 + torch.compile; hosts both sides' networks), WORKERS CPU-only worker
# processes play games in parallel and send their positions to it.  All configuration via env vars:
#   A, B     side specs "MODEL[:key=value,...]" (B may omit MODEL = A's); keys: c_puct c_puct_base fpu_reduction
#            virtual_loss batch_size min_rounds policy_temperature tree_reuse.  Default A = $MODEL (defaults), B required.
#   NODES    new nodes per move (default 400)        GAMES   total games, paired (default 600)
#   OUT      output dir (default $SCRATCH/chess/mm/<TAG>); TAG defaults to a name built from B and NODES
#   WORKERS  parallel games (default 28, ~1 core each; tune with a short run, see games/h)
#   COMMON   options applied to both sides, e.g. "batch_size=32"
#   MODEL    default model ($SCRATCH/chess/runs/large_pvc/export.pt)    OPENINGS  suite JSON (default data/openings_balanced.json)
#   EXTRA    extra mcts_match.py args (e.g. "--max-plies 400")
#   B="c_puct=2.5" NODES=400 GAMES=600 sbatch slurm/mcts_match.slurm      # many of these can run in parallel
# Resumable: games are appended to $OUT/games.jsonl; rerun the same command (same settings) to continue.
#SBATCH --job-name=mcts-match
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=32            # WORKERS + server + main
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/xpu_env.sh
export OMP_NUM_THREADS=1
MODEL="${MODEL:-$SCRATCH/chess/runs/large_pvc/export.pt}"
A="${A:-$MODEL}"
: "${B:?set B, e.g. B=c_puct=2.5 (or B=/path/model.pt for a network comparison)}"
NODES="${NODES:-400}"
GAMES="${GAMES:-600}"
WORKERS="${WORKERS:-28}"
TAG="${TAG:-$(echo "${B}_n${NODES}" | tr -c 'A-Za-z0-9._=\n-' '_' | tr -s '_')}"
OUT="${OUT:-$SCRATCH/chess/mm/$TAG}"
OPENINGS="${OPENINGS:-data/openings_balanced.json}"
mkdir -p "$OUT"
# a B that is only options needs the leading ':' ("c_puct=2.5" -> ":c_puct=2.5"); a path stays as is
case "$B" in *.pt*) ;; :*) ;; *) B=":$B";; esac
timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect 1 || { echo "[mcts_match] PREFLIGHT FAILED"; exit 1; }
END=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 14400 ))}
SECS=$(( END - $(date +%s) - 300 )); [ "$SECS" -lt 300 ] && SECS=300
echo "[mcts_match] A=$A B=$B nodes=$NODES games=$GAMES out=$OUT timeout=${SECS}s"
timeout "$SECS" python -u scripts/mcts_match.py --a "$A" --b "$B" --model "$MODEL" --common "${COMMON:-}" \
    --nodes "$NODES" --games "$GAMES" --openings "$OPENINGS" --device xpu:0 --server on --workers "$WORKERS" --torch-threads 1 \
    --out "$OUT" ${EXTRA:-}
rc=$?
echo "[mcts_match] done rc=$rc"; cat "$OUT/summary.json" 2>/dev/null | head -30
exit $rc
