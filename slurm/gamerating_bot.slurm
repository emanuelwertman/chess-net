#!/bin/bash
# Game-rating estimate of a model (chessnet.gamerating botmoves + fit) on one Intel PVC card. Needs the joined file
# of slurm/gamerating_collect.slurm.
#   sbatch slurm/gamerating_bot.slurm
# Env overrides: MODEL (default $SCRATCH/chess/runs/$RUN/export.pt), NODES (default "0 50 200 800"),
#   RUN (default large_pvc), DATA (default $SCRATCH/chess/gamerating), N_PER_BIN (default 400),
#   SHARD (i/n, default 0/1: play every n-th sampled position), FIT (default 1; 0 skips the fit, e.g. when several jobs split the node counts: then run
#   slurm/gamerating_fit.slurm with --dependency=afterany:<jobs>). sbatch --time=HH:MM:SS sets the budget.
# botmoves is resumable (positions already played are kept in $DATA/botmoves_<key>_n<nodes>.json); fit runs at the end on
# whatever exists and merges "game" into $SCRATCH/chess/runs/$RUN/elo.json (keys as in elo_pvc.slurm) and writes
# $DATA/report_<RUN>.md. Fetch with scripts/fetch_models.sh $RUN.
#SBATCH --job-name=gamerating-bot
#SBATCH --partition=pvc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:pvc:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source slurm/xpu_env.sh
RUN="${RUN:-large_pvc}"
RUN_DIR="$SCRATCH/chess/runs/$RUN"
MODEL="${MODEL:-$RUN_DIR/export.pt}"
NODES="${NODES:-0 50 200 800}"
DATA="${DATA:-$SCRATCH/chess/gamerating}"
JOINED="$DATA/joined.jsonl.zst"
[ -f "$MODEL" ] || { echo "[gamerating] no model $MODEL"; exit 1; }
[ -f "$JOINED" ] || { echo "[gamerating] no $JOINED (run slurm/gamerating_collect.slurm)"; exit 1; }
echo "[gamerating] model: $MODEL nodes: $NODES"

timeout 300 python scripts/gpu_preflight.py --timeout 120 --expect 1 || { echo "[gamerating] PREFLIGHT FAILED"; exit 1; }

# botmoves budget: job end minus 20 min (fit + margin); rerun to continue
END=${SLURM_JOB_END_TIME:-$(( $(date +%s) + 10800 ))}
BOT_SECS=$(( END - $(date +%s) - 1200 )); [ "$BOT_SECS" -lt 600 ] && BOT_SECS=600
echo "[gamerating] botmoves budget ${BOT_SECS}s"
timeout "$BOT_SECS" python -u -m chessnet.gamerating botmoves --joined "$JOINED" --model "$MODEL" --nodes $NODES \
    --out-dir "$DATA" --n-per-bin "${N_PER_BIN:-400}" --batch-size 64 --device auto --shard "${SHARD:-0/1}" \
    --name-root "$RUN_DIR" --key-prefix "$RUN/"
rc=$?
echo "[gamerating] botmoves rc=$rc"
[ "${FIT:-1}" = "0" ] && exit $rc

timeout 900 python -u -m chessnet.gamerating fit --joined "$JOINED" --bot "$DATA/botmoves_${RUN}_"*.json \
    --elo-json "$RUN_DIR/elo.json" --report "$DATA/report_$RUN.md" --pov "${POV:-white}"   # eval DB cp is from White's view (checked: Black-to-move PVs ascend)
rc2=$?
echo "[gamerating] fit rc=$rc2"; cat "$RUN_DIR/elo.json" 2>/dev/null
[ $rc -eq 0 ] && exit $rc2 || exit $rc
