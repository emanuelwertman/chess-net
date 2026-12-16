#!/bin/bash
# Human reference data for the game-rating estimate (chessnet.gamerating collect): rated blitz/rapid games of the
# listed months -> candidate positions -> join with the Lichess eval DB. CPU only, resumable (finished months,
# plans and the joined file are skipped; rerun the same command after a timeout).
#   sbatch slurm/gamerating_collect.slurm
# Env overrides: MONTHS (default "2026-09 2026-10 2026-11"), OUT (default $SCRATCH/chess/gamerating),
#   TARGET (joined positions wanted per rating bin and time class, default 600).
# Expected: the PGN reader of a month is one core (~140 MB/s of PGN text), so the three months run as parallel
# processes sharing the 16 cores: plan pass ~25-40 min, parse pass ~25-40 min, eval DB scan + join ~15-20 min
# (about 1M lines/s on one core, 418.7M lines). Memory: < 8 GB measured/estimated (about 210 B per distinct FEN key,
# <= 15M keys), 24G leaves headroom; memory is billed like cores (5.08 GB/core), so 16 cores already cover it.
#SBATCH --job-name=gamerating-collect
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=03:15:00
#SBATCH --output=logs/%x-%j.out

set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module purge
module load GCCcore/13.3.0 Python/3.12.3
source "$SCRATCH/chess/venv/bin/activate"

RAW="$SCRATCH/chess/raw"
OUT="${OUT:-$SCRATCH/chess/gamerating}"
MONTHS="${MONTHS:-2026-09 2026-10 2026-11}"
TARGET="${TARGET:-600}"
mkdir -p "$OUT" logs
PGNS=""
for m in $MONTHS; do PGNS="$PGNS $RAW/lichess_db_standard_rated_$m.pgn.zst"; done
echo "[gamerating] host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} out=$OUT pgn:$PGNS"

# plan + parse: 6600 s cap (each month's plan and candidate file is kept when finished)
timeout 6600 python -u -m chessnet.gamerating collect --pgn $PGNS --eval-db "$RAW/lichess_db_eval.jsonl.zst" \
    --out-dir "$OUT" --steps plan,parse --workers "${SLURM_CPUS_PER_TASK:-16}" --target-joined "$TARGET"
rc=$?
[ $rc -eq 0 ] || { echo "[gamerating] plan/parse rc=$rc (rerun to resume)"; exit $rc; }

# eval DB scan + join: single process
timeout 3000 python -u -m chessnet.gamerating collect --pgn $PGNS --eval-db "$RAW/lichess_db_eval.jsonl.zst" \
    --out-dir "$OUT" --steps join --workers 1 --target-joined "$TARGET"
rc=$?
echo "[gamerating] done rc=$rc"; cat "$OUT/joined.jsonl.zst.meta.json" 2>/dev/null | head -c 600; echo
exit $rc
