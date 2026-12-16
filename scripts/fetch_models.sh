#!/usr/bin/env bash
# Copy training snapshots (and the latest best export) from ACES into ./models/<run>/ so the
# web UI / UCI engine can load them locally. Only new or changed files are transferred.
#   scripts/fetch_models.sh [run_name=large] [ssh_host=aces]
# Needs a working `ssh aces` (see README) and a valid ACES key (they expire every 49 h).
set -euo pipefail
RUN="${1:-large}"
HOST="${2:-aces}"
REMOTE_SCRATCH=$(ssh -o BatchMode=yes "$HOST" 'echo $SCRATCH' 2>/dev/null | tail -1)
[ -n "$REMOTE_SCRATCH" ] || { echo "could not reach $HOST (expired ACES key?)" >&2; exit 1; }
SRC="$REMOTE_SCRATCH/chess/runs/$RUN"
DEST="$(cd "$(dirname "$0")/.." && pwd)/models/$RUN"
mkdir -p "$DEST"
echo "fetching $HOST:$SRC -> $DEST"
rsync -av --include 'exports/' --include 'exports/*.pt' --include 'export.pt' --include 'metrics.jsonl' --include 'elo.json' \
      --exclude '*' "$HOST:$SRC/" "$DEST/" 2>/dev/null
# export.pt = best-so-far EMA model (by val loss); exports/step_*.pt = numbered snapshots.
ls -la "$DEST" "$DEST/exports" 2>/dev/null || true
# elo.json (from slurm/elo_pvc.slurm) is fetched next to the run and merged into models/elo.json,
# which keeps entries for other runs (keys are already prefixed with the run name).
if [ -f "$DEST/elo.json" ]; then
    ROOT="$(cd "$(dirname "$0")/.." && pwd)"
    PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python3
    PYTHONPATH="$ROOT" "$PY" -m chessnet.elo merge --into "$ROOT/models/elo.json" "$DEST/elo.json" || echo "elo merge failed" >&2
fi
