#!/usr/bin/env bash
# Download Lichess data with resumable wget.
#   scripts/download_data.sh <dest_dir> [YYYY-MM ...] [--evals] [--puzzles]
# Nothing is downloaded unless at least one month / flag is given.
set -euo pipefail

usage() {
  cat <<EOF
Usage: $0 <dest_dir> [YYYY-MM ...] [--evals] [--puzzles]

  <dest_dir>   directory to download into (created if missing)
  YYYY-MM      Lichess standard rated game month(s) -> lichess_db_standard_rated_YYYY-MM.pgn.zst
  --evals      lichess_db_eval.jsonl.zst (Stockfish evaluation DB, large)
  --puzzles    lichess_db_puzzle.csv.zst

Example: $0 \$SCRATCH/chess/raw 2024-01 2024-02 --evals --puzzles
EOF
}

if [[ $# -lt 2 ]]; then usage; exit 1; fi
DEST=$1; shift
BASE=https://database.lichess.org
urls=()
for a in "$@"; do
  case "$a" in
    --evals)   urls+=("$BASE/lichess_db_eval.jsonl.zst") ;;
    --puzzles) urls+=("$BASE/lichess_db_puzzle.csv.zst") ;;
    -h|--help) usage; exit 0 ;;
    [0-9][0-9][0-9][0-9]-[0-1][0-9]) urls+=("$BASE/standard/lichess_db_standard_rated_${a}.pgn.zst") ;;
    *) echo "unknown argument: $a" >&2; usage; exit 1 ;;
  esac
done
mkdir -p "$DEST"
for u in "${urls[@]}"; do
  f="$DEST/$(basename "$u")"
  echo ">>> $u"
  wget -c --progress=dot:giga -O "$f" "$u" || { echo "FAILED: $u" >&2; exit 1; }
  ls -l "$f"
done
echo "Done. Sizes:"
du -h "$DEST"/*.zst
