#!/bin/bash
# Submit the standard search-tuning matrix: baseline (defaults) vs one-parameter variants at 400 and 800 nodes.
#   scripts/tune_search.sh                      # submits 18 jobs (one PVC card each) via slurm/mcts_match.slurm
#   DRY=1 scripts/tune_search.sh                # just print the commands
#   PREFIX=r6_ ...                              # tag prefix (required when a <tag> dir already exists)
#   MODEL=... GAMES=600 NODES_LIST="400 800" VARIANTS="c_puct=3.0 ..." scripts/tune_search.sh
# Every job plays the same openings (common random numbers).  In each job A = the variant and B = the baseline
# (defaults), so Elo(A-B) in <OUT>/summary.json is positive when the variant is better.
cd "$(dirname "$0")/.."
NODES_LIST="${NODES_LIST:-400 800}"
GAMES="${GAMES:-600}"
VARIANTS="${VARIANTS:-c_puct=1.5 c_puct=2.5 c_puct=3.0 fpu_reduction=0.2 fpu_reduction=0.5 policy_temperature=1.2 policy_temperature=1.5 tree_reuse=1}"
MODEL="${MODEL:-$SCRATCH/chess/runs/large_pvc/export.pt}"
for n in $NODES_LIST; do
    for v in $VARIANTS; do
        tag="$(echo "${PREFIX:-}${v}_n${n}" | tr -c 'A-Za-z0-9._=\n-' '_')"
        # an existing <tag> dir would be RESUMED (old results reused) -> refuse; set PREFIX=r6_ etc. for a new round
        if [ -z "${DRY:-}" ] && [ -e "$SCRATCH/chess/mm/$tag" ]; then echo "SKIP $tag: $SCRATCH/chess/mm/$tag exists (set PREFIX)"; continue; fi
        cmd=(env A="$MODEL:$v" B=":" MODEL="$MODEL" NODES="$n" GAMES="$GAMES" TAG="$tag" sbatch -J "mm-$tag" slurm/mcts_match.slurm)
        if [ -n "${DRY:-}" ]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
    done
done
