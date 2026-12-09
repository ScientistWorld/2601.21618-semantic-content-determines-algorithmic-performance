#!/bin/bash
# Train evaluation for the WhatCounts gym.
#
# Runs every submission in method/submissions/*.json through the gym-owned
# inference harness (eval/train/engine.py) on the paper's released lists
# (data/official_questions.json, first 10 of 20 lists per class x range cell)
# and writes scoring/scores_train.json. The hidden test runs the same harness
# with the same rules on fresh lists it never shows.
#
# Extra arguments are passed through, e.g. for a quick development run:
#   bash scripts/evaluate_train.sh --per-cell 3 --experiments whatcounts_main
# Needs one CUDA GPU. Generations are cached in eval/train/_cache/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
OUTPUT_PATH="scoring/scores_train.json"

echo "WhatCounts train evaluation"
echo "==========================="
python3 -I eval/train/run.py --output "$OUTPUT_PATH" "$@"
echo ""
echo "Done. Results in $OUTPUT_PATH"
