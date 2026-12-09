#!/bin/bash
# Score every submission in method/submissions/ on the paper's released lists
# and write scoring/scores.json (same harness and split as evaluate_train.sh;
# pass --per-cell 20 to use all 480 released lists per experiment).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python3 -I eval/train/run.py --output scoring/scores.json "$@"
echo "Done. Results in scoring/scores.json"
