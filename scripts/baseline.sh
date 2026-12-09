#!/bin/bash
# Score the simple baseline submissions in baseline/submissions/ on the train
# split and write scoring/baseline_scores.json. Needs one CUDA GPU.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python3 -I eval/train/run.py --specs baseline/submissions/*.json --output scoring/baseline_scores.json "$@"
echo "Done. Results in scoring/baseline_scores.json"
