#!/bin/bash
# Hidden test for the WhatCounts gym. Takes no arguments.
#
# Runs every submission in method/submissions/*.json through the gym-owned
# inference harness (eval/test/engine.py) on fresh lists that exist only inside
# eval/test/, and writes scoring/scores_test.json. No submission code runs; the
# gym renders every prompt, decodes greedily and parses the answers itself.
# A submission that is invalid, cannot be loaded or crashes gets the worst value
# of every metric in every experiment; with no submission on disk the file holds
# a "no_submission" entry with worst values.
#
# Needs one CUDA GPU (about one GPU-hour per 14B submission on an A100 80GB).
# Exit code 2 means the machine has no usable GPU (no scores are written).

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
OUTPUT_PATH="scoring/scores_test.json"
rm -f "$OUTPUT_PATH"

echo "WhatCounts hidden test"
echo "======================"
python3 -I eval/test/run.py --output "$OUTPUT_PATH"
status=$?
echo ""
echo "Exit status $status. Results in $OUTPUT_PATH"
exit $status
