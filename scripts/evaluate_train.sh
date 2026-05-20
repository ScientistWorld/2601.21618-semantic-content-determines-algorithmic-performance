#!/bin/bash
# Train-slice evaluation script for the WhatCounts benchmark.
#
# Usage:
#   bash scripts/evaluate_train.sh                    # defaults
#   bash scripts/evaluate_train.sh method/responses   # custom responses dir

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring

RESPONSES_DIR="${1:-method/responses}"
OUTPUT_PATH="scoring/scores_train.json"

echo "WhatCounts Train-Slice Evaluation"
echo "================================="
echo "Responses: $RESPONSES_DIR"
echo ""

python3 eval/train/score.py "$RESPONSES_DIR" "$OUTPUT_PATH"

echo ""
echo "Done. Results in $OUTPUT_PATH"
