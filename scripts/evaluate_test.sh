#!/bin/bash
# Held-out test-slice evaluation script for the WhatCounts benchmark.
#
# Usage:
#   bash scripts/evaluate_test.sh                    # defaults
#   bash scripts/evaluate_test.sh method/responses   # custom responses dir

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring

RESPONSES_DIR="${1:-method/responses}"
OUTPUT_PATH="scoring/scores_test.json"

echo "WhatCounts Held-Out Test Evaluation"
echo "==================================="
echo "Responses: $RESPONSES_DIR"
echo ""

python3 eval/test/score.py "$RESPONSES_DIR" "$OUTPUT_PATH"

echo ""
echo "Done. Results in $OUTPUT_PATH"
