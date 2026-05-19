#!/bin/bash
# Held-out test-slice evaluation script for the WhatCounts benchmark.
#
# Usage:
#   bash scripts/evaluate_test.sh                    # defaults
#   bash scripts/evaluate_test.sh method/responses   # custom responses dir

set -e

cd /home/user

mkdir -p scoring

RESPONSES_DIR="${1:-method/responses}"

echo "WhatCounts Held-Out Test Evaluation"
echo "==================================="
echo "Responses: $RESPONSES_DIR"
echo ""

python3 eval/test/score.py "$RESPONSES_DIR" "scoring/scores_test.json"

echo ""
echo "Done. Results in scoring/scores_test.json"
