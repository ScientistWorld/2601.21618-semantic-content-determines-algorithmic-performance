#!/bin/bash
# Evaluation script for WhatCounts benchmark.
#
# Usage:
#   bash scripts/evaluate.sh                    # defaults
#   bash scripts/evaluate.sh method/responses   # custom responses dir

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p scoring

RESPONSES_DIR="${1:-method/responses}"

echo "WhatCounts Evaluation"
echo "====================="
echo "Responses: $RESPONSES_DIR"
echo ""

python3 eval/score.py "$RESPONSES_DIR" "scoring/scores.json"

echo ""
echo "Done. Results in scoring/scores.json"
