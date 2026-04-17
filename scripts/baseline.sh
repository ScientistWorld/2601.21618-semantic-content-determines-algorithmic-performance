#!/bin/bash
# Run simple non-LLM baselines for the WhatCounts benchmark.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "WhatCounts Baseline Evaluation"
echo "=============================="

QUESTIONS_PER_RANGE="${QUESTIONS_PER_RANGE:-20}"
SEED="${SEED:-42}"

python3 -m baseline.baselines \
    --questions-per-range "$QUESTIONS_PER_RANGE" \
    --seed "$SEED" \
    --output-dir baseline/responses

python3 eval/score.py baseline/responses scoring/baseline_scores.json

echo ""
echo "Baseline evaluation complete."
