#!/bin/bash
# ResearchGym train/test split scoring entrypoint.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

export PYTHONUNBUFFERED=1

echo "========================================"
echo "WhatCounts Split Evaluation Job"
echo "Date: $(date)"
echo "Python: $(python3 --version)"
echo "========================================"
echo ""

echo "Scoring saved method responses:"
find method/responses -maxdepth 1 -type f -name 'responses_*.json' -printf '  %f\n' | sort
echo ""

bash scripts/evaluate_train.sh method/responses
bash scripts/evaluate_test.sh method/responses

echo ""
echo "Generated split score files:"
ls -l scoring/scores_train.json scoring/scores_test.json
echo ""
echo "Job complete. Date: $(date)"
