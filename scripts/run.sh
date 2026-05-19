#!/bin/bash
# ResearchGym train/test split evaluation job.

set -euo pipefail

cd /home/user

echo "========================================"
echo "WhatCounts Train/Test Evaluation"
echo "Date: $(date)"
echo "========================================"
echo ""

echo "Python: $(python3 --version)"
echo "Responses:"
find method/responses -maxdepth 1 -type f -name 'responses_*.json' -printf '  %f\n' | sort
echo ""

bash scripts/evaluate_train.sh method/responses
bash scripts/evaluate_test.sh method/responses

echo ""
echo "Generated score files:"
ls -l scoring/scores_train.json scoring/scores_test.json
echo ""
echo "Job complete. Date: $(date)"
echo "========================================"
