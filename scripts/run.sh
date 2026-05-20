#!/bin/bash
# Compute-job entrypoint for the WhatCounts reproduction.
#
# Configurable environment variables:
#   MODEL_NAME=qwen2.5-14b
#   MODEL_TYPE=local
#   EXPERIMENTS="original explicit_separator xml_wrapped"
#   QUESTIONS_PER_RANGE=20
#
# The script runs the paper's benchmark method, then refreshes the full and
# split score artifacts from the saved method outputs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PWD/data/downloads/hf_cache}"

MODEL_NAME="${MODEL_NAME:-qwen2.5-14b}"
MODEL_TYPE="${MODEL_TYPE:-local}"
EXPERIMENTS="${EXPERIMENTS:-original explicit_separator xml_wrapped}"
QUESTIONS_PER_RANGE="${QUESTIONS_PER_RANGE:-20}"

echo "========================================"
echo "WhatCounts Reproduction Job"
echo "Date: $(date)"
echo "Python: $(python3 --version)"
echo "Model: $MODEL_TYPE / $MODEL_NAME"
echo "Experiments: $EXPERIMENTS"
echo "Questions per range: $QUESTIONS_PER_RANGE"
echo "========================================"
echo ""

if [ "$MODEL_TYPE" = "local" ]; then
    MODEL_DIR_NAME="$MODEL_NAME"
    case "$(printf '%s' "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')" in
        qwen2.5-1.5b|qwen2.5-1.5b-instruct) MODEL_DIR_NAME="Qwen2.5-1.5B-Instruct" ;;
        qwen2.5-7b|qwen2.5-7b-instruct) MODEL_DIR_NAME="Qwen2.5-7B-Instruct" ;;
        qwen2.5-14b|qwen2.5-14b-instruct) MODEL_DIR_NAME="Qwen2.5-14B-Instruct" ;;
        qwen3-1.7b|qwen3-1.7b-instruct) MODEL_DIR_NAME="Qwen3-1.7B" ;;
    esac
    test -e "data/downloads/$MODEL_DIR_NAME/config.json"
fi

for EXPERIMENT in $EXPERIMENTS; do
    echo ""
    echo "Running experiment: $EXPERIMENT"
    MODEL_NAME="$MODEL_NAME" \
    MODEL_TYPE="$MODEL_TYPE" \
    QUESTIONS_PER_RANGE="$QUESTIONS_PER_RANGE" \
    EXPERIMENT="$EXPERIMENT" \
        bash scripts/method.sh
done

echo ""
echo "Refreshing full and split scores..."
bash scripts/evaluate.sh method/responses
bash scripts/evaluate_train.sh method/responses
bash scripts/evaluate_test.sh method/responses

echo ""
echo "Generated score files:"
ls -l scoring/scores.json scoring/scores_train.json scoring/scores_test.json
echo ""
echo "Job complete. Date: $(date)"
