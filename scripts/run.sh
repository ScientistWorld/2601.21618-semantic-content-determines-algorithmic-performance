#!/bin/bash
# WhatCounts compute entrypoint.
#
# Default mode runs the actual benchmark method and evaluates scoring/scores.json.
# Use RUN_MODE=split_eval for the ResearchGym train/test split scorer.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "========================================"
echo "WhatCounts Job Starting"
echo "Date: $(date)"
echo "Mode: ${RUN_MODE:-benchmark}"
echo "========================================"
echo ""

echo "Python: $(python3 --version)"
export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_HOME="${HF_HOME:-$PWD/data/downloads/hf_cache}"

if [ "${RUN_MODE:-benchmark}" = "split_eval" ]; then
    echo "Running train/test split scoring over saved responses."
    echo "Responses:"
    find method/responses -maxdepth 1 -type f -name 'responses_*.json' -printf '  %f\n' | sort
    echo ""
    bash scripts/evaluate_train.sh method/responses
    bash scripts/evaluate_test.sh method/responses
    echo ""
    echo "Generated split score files:"
    ls -l scoring/scores_train.json scoring/scores_test.json
    echo "Job complete. Date: $(date)"
    exit 0
fi

MODEL_NAME="${MODEL_NAME:-qwen2.5-14b}"
MODEL_TYPE="${MODEL_TYPE:-local}"
EXPERIMENTS="${EXPERIMENTS:-original explicit_separator xml_wrapped}"
QUESTIONS_PER_RANGE="${QUESTIONS_PER_RANGE:-20}"

echo "Model: $MODEL_TYPE / $MODEL_NAME"
echo "Experiments: $EXPERIMENTS"
echo "Questions per range: $QUESTIONS_PER_RANGE"
echo "Max input tokens: ${MAX_INPUT_TOKENS:-131072}"
echo ""

if [ "$MODEL_TYPE" = "local" ]; then
    MODEL_DIR_NAME="$MODEL_NAME"
    case "$(printf '%s' "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')" in
        qwen2.5-1.5b) MODEL_DIR_NAME="Qwen2.5-1.5B-Instruct" ;;
        qwen2.5-7b|qwen2.5-7b-instruct) MODEL_DIR_NAME="Qwen2.5-7B-Instruct" ;;
        qwen2.5-14b|qwen2.5-14b-instruct) MODEL_DIR_NAME="Qwen2.5-14B-Instruct" ;;
        qwen3-1.7b|qwen3-1.7b-instruct) MODEL_DIR_NAME="Qwen3-1.7B" ;;
    esac
    test -e "data/downloads/$MODEL_DIR_NAME/config.json"
fi

mkdir -p method/responses scoring

for EXPERIMENT_NAME in $EXPERIMENTS; do
    echo ""
    echo "---- Experiment: $EXPERIMENT_NAME ----"
    python3 -m method.benchmark \
        --model-type "$MODEL_TYPE" \
        --model-name "$MODEL_NAME" \
        --questions-per-range "$QUESTIONS_PER_RANGE" \
        --seed 42 \
        --experiment "$EXPERIMENT_NAME" \
        --output-dir method
done

echo ""
echo "Evaluating full-score results..."
bash scripts/evaluate.sh method/responses

echo ""
echo "Evaluating train/test split results..."
bash scripts/evaluate_train.sh method/responses
bash scripts/evaluate_test.sh method/responses

echo ""
echo "Job complete. Date: $(date)"
echo "========================================"
