#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should:
#   1. Generate the WhatCounts benchmark questions
#   2. Run the benchmark on available models
#   3. Evaluate and save scores
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "WhatCounts Reproduction"
echo "======================"

# Step 1: Verify downloaded resources
echo ""
echo "[1/3] Checking resources..."
MODEL_NAME="${MODEL_NAME:-qwen2.5-14b}"
MODEL_TYPE="${MODEL_TYPE:-local}"
EXPERIMENTS="${EXPERIMENTS:-original explicit_separator xml_wrapped}"
QUESTIONS_PER_RANGE="${QUESTIONS_PER_RANGE:-20}"

MODEL_DIR_NAME="$MODEL_NAME"
case "$(printf '%s' "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')" in
    qwen2.5-1.5b) MODEL_DIR_NAME="Qwen2.5-1.5B-Instruct" ;;
    qwen2.5-7b|qwen2.5-7b-instruct) MODEL_DIR_NAME="Qwen2.5-7B-Instruct" ;;
    qwen2.5-14b|qwen2.5-14b-instruct) MODEL_DIR_NAME="Qwen2.5-14B-Instruct" ;;
    qwen3-1.7b|qwen3-1.7b-instruct) MODEL_DIR_NAME="Qwen3-1.7B" ;;
esac

test -e "data/downloads/$MODEL_DIR_NAME/config.json"
export MODEL_NAME MODEL_TYPE EXPERIMENTS QUESTIONS_PER_RANGE

# Step 2: Run the benchmark and full-score evaluator
echo ""
echo "[2/3] Running WhatCounts benchmark and evaluator..."
echo "Model: $MODEL_TYPE / $MODEL_NAME"
echo "Experiments: $EXPERIMENTS"
echo "Questions per range: $QUESTIONS_PER_RANGE"
bash scripts/run.sh

# Step 3: Verify score artifact
echo ""
echo "[3/3] Verifying results..."
test -s scoring/scores.json

echo ""
echo "======================"
echo "Reproduction complete."
echo "Results: scoring/scores.json"
