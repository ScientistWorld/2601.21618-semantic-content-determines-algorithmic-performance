#!/bin/bash
# Run the WhatCounts benchmark using available models.
#
# Usage:
#   MODEL_NAME=MiniMax-M2.7 MODEL_TYPE=api bash scripts/method.sh
#   MODEL_NAME=qwen2.5-1.5b MODEL_TYPE=local bash scripts/method.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

MODEL_NAME="${MODEL_NAME:-qwen2.5-1.5b}"
MODEL_TYPE="${MODEL_TYPE:-local}"
QUESTIONS_PER_RANGE="${QUESTIONS_PER_RANGE:-20}"
EXPERIMENT="${EXPERIMENT:-original}"

echo "WhatCounts benchmark runner"
echo "Model: $MODEL_NAME (type: $MODEL_TYPE)"
echo "Experiment: $EXPERIMENT"
echo "Questions per range: $QUESTIONS_PER_RANGE"
echo ""

# Check dependencies
python3 -c "import torch; print('torch:', torch.__version__)" 2>/dev/null && echo "  local GPU available" || echo "  (no local GPU)"
python3 -c "import requests; print('requests: OK')" 2>/dev/null || echo "  requests: missing"

# Run benchmark
python3 -m method.benchmark \
    --model-type "$MODEL_TYPE" \
    --model-name "$MODEL_NAME" \
    --questions-per-range "$QUESTIONS_PER_RANGE" \
    --seed 42 \
    --experiment "$EXPERIMENT" \
    --output-dir method

echo ""
echo "Benchmark complete. Responses in method/responses/"
echo "Run 'bash scripts/evaluate.sh' to score."
