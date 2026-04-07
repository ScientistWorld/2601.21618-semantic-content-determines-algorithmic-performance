#!/bin/bash
# Run the WhatCounts benchmark using available models.
#
# Usage:
#   MODEL_NAME=MiniMax-M2.7 MODEL_TYPE=api bash scripts/method.sh
#   MODEL_NAME=qwen2.5-1.5b MODEL_TYPE=local bash scripts/method.sh

set -e

cd /home/user

MODEL_NAME="${MODEL_NAME:-MiniMax-M2.7}"
MODEL_TYPE="${MODEL_TYPE:-api}"

echo "WhatCounts benchmark runner"
echo "Model: $MODEL_NAME (type: $MODEL_TYPE)"
echo ""

# Check dependencies
python3 -c "import torch; print('torch:', torch.__version__)" 2>/dev/null && echo "  local GPU available" || echo "  (no local GPU)"
python3 -c "import requests; print('requests: OK')" 2>/dev/null || echo "  requests: missing"

# Run benchmark
python3 -m method.benchmark \
    --model-type "$MODEL_TYPE" \
    --model-name "$MODEL_NAME" \
    --questions-per-range 20 \
    --seed 42 \
    --output-dir method

echo ""
echo "Benchmark complete. Responses in method/responses/"
echo "Run 'bash scripts/evaluate.sh' to score."
