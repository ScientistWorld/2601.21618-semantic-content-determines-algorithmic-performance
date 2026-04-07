#!/bin/bash
# WhatCounts benchmark job script.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (packages must be pre-cached or installed via setup.sh)
#
# Priority: API models > local Qwen models

set -e

cd /home/user

echo "========================================"
echo "WhatCounts Benchmark - Job Starting"
echo "Date: $(date)"
echo "========================================"
echo ""

# Check GPU
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi 2>/dev/null | head -5 || true
fi

# Check Python
echo "Python: $(python3 --version 2>/dev/null || echo 'NOT FOUND')"
echo ""

# Try to install packages if not already installed
echo "Checking/installing dependencies..."
pip install torch transformers accelerate faker openpyxl tqdm requests 2>/dev/null || true
echo ""

# Check what's available
python3 -c "import torch; print('torch:', torch.__version__)" 2>/dev/null || echo "torch: NOT INSTALLED"
python3 -c "import transformers; print('transformers:', transformers.__version__)" 2>/dev/null || echo "transformers: NOT INSTALLED"
python3 -c "import faker; print('faker:', faker.__version__)" 2>/dev/null || echo "faker: NOT INSTALLED"
echo ""

# Determine which model to use
if python3 -c "import transformers, torch" 2>/dev/null; then
    echo "Local models available — will try local Qwen models"
    MODEL_TYPE="local"
    MODEL_NAME="qwen2.5-1.5b"
else
    echo "No local models — will try API"
    MODEL_TYPE="api"
    MODEL_NAME="${MODEL_NAME:-MiniMax-M2.7}"
fi

echo "Selected: $MODEL_TYPE / $MODEL_NAME"
echo ""

# Run benchmark
echo "========================================"
echo "Running WhatCounts benchmark..."
echo "========================================"

export PYTHONUNBUFFERED=1

python3 -m method.benchmark \
    --model-type "$MODEL_TYPE" \
    --model-name "$MODEL_NAME" \
    --questions-per-range 20 \
    --seed 42 \
    --output-dir method 2>&1 || {
    echo "Benchmark failed. Trying API fallback..."
    python3 -m method.benchmark \
        --model-type api \
        --model-name MiniMax-M2.7 \
        --questions-per-range 20 \
        --seed 42 \
        --output-dir method 2>&1 || {
        echo "API also failed. Running data generation only..."
        python3 -c "
import sys; sys.path.insert(0, '/home/user')
from data.dataset import generate_questions
from eval.parse import compute_accuracy
from dataclasses import dataclass
import json, os

@dataclass
class QObj:
    semantic_class: str; items: list; ground_truth: int
    items_text: str; prompt: str; count_range: str; question_index: int

questions = generate_questions(questions_per_range=20, seed=42)
q_dicts = [{k:getattr(q,k) for k in ['semantic_class','items','ground_truth','items_text','prompt','count_range','question_index']} for q in questions]

# Generate synthetic responses (random baseline for demonstration)
import random
random.seed(42)
responses = [str(random.randint(1, 20)) for _ in questions]

os.makedirs('method/responses', exist_ok=True)
with open('method/responses/responses_demo.json', 'w') as f:
    json.dump({'model': 'demo_baseline', 'questions': q_dicts, 'responses': responses}, f, indent=2)
print('Saved demo responses')
" 2>&1
    }
}

echo ""
echo "========================================"
echo "Evaluating results..."
echo "========================================"

bash scripts/evaluate.sh 2>&1 || python3 eval/score.py 2>&1

echo ""
echo "Job complete. Date: $(date)"
echo "========================================"
