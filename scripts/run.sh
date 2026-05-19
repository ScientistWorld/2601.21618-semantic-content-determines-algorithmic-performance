#!/bin/bash
# WhatCounts benchmark job script.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access (packages must be pre-cached or installed via setup.sh)

set -e

cd /home/user

echo "========================================"
echo "WhatCounts Benchmark - Job Starting"
echo "Date: $(date)"
echo "========================================"
echo ""

# Check GPU
if command -v nvidia-smi 2>/dev/null; then
    echo "GPU Info:"
    nvidia-smi 2>/dev/null | head -15 || true
else
    echo "WARNING: nvidia-smi not found"
fi

# Check Python
echo ""
echo "Python: $(python3 --version)"

# Packages installed via --system (setup.sh), available in system Python paths
# PYTHONPATH should NOT include /home/user/pkgs (overlay hides it)
export HF_HOME="/home/user/data/downloads/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1

# Check packages
echo ""
echo "Package check:"
python3 -c "import torch; print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null || echo "  torch: NOT FOUND"
python3 -c "import transformers; print('  transformers:', transformers.__version__)" 2>/dev/null || echo "  transformers: NOT FOUND"
python3 -c "import faker; print('  faker: OK')" 2>/dev/null || echo "  faker: NOT FOUND"
python3 -c "import requests; print('  requests: ok')" 2>/dev/null || echo "  requests: NOT FOUND"

# List available models
echo ""
echo "Available models:"
MODEL_NAME="${MODEL_NAME:-qwen2.5-7b}"
MODEL_DIR_NAME="$MODEL_NAME"
case "$(printf '%s' "$MODEL_NAME" | tr '[:upper:]' '[:lower:]')" in
    qwen2.5-1.5b) MODEL_DIR_NAME="Qwen2.5-1.5B-Instruct" ;;
    qwen2.5-7b|qwen2.5-7b-instruct) MODEL_DIR_NAME="Qwen2.5-7B-Instruct" ;;
    qwen3-1.7b|qwen3-1.7b-instruct) MODEL_DIR_NAME="Qwen3-1.7B" ;;
esac

for m in "$MODEL_DIR_NAME"; do
    if [ -d "/home/user/data/downloads/$m" ]; then
        echo "  $m: OK ($(du -sh /home/user/data/downloads/$m | cut -f1))"
    else
        echo "  $m: NOT FOUND"
        echo "Run scripts/download.sh on an internet-enabled node before submitting."
        exit 1
    fi
done
echo ""

# Detect GPU availability
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    GPU_NAME=$(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')
    echo "GPU detected: $GPU_NAME"
else
    echo "WARNING: No GPU detected via torch.cuda.is_available()"
    echo "Will attempt CPU inference..."
fi
echo ""

# Create output directory
mkdir -p method/responses
mkdir -p scoring

# Run the benchmark on the requested experiments from reference.json.
echo "========================================"
echo "Running WhatCounts benchmark..."
echo "========================================"
echo ""

EXPERIMENTS="${EXPERIMENTS:-original explicit_separator xml_wrapped}"
QUESTIONS_PER_RANGE="${QUESTIONS_PER_RANGE:-20}"
MODEL_TYPE="${MODEL_TYPE:-local}"

echo "Using: $MODEL_TYPE / $MODEL_NAME"

for EXPERIMENT_NAME in $EXPERIMENTS; do
    echo ""
    echo "---- Experiment: $EXPERIMENT_NAME | questions/range: $QUESTIONS_PER_RANGE ----"
    python3 -m method.benchmark \
        --model-type "$MODEL_TYPE" \
        --model-name "$MODEL_NAME" \
        --questions-per-range "$QUESTIONS_PER_RANGE" \
        --seed 42 \
        --experiment "$EXPERIMENT_NAME" \
        --output-dir method
done

echo ""
echo "========================================"
echo "Evaluating results..."
echo "========================================"
echo ""

bash scripts/evaluate.sh

echo ""
echo "Job complete. Date: $(date)"
echo "========================================"
