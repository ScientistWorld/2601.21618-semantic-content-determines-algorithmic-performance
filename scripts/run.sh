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
    nvidia-smi 2>/dev/null | head -10 || true
else
    echo "WARNING: nvidia-smi not found"
fi

# Check Python
echo ""
echo "Python: $(python3 --version)"

# Ensure packages are accessible via PYTHONPATH
export PYTHONPATH="/home/user/pkgs:$PYTHONPATH"
export HF_HOME="/home/user/shared/models/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1

# Check packages
echo ""
echo "Package check:"
python3 -c "import torch; print('  torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null || echo "  torch: NOT FOUND"
python3 -c "import transformers; print('  transformers:', transformers.__version__)" 2>/dev/null || echo "  transformers: NOT FOUND"
python3 -c "import faker; print('  faker:', faker.__version__)" 2>/dev/null || echo "  faker: NOT FOUND"
python3 -c "import requests; print('  requests: ok')" 2>/dev/null || echo "  requests: NOT FOUND"
echo ""

# List available models
echo "Available models:"
for m in Qwen2.5-1.5B-Instruct Qwen3-1.7B; do
    if [ -d "/home/user/shared/models/$m" ]; then
        echo "  $m: OK"
    else
        echo "  $m: NOT FOUND"
    fi
done
echo ""

# Detect GPU availability
MODEL_TYPE="local"
MODEL_NAME="qwen2.5-1.5b"

if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "GPU detected: $(python3 -c 'import torch; print(torch.cuda.get_device_name(0))')"
    echo "Using: $MODEL_TYPE / $MODEL_NAME"
else
    echo "WARNING: No GPU detected via torch.cuda.is_available()"
    echo "Attempting local model anyway (may be slow on CPU)..."
fi
echo ""

# Create output directory
mkdir -p method/responses
mkdir -p scoring

# Run the benchmark
echo "========================================"
echo "Running WhatCounts benchmark..."
echo "========================================"
echo ""

python3 -m method.benchmark \
    --model-type "$MODEL_TYPE" \
    --model-name "$MODEL_NAME" \
    --questions-per-range 20 \
    --seed 42 \
    --output-dir method 2>&1 || {
    echo "Benchmark failed. Trying MiniMax API as fallback..."
    python3 -m method.benchmark \
        --model-type api \
        --model-name MiniMax-M2.7 \
        --questions-per-range 10 \
        --seed 42 \
        --output-dir method 2>&1
}

echo ""
echo "========================================"
echo "Evaluating results..."
echo "========================================"
echo ""

bash scripts/evaluate.sh 2>&1

echo ""
echo "Job complete. Date: $(date)"
echo "========================================"
