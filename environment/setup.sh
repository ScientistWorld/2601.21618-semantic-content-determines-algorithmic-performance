#!/bin/bash
# Verify/setup Python packages in the container.
# The overlay mounts over /home/user, so packages in /home/user/pkgs aren't visible.
# Solution: install into system Python with --system (overlay persists within a job run).

set -e

echo "Python: $(python3 --version)"

# Check if packages are directly importable
echo "Checking packages..."
python3 -c "import torch" 2>/dev/null && echo "  torch: OK" || echo "  torch: MISSING"
python3 -c "import transformers" 2>/dev/null && echo "  transformers: OK" || echo "  transformers: MISSING"
python3 -c "import faker" 2>/dev/null && echo "  faker: OK" || echo "  faker: MISSING"

# Install if needed
if python3 -c "import torch, transformers, faker, requests, huggingface_hub" 2>/dev/null; then
    echo "All packages available."
    python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
else
    echo "Installing packages into system Python (may take several minutes)..."
    if command -v uv 2>/dev/null; then
        echo "Using uv..."
        uv pip install --system torch transformers accelerate faker requests tqdm huggingface_hub 2>&1 | tail -10
    else
        echo "Using pip..."
        python3 -m pip install torch transformers accelerate faker requests tqdm huggingface_hub 2>&1 | tail -10
    fi
    echo "Installation complete."
    python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
fi

echo "Setup complete."
