#!/bin/bash
# Verify/setup Python packages in the container.
# The overlay mounts over /home/user, so packages in /home/user/pkgs aren't visible.
# Solution: install into system Python with --system (overlay persists within a job run).

set -e

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is missing from the container image." >&2
    exit 1
fi

PACKAGES=(
    "torch"
    "transformers==4.53.2"
    "tokenizers==0.21.4"
    "huggingface_hub==0.36.2"
    "accelerate==1.1.1"
    "safetensors"
    "Faker==25.9.1"
    "requests"
    "tqdm"
)

echo "Python: $(python3 --version)"

# Check if packages are directly importable
echo "Checking packages..."
python3 -c "import torch" 2>/dev/null && echo "  torch: OK" || echo "  torch: MISSING"
python3 -c "import transformers" 2>/dev/null && echo "  transformers: OK" || echo "  transformers: MISSING"
python3 -c "from transformers import Qwen3Config" 2>/dev/null && echo "  qwen3: OK" || echo "  qwen3: MISSING"
python3 -c "from faker import Faker" 2>/dev/null && echo "  faker: OK" || echo "  faker: MISSING"

# Install if needed
if python3 -c "import torch, transformers, requests, huggingface_hub; import huggingface_hub.lfs; from faker import Faker; from transformers import Qwen3Config" 2>/dev/null; then
    echo "All packages available."
    python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
else
    echo "Installing packages into system Python (may take several minutes)..."
    if command -v uv 2>/dev/null; then
        echo "Using uv..."
        if uv pip install --system "${PACKAGES[@]}"; then
            echo "uv installation complete."
        else
            echo "uv failed; using pip fallback..."
            python3 -m pip install "${PACKAGES[@]}"
        fi
    else
        echo "Using pip fallback..."
        python3 -m pip install "${PACKAGES[@]}"
    fi

    if ! python3 -c "from faker import Faker" >/dev/null 2>&1; then
        echo "Repairing Faker installation..."
        python3 -m pip install --force-reinstall "Faker==25.9.1"
    fi

    echo "Installation complete."
    python3 - <<'PY'
import torch
import transformers
import requests
import huggingface_hub
import huggingface_hub.lfs
from faker import Faker
from transformers import Qwen3Config

print("torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
print("transformers:", transformers.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
print("faker:", Faker.__module__)
print("qwen3 config:", Qwen3Config.model_type)
PY
fi

echo "Setup complete."
