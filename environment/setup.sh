#!/bin/bash
# Verify/setup Python packages in the container.
# The overlay mounts over /home/user, so packages in /home/user/pkgs aren't visible.
# Solution: install into system Python with --system (overlay persists within a job run).

set -e

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 is missing from the container image." >&2
    exit 1
fi

PACKAGES=(torch transformers accelerate faker requests tqdm huggingface_hub)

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
    echo "Installation complete."
    python3 -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
fi

echo "Setup complete."
