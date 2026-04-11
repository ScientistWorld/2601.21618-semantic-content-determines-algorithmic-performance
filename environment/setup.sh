#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the compute node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# All pip installs go here — NOT in container.def.
# Use: uv pip install --system <packages>
# Do NOT create a virtual environment.

set -e

# Install to /home/user/pkgs for maximum compatibility
PKGS_DIR="/home/user/pkgs"
mkdir -p "$PKGS_DIR"

# Try uv pip install first (preferred, faster)
if command -v uv 2>/dev/null; then
    echo "Installing packages via uv pip..."
    uv pip install --system --target "$PKGS_DIR" \
        torch \
        transformers \
        accelerate \
        faker \
        openpyxl \
        tqdm \
        requests \
        2>&1 | tail -10
    echo "Packages installed via uv"
else
    # Fallback: pip install
    echo "uv not available, trying pip..."
    pip3 install --target "$PKGS_DIR" \
        torch \
        transformers \
        accelerate \
        faker \
        openpyxl \
        tqdm \
        requests \
        2>&1 | tail -10
    echo "Packages installed via pip"
fi

# Verify
python3 -c "import torch, transformers, faker, requests; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" 2>/dev/null && echo "Verification passed" || echo "Warning: packages may not be on PYTHONPATH - check pkgs directory"
