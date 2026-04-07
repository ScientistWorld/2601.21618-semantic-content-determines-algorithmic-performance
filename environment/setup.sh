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

# Try uv pip install first (preferred, faster)
if command -v uv 2>/dev/null; then
    uv pip install --system \
        torch \
        transformers \
        accelerate \
        faker \
        openpyxl \
        tqdm \
        requests \
        2>&1 | tail -5 && echo "Packages installed via uv" && exit 0
fi

# Fallback: pip install with target directory
echo "uv not available, trying pip..."
pip3 install --target=/home/user/pkgs \
    torch \
    transformers \
    accelerate \
    faker \
    openpyxl \
    tqdm \
    requests \
    2>&1 | tail -10 && echo "Packages installed via pip"

# Verify
python3 -c "import torch, transformers, faker, requests; print('All packages OK')" 2>/dev/null && echo "Verification passed" || echo "Verification failed - packages may not be on PYTHONPATH"
