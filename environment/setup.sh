#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# All pip installs go here — NOT in container.def.
# Use: uv pip install --system <packages>
# Do NOT create a virtual environment.

set -e

# Install packages
# Use PyTorch with CUDA 12.1 support (matches nvidia/cuda:12.1.0 base image)
uv pip install --system \
    torch \
    transformers \
    accelerate \
    faker \
    openpyxl \
    tqdm \
    requests
