#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: ~0 MB
# All resources are already pre-cached:
#   - Qwen2.5-1.5B-Instruct: /home/user/shared/models/Qwen2.5-1.5B-Instruct/ (2.9GB)
#   - Qwen3-1.7B: /home/user/shared/models/Qwen3-1.7B/ (3.8GB)
#   - MiniMax API (Anthropic-compatible): no download needed
#
# Packages installed via setup.sh (pip install):
#   torch, transformers, accelerate, faker, openpyxl, tqdm, requests

set -e

cd "$(dirname "$0")/.."

echo "WhatCounts — Resource Check"
echo "=========================="

echo "Checking local models..."
if [ -d "/home/user/shared/models/Qwen2.5-1.5B-Instruct" ]; then
    echo "  Qwen2.5-1.5B-Instruct: OK"
else
    echo "  Qwen2.5-1.5B-Instruct: NOT FOUND"
fi

if [ -d "/home/user/shared/models/Qwen3-1.7B" ]; then
    echo "  Qwen3-1.7B: OK"
else
    echo "  Qwen3-1.7B: NOT FOUND"
fi

echo ""
echo "All required resources are pre-cached."
echo "Python packages will be installed by setup.sh."
echo "Download complete."
