#!/bin/bash
# Download resources for the WhatCounts reproduction.
#
# Estimated total download size: ~3.1 GB
# Disk usage after download: ~3.1 GB
#
# Verified model metadata URL:
#   https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/config.json

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

MODEL_DIR="data/downloads/Qwen2.5-1.5B-Instruct"
MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"

echo "WhatCounts resource download"
echo "============================"

if [ -e "$MODEL_DIR/config.json" ]; then
    echo "Qwen2.5-1.5B-Instruct already present at $MODEL_DIR"
else
    echo "Downloading $MODEL_ID to $MODEL_DIR"
    if ! command -v huggingface-cli >/dev/null 2>&1; then
        if command -v uv >/dev/null 2>&1; then
            uv pip install --system huggingface_hub
        else
            python3 -m pip install huggingface_hub
        fi
    fi
    huggingface-cli download "$MODEL_ID" --local-dir "$MODEL_DIR" --local-dir-use-symlinks False
fi

echo "Download complete."
