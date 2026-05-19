#!/bin/bash
# Download resources for the WhatCounts reproduction.
#
# Estimated total download size: ~5.5 GB
# Disk usage after download: ~5.5 GB
#
# Verified model metadata URLs:
#   https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/config.json
#   https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/config.json

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

echo "WhatCounts resource download"
echo "============================"

if ! command -v huggingface-cli >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --system huggingface_hub
    else
        python3 -m pip install huggingface_hub
    fi
fi

for MODEL_ID in "Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen3-1.7B"; do
    MODEL_NAME=$(basename "$MODEL_ID")
    MODEL_DIR="data/downloads/$MODEL_NAME"
    if [ -e "$MODEL_DIR/config.json" ]; then
        echo "$MODEL_NAME already present at $MODEL_DIR"
    else
        echo "Downloading $MODEL_ID to $MODEL_DIR"
        huggingface-cli download "$MODEL_ID" --local-dir "$MODEL_DIR" --local-dir-use-symlinks False
    fi
done

echo "Download complete."
