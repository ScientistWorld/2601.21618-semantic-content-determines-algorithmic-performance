#!/bin/bash
# Download resources for the WhatCounts reproduction.
#
# Estimated total download size: ~20.5 GB
# Disk usage after download: ~20.5 GB
#
# Verified model metadata URLs:
#   https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/main/config.json
#   https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/config.json
#   https://huggingface.co/Qwen/Qwen3-1.7B/resolve/main/config.json

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

echo "WhatCounts resource download"
echo "============================"

if ! command -v hf >/dev/null 2>&1 && ! command -v huggingface-cli >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        uv pip install --system huggingface_hub
    else
        python3 -m pip install huggingface_hub
    fi
fi

download_model() {
    local model_id="$1"
    local model_dir="$2"

    if command -v hf >/dev/null 2>&1; then
        hf download "$model_id" --local-dir "$model_dir"
    else
        huggingface-cli download "$model_id" --local-dir "$model_dir" --local-dir-use-symlinks False \
            || huggingface-cli download "$model_id" --local-dir "$model_dir"
    fi
}

for MODEL_ID in "Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-7B-Instruct" "Qwen/Qwen3-1.7B"; do
    MODEL_NAME=$(basename "$MODEL_ID")
    MODEL_DIR="data/downloads/$MODEL_NAME"
    if [ -e "$MODEL_DIR/config.json" ]; then
        echo "$MODEL_NAME already present at $MODEL_DIR"
    else
        echo "Downloading $MODEL_ID to $MODEL_DIR"
        download_model "$MODEL_ID" "$MODEL_DIR"
    fi
done

echo "Download complete."
