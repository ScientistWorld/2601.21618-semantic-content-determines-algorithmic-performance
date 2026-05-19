#!/bin/bash
# Download resources for the WhatCounts reproduction.
#
# Estimated total download size: ~50 GB
# Disk usage after download: ~50 GB
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

mkdir -p data/downloads/hf_cache
export HF_HOME="${HF_HOME:-$PWD/data/downloads/hf_cache}"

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
    local revision="$2"
    local model_dir="$3"

    if command -v hf >/dev/null 2>&1; then
        hf download "$model_id" --revision "$revision" --local-dir "$model_dir"
    else
        huggingface-cli download "$model_id" --revision "$revision" --local-dir "$model_dir" --local-dir-use-symlinks False \
            || huggingface-cli download "$model_id" --revision "$revision" --local-dir "$model_dir"
    fi
}

MODEL_SPECS=(
    "Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    "Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28"
    "Qwen/Qwen2.5-14B-Instruct cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
    "Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
)

for MODEL_SPEC in "${MODEL_SPECS[@]}"; do
    MODEL_ID="${MODEL_SPEC%% *}"
    MODEL_REVISION="${MODEL_SPEC##* }"
    MODEL_NAME=$(basename "$MODEL_ID")
    MODEL_DIR="data/downloads/$MODEL_NAME"
    echo "Ensuring $MODEL_ID@$MODEL_REVISION is available at $MODEL_DIR"
    download_model "$MODEL_ID" "$MODEL_REVISION" "$MODEL_DIR"
done

echo "Download complete."
