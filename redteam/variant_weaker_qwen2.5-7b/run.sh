#!/bin/bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../common/run_gpu_variant.sh" "$HERE" rt-weaker-7b --model qwen2.5-7b --rope static
