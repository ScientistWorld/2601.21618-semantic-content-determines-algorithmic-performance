#!/bin/bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../common/run_gpu_variant.sh" "$HERE" rt-dynamic-yarn --model qwen2.5-14b --rope dynamic
