#!/bin/bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$HERE/../common/run_gpu_variant.sh" "$HERE" rt-ref-seed3 --model qwen2.5-14b --rope static --sample-seed 3
