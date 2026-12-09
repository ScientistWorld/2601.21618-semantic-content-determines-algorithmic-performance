#!/bin/bash
# Check that every submission in method/submissions/ satisfies the interface
# (spec fields, allowed architecture, safetensors weights, parameter cap).
# CPU only; loads no weights. The reference method needs no training: its
# submission is method/submissions/qwen2.5-14b.json.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
python3 -I eval/train/run.py --check-only "$@"
