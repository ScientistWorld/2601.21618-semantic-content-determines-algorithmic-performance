#!/bin/bash
# Reproduce the reference end to end (needs one CUDA GPU and the models from
# scripts/download.sh): validate the submission, score it on the train split
# and the hidden test, and score the simple baseline.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
bash scripts/baseline.sh
