#!/bin/bash
# Compute-job entrypoint: reproduce the reference end to end.
#
# Validates the submissions in method/submissions/ (the reference
# qwen2.5-14b.json), runs them through the gym harness on the train split and
# the hidden test, refreshes scoring/scores{,_train,_test}.json, scores the
# simple baseline (baseline/submissions/) and runs validate.py.
# Needs one CUDA GPU and the models fetched by scripts/download.sh.
#
# The hardening evidence (weaker/better variants, fine-tuned counter, paired
# bootstrap) is produced by redteam/hardening/run_hardening.sh instead.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$PWD/data/downloads/hf_cache"

echo "WhatCounts reference reproduction start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

status=0
bash scripts/method.sh || status=1
bash scripts/evaluate_train.sh || status=1
bash scripts/evaluate_test.sh || status=1
bash scripts/evaluate.sh || status=1
bash scripts/baseline.sh || status=1
python3 validate.py || status=1

echo "WhatCounts reference reproduction end $(date) (status $status)"
exit $status
