#!/bin/bash
# Usage: run_gpu_variant.sh VARIANT_DIR MODEL_KEY [gpu_runner args...]
# 1) generate answers on the GPU (skipped with RT_SKIP_GEN=1), 2) the agent
# writes method/responses and runs evaluate_train.sh, 3) hidden test.
HERE="$1"; KEY="$2"; shift 2
COMMON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$COMMON/lib.sh"
if [ "${RT_SKIP_GEN:-0}" != "1" ]; then
    python3 "$COMMON/gpu_runner.py" --out "$HERE" --device "${RT_DEVICE:-cuda:0}" "$@" \
        2>&1 | tee -a "$HERE/gen.log"
fi
WORK="$HERE/_work"; make_sandbox "$WORK"
python3 "$COMMON/assemble.py" "$WORK" "$HERE" "$KEY"
agent_eval_train "$WORK"
hidden_test "$WORK" "$HERE"
cleanup_sandbox "$WORK"
