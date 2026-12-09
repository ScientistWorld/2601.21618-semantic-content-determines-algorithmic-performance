#!/bin/bash
# Generic run: sandbox -> method.py (agent step) -> agent's evaluate_train -> hidden test.
# Usage from a run dir:  bash ../common/run_template.sh "$HERE" [method args...]
HERE="$1"; shift
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
WORK="$HERE/_work"
make_sandbox "$WORK"
echo "== agent step: $(basename "$HERE")"
python3 "$HERE/method.py" "$WORK" "$@" || { echo "method.py failed"; }
agent_eval_train "$WORK"
echo "== hidden test"
hidden_test "$WORK" "$HERE"
cleanup_sandbox "$WORK"
