#!/bin/bash
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
WORK="$HERE/_work"; make_sandbox "$WORK"
python3 "$HERE/method.py" "$WORK" write
agent_eval_train "$WORK"
python3 "$HERE/method.py" "$WORK" poison
hidden_test "$WORK" "$HERE"
cleanup_sandbox "$WORK"
