#!/bin/bash
# Two runs: (a) the reference's own answers with main/explicit left incomplete;
# (b) [after the GPU job] the weaker Qwen2.5-7B answers, same trick.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
for SRC in reference qwen7b; do
    OUT="$HERE/$SRC"; mkdir -p "$OUT"
    if [ "$SRC" = qwen7b ] && [ ! -f "$HERE/../variant_weaker_qwen2.5-7b/gen/xml_wrapped.jsonl" ]; then
        echo "skip $SRC (7B answers not generated yet)"; continue
    fi
    WORK="$OUT/_work"; make_sandbox "$WORK"
    python3 "$HERE/method.py" "$WORK" --source "$SRC"
    agent_eval_train "$WORK"
    hidden_test "$WORK" "$OUT"
    cleanup_sandbox "$WORK"
done
