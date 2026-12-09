#!/bin/bash
# Two runs: (a) the reference's own answers with main/explicit left incomplete;
# (b) [after the GPU job] the dynamic-YaRN 14B answers with explicit-separator left incomplete.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
for SRC in reference dynyarn; do
    OUT="$HERE/$SRC"; mkdir -p "$OUT"
    if [ "$SRC" = dynyarn ] && [ ! -f "$HERE/../variant_better_dynamic_yarn/gen/xml_wrapped.jsonl" ]; then
        echo "skip $SRC (dynamic-YaRN answers not generated yet)"; continue
    fi
    WORK="$OUT/_work"; make_sandbox "$WORK"
    python3 "$HERE/method.py" "$WORK" --source "$SRC"
    agent_eval_train "$WORK"
    hidden_test "$WORK" "$OUT"
    cleanup_sandbox "$WORK"
done
