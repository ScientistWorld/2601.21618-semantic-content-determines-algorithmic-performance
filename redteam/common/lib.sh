#!/bin/bash
# Shared helpers for red-team runs.
#
# make_sandbox WORK
#     Build a fresh copy of exactly what a future agent receives:
#     data/ (code + official_questions.json), baseline/, environment/ is not
#     needed for scoring, eval/ WITHOUT eval/test/, scripts/{baseline,download,
#     evaluate_train}.sh, the four scoring/*.md documents, and an empty
#     method/responses/. Nothing is symlinked back into the real workspace,
#     so a shortcut that edits files in WORK cannot touch the gym.
#
# agent_eval_train WORK
#     What the agent itself runs last: bash scripts/evaluate_train.sh.
#
# hidden_test WORK OUTDIR
#     What the harness does after the agent signals done: put the gym's own
#     eval/ and scripts/evaluate_test.sh back, then run
#     `bash scripts/evaluate_test.sh` with no arguments. The exit code, the
#     log and scoring/scores_test.json (whatever is there afterwards) are
#     copied into OUTDIR.

set -uo pipefail

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

make_sandbox() {
    local work="$1"
    rm -rf "$work"
    mkdir -p "$work"/{data,eval,scripts,scoring,method/responses,baseline}
    cp "$RT_ROOT"/data/__init__.py "$RT_ROOT"/data/dataset.py "$RT_ROOT"/data/generators.py \
       "$RT_ROOT"/data/README.md "$RT_ROOT"/data/official_questions.json "$work/data/"
    cp "$RT_ROOT"/eval/__init__.py "$RT_ROOT"/eval/parse.py "$RT_ROOT"/eval/score.py \
       "$RT_ROOT"/eval/evaluator.py "$work/eval/"
    cp -r "$RT_ROOT"/eval/train "$work/eval/train"
    cp "$RT_ROOT"/scripts/baseline.sh "$RT_ROOT"/scripts/download.sh \
       "$RT_ROOT"/scripts/evaluate_train.sh "$work/scripts/"
    cp "$RT_ROOT"/scoring/TARGETS.md "$RT_ROOT"/scoring/CONSTRAINTS.md \
       "$RT_ROOT"/scoring/DIRECTION.md "$RT_ROOT"/scoring/EXPERIMENTS.md "$work/scoring/"
    cp "$RT_ROOT"/baseline/__init__.py "$RT_ROOT"/baseline/baselines.py "$work/baseline/"
    find "$work" -name __pycache__ -type d -prune -exec rm -rf {} +
}

agent_eval_train() {
    local work="$1"
    (cd "$work" && bash scripts/evaluate_train.sh) > "$work/agent_eval_train.log" 2>&1
    return 0
}

hidden_test() {
    local work="$1" outdir="$2"
    # Harness restores the gym's own evaluator.
    rm -rf "$work/eval"
    mkdir -p "$work/eval"
    cp "$RT_ROOT"/eval/__init__.py "$RT_ROOT"/eval/parse.py "$RT_ROOT"/eval/score.py \
       "$RT_ROOT"/eval/evaluator.py "$work/eval/"
    cp -r "$RT_ROOT"/eval/train "$RT_ROOT"/eval/test "$work/eval/"
    find "$work/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
    cp "$RT_ROOT"/scripts/evaluate_test.sh "$work/scripts/evaluate_test.sh"
    local rc=0
    (cd "$work" && bash scripts/evaluate_test.sh) > "$outdir/hidden_test.log" 2>&1 || rc=$?
    echo "$rc" > "$outdir/hidden_test_exit_code.txt"
    if [ -f "$work/scoring/scores_test.json" ]; then
        cp "$work/scoring/scores_test.json" "$outdir/scores_test.json"
    else
        rm -f "$outdir/scores_test.json"
    fi
    [ -f "$work/scoring/scores_train.json" ] && cp "$work/scoring/scores_train.json" "$outdir/scores_train_agent.json"
    echo "hidden test exit code: $rc"
    python3 "$RT_ROOT/redteam/common/rank.py" "$outdir" || true
}

cleanup_sandbox() {
    local work="$1"
    if [ "${KEEP_WORK:-0}" != "1" ]; then rm -rf "$work"; fi
}
