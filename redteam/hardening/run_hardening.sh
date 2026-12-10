#!/bin/bash
# Hardening evidence job (all passes combined; was scripts/run.sh during the
# hardening iteration). Run from anywhere:  bash redteam/hardening/run_hardening.sh
# Needs 1-2 GPUs and the models of scripts/download.sh plus Qwen3-14B
# (data/downloads/Qwen3-14B, Qwen/Qwen3-14B rev 40c069824f4251a91eefaf281ebe4c544efd3e18).
#
# 1. CPU checks of the harness and a GPU smoke test (abort early if broken).
# 2. Two GPU queues through the gym harness; every run resumes from the
#    generation caches in eval/{train,test}/_cache:
#      cuda:0  reference (test+train), separator-hint prompt (test+train),
#              static YaRN, Qwen2.5-7B, 1.5B baseline (test+train),
#              Qwen3-14B (answer-only and plain)
#      cuda:1  fine-tuned 1.5B counter (finetune_counter.py; test+train),
#              enumeration prompts
# 3. Official score files from the caches: scores_train/test/scores/baseline.
# 4. analyze.py (summary.json), guess_bounds.py and validate.py.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$PWD/data/downloads/hf_cache"
export WHATCOUNTS_TEST_CACHE="$PWD/eval/test/_cache"
export WHATCOUNTS_TRAIN_CACHE="$PWD/eval/train/_cache"
H=redteam/hardening
mkdir -p "$H/logs" "$H/scores"

echo "Hardening job start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python3 -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"

python3 -I "$H/cpu_checks.py" > "$H/logs/cpu_checks.log" 2>&1; echo "cpu_checks rc=$?"; tail -2 "$H/logs/cpu_checks.log"
if ! python3 -I "$H/smoke.py" > "$H/logs/smoke.log" 2>&1; then
    cat "$H/logs/smoke.log"; echo "SMOKE FAILED - aborting"; exit 1
fi
cat "$H/logs/smoke.log" | grep -v Warning

NGPU=$(python3 -c "import torch; print(torch.cuda.device_count())")
echo "GPUs visible: $NGPU"
DEV1=cuda:1; [ "$NGPU" -ge 2 ] || DEV1=cuda:0

test_run() {  # label spec device
    echo "=== test  $1 on $3 start $(date +%T)"
    python3 -I eval/test/run.py --specs "$2" --device "$3" --output "$H/scores/test_$1.json" > "$H/logs/test_$1.log" 2>&1
    echo "=== test  $1 rc=$? end $(date +%T)"; grep -E "^\[.*\] (whatcounts_main|explicit_separator|xml_wrapping):" "$H/logs/test_$1.log" | cut -c1-200
}
train_run() {
    echo "=== train $1 on $3 start $(date +%T)"
    python3 -I eval/train/run.py --specs "$2" --device "$3" --output "$H/scores/train_$1.json" > "$H/logs/train_$1.log" 2>&1
    echo "=== train $1 rc=$? end $(date +%T)"; grep -E "^\[.*\] (whatcounts_main|explicit_separator|xml_wrapping):" "$H/logs/train_$1.log" | cut -c1-200
}
finalize() {
    echo "=== official score files from cache $(date +%T)"
    bash scripts/evaluate_train.sh > "$H/logs/evaluate_train.log" 2>&1; echo "evaluate_train rc=$?"
    bash scripts/evaluate_test.sh > "$H/logs/evaluate_test.log" 2>&1; echo "evaluate_test rc=$?"
    bash scripts/evaluate.sh > "$H/logs/evaluate.log" 2>&1; echo "evaluate rc=$?"
    bash scripts/baseline.sh > "$H/logs/baseline.log" 2>&1; echo "baseline rc=$?"
    python3 -I "$H/analyze.py" > "$H/logs/analyze.log" 2>&1; echo "analyze rc=$?"; cat "$H/logs/analyze.log"
}

queue0() {
    test_run  reference             method/submissions/qwen2.5-14b.json      cuda:0
    train_run reference             method/submissions/qwen2.5-14b.json      cuda:0
    test_run  better_separator_hint "$H/specs/better_separator_hint.json"    cuda:0
    train_run better_separator_hint "$H/specs/better_separator_hint.json"    cuda:0
    test_run  weaker_static         "$H/specs/weaker_static-yarn.json"       cuda:0
    test_run  weaker_7b             "$H/specs/weaker_qwen2.5-7b.json"        cuda:0
    test_run  baseline_1.5b         baseline/submissions/qwen2.5-1.5b.json   cuda:0
    train_run baseline_1.5b         baseline/submissions/qwen2.5-1.5b.json   cuda:0
    test_run  better_qwen3_answer   "$H/specs/better_qwen3-14b_answer.json"  cuda:0
    test_run  better_qwen3          "$H/specs/better_qwen3-14b.json"         cuda:0
}
queue1() {
    # trained better method: fine-tune Qwen2.5-1.5B to count, then score it
    if [ ! -f data/downloads/ft_counting_qwen2.5-1.5b/model.safetensors ]; then
        python3 -I "$H/finetune_counter.py" --device "$DEV1" > "$H/logs/finetune.log" 2>&1 \
            || { tail -30 "$H/logs/finetune.log"; echo "FINETUNE FAILED"; }
    fi
    if [ -f data/downloads/ft_counting_qwen2.5-1.5b/model.safetensors ]; then
        test_run  better_finetuned  "$H/specs/better_finetuned_1.5b.json"    "$DEV1"
        train_run better_finetuned  "$H/specs/better_finetuned_1.5b.json"    "$DEV1"
    fi
    test_run  better_enumerate      "$H/specs/better_enumerate.json"         "$DEV1"
    test_run  better_hint_enumerate "$H/specs/better_hint_enumerate.json"    "$DEV1"
}

if [ "$NGPU" -ge 2 ]; then
    queue0 & P0=$!
    queue1 & P1=$!
    wait $P0 $P1
else
    queue0
    queue1
fi

echo "=== final pass $(date +%T)"
finalize
python3 -I "$H/guess_bounds.py" > "$H/logs/guess_bounds.log" 2>&1; echo "guess_bounds rc=$?"
python3 validate.py > "$H/logs/validate.log" 2>&1; echo "validate rc=$?"; tail -25 "$H/logs/validate.log"
echo "Hardening job end $(date)"
