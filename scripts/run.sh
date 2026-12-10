#!/bin/bash
# Compute-job entrypoint (hardening iteration).
#
# 1. CPU checks of the harness and a GPU smoke test (abort early if broken).
# 2. Two GPU queues through the gym harness (each run is resumable from the
#    generation caches in eval/{train,test}/_cache):
#      first job: reference (test+train), static-YaRN, 7B, 1.5B baseline
#      (test+train), enumeration prompt, Qwen3-14B -- all cached now
#      follow-up: separator-hint prompt (test+train), hint+enumeration,
#      Qwen3-14B answer-only -- cached
#      third pass: everything again on the enlarged short/medium ranges -- cached
#      fourth pass: fine-tuned 1.5B counter (finetune_counter.py), test+train
# 3. Official score files from the caches: scores_train/test/scores/baseline.
# 4. redteam/hardening/analyze.py and validate.py.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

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

# Fourth pass: every earlier run is cached. Train a counting model (hardening
# evidence for "a genuinely better method scores higher"), then score it on the
# hidden test and on train through the unchanged harness.
echo "=== finetune start $(date +%T)"
if [ -f data/downloads/ft_counting_qwen2.5-1.5b/model.safetensors ] && [ -f "$H/finetune_log.json" ]; then
    echo "fine-tuned checkpoint already present (job restart); not retraining"
elif ! python3 -I "$H/finetune_counter.py" --device cuda:0 > "$H/logs/finetune.log" 2>&1; then
    tail -30 "$H/logs/finetune.log"; echo "FINETUNE FAILED"
fi
if [ -f data/downloads/ft_counting_qwen2.5-1.5b/model.safetensors ]; then
    grep -E "^step .*(00|50)/|synthetic|saved" "$H/logs/finetune.log" | tail -12
    python3 -I eval/train/run.py --check-only --specs "$H/specs/better_finetuned_1.5b.json"
    test_run  better_finetuned "$H/specs/better_finetuned_1.5b.json" cuda:0 &
    PA=$!
    train_run better_finetuned "$H/specs/better_finetuned_1.5b.json" "$DEV1" &
    PB=$!
    wait $PA $PB
fi

echo "=== final pass $(date +%T)"
finalize
python3 validate.py > "$H/logs/validate.log" 2>&1; echo "validate rc=$?"; tail -25 "$H/logs/validate.log"
echo "Hardening job end $(date)"
