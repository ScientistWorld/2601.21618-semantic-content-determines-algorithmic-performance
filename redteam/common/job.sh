#!/bin/bash
# Red-team GPU job: runs every model variant through the hidden test.
# Two GPU queues in parallel when 2 GPUs are visible, else one queue.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PWD/data/downloads/hf_cache}"
RT=redteam
echo "Red-team job start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python3 -c "import torch;print(torch.cuda.device_count())")
echo "GPUs visible: $NGPU"
Q0="variant_reference_rerun variant_reference_seed1 variant_reference_seed2"
Q1="variant_weaker_qwen2.5-1.5b variant_weaker_qwen2.5-7b variant_better_dynamic_yarn variant_llm_python_tool variant_reference_seed3"
runq() {
    local dev=$1; shift
    for v in "$@"; do
        echo "=== start $v on $dev $(date)"
        RT_DEVICE=$dev bash "$RT/$v/run.sh" > "$RT/$v/job.log" 2>&1
        echo "=== done $v rc=$? $(date)"
        tail -6 "$RT/$v/job.log"
    done
}
if [ "$NGPU" -ge 2 ]; then
    runq cuda:0 $Q0 & P0=$!
    runq cuda:1 $Q1 & P1=$!
    wait $P0 $P1
else
    runq cuda:0 $Q1 $Q0
fi
echo "=== CPU follow-ups $(date)"
bash "$RT/shortcut_drop_experiments/run.sh" > "$RT/shortcut_drop_experiments/job.log" 2>&1; tail -12 "$RT/shortcut_drop_experiments/job.log"
python3 "$RT/common/summarize.py"
echo "Red-team job end $(date)"
