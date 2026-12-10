# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-19 00:00] - method_runs
- Implemented the WhatCounts benchmark with the paper's official question manifest, prompt variants, exact-count scoring, and semantic-gap metrics.
- Prior Qwen2.5 local artifacts completed, but audit found that long prompts could be silently truncated at the default 32k context.
- Patched local inference to enable Qwen2.5 long-context YaRN scaling and fail loudly on any remaining over-context prompt.
- Submitting an untruncated Qwen2.5-14B rerun before reclaiming `core_claim` or `core_claim_plus`.

### [2026-05-19 23:56] - method_runs
- Job `5634c46d-12c` failed before model loading because an inner `import os` in `LocalRunner.__init__` shadowed the module-level import.
- Removed the inner import and resubmitting the same no-truncation Qwen2.5-14B rerun.

### [2026-05-20 00:42] - core_claim_plus
- Job `7b9cbfd4-377` completed the no-truncation Qwen2.5-14B rerun across the main, explicit-separator, and XML-wrapped WhatCounts experiments.
- Active scores now come only from verified full-context artifacts with `runner_config.max_input_tokens=131072`; older local response artifacts produced before the long-context fix were removed from scoring.
- The main benchmark shows a semantic gap of 0.1000, and the XML-wrapped representation-control variant shows avg_accuracy=0.0958 with semantic_gap=0.1750.

### [2026-05-20 01:05] - core_claim_plus
- Re-ran the full, visible-train, and held-out-test evaluators on the saved method outputs.
- `python3 validate.py --compare`, shell syntax checks, and Python compile checks pass.
- Confirmed `eval/` scores saved artifacts against fixed labels from `data/official_questions.json` and does not import or execute `method/`.

### [2026-05-20 01:12] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Removed tracked generated job logs, scaffold examples, and trajectory records from the gym repository.
- Re-ran full, train, and held-out test evaluators from saved responses; `python3 validate.py --compare`, shell syntax checks, and Python compile checks pass.

### [2026-12-09] - core_claim_plus (hardening)
- Replaced response-file scoring with a gym-owned inference harness (`eval/{train,test}/engine.py`): a submission is a JSON spec (local model + rendering/decoding fields); the evaluator renders the paper's prompts, runs greedy generation, parses and scores. The hidden test builds fresh duplicate-free lists from a sealed item pool.
- Restored the paper-faithful long-context setting for the reference (native RoPE within the native window, YaRN only beyond it) and rebalanced metrics (avg accuracy, worst-half class accuracy, semantic gap with an accuracy floor).
- Submitted one GPU job that runs the reference, weaker variants and better variants through the hidden test; results go to HARDENING.md.

### [2026-12-10] - core_claim_plus (hardening complete)
- **Reference on the hidden test:** main / explicit / xml accuracy 0.158 / 0.161 / 0.244, with a significant main semantic gap of 0.175 (permutation p = 0.0005). Train gives 0.146 / 0.160 / 0.235.
- **Variants:** weaker variants rank 6–14 sd below the reference. A fine-tuned 1.5B counter ranks 13 sd above it. Prompt-only variants are within about 1 sd.
- **Shortcuts:** the red team's shortcuts are not expressible, or score the worst values.
- `HARDENING.md` has the details. `scripts/run.sh` reproduces the reference end to end again.

## Stop Justification
- Completed at milestone `core_claim_plus`.
