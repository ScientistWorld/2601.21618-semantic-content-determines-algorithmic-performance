# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-19 22:47] - method_runs
- Reopened after final verification because the minimum target remains `core_claim`.
- Prepared a GPU submission for Qwen2.5-14B-Instruct on the full fixed-manifest main WhatCounts benchmark.
- Keeping milestone at `method_runs` until that job finishes and the evaluated results show non-trivial accuracy with a meaningful semantic-class effect.

### [2026-05-19 22:44] - method_runs
- Final verification completed after evaluator hardening.
- Confirmed `python3 validate.py --compare` and `bash scripts/evaluate.sh method/responses` pass.
- Kept the milestone at `method_runs`: the WhatCounts implementation and reusable gym run end-to-end, but current valid scores remain too close to floor to support `core_claim`.

### [2026-05-19 22:35] - method_runs
- Audited the existing reproduction with sub-agents and fixed a gym-integrity issue: evaluation now aligns responses to fixed labels from `data/official_questions.json` rather than trusting method-produced `ground_truth` fields.
- Re-scored saved artifacts after the fix. The implemented WhatCounts method runs end-to-end on official questions and prompt variants, but the valid local-model scores are mostly near floor, so the current evidence is downgraded from `core_claim_plus` to `method_runs`.
- Downloaded and wired Qwen2.5-14B-Instruct for a stronger main-benchmark GPU run intended to test whether an accessible open-weight model can support the core semantic-dependence claim.

### [2026-05-19 20:50] - core_claim
- Existing workspace implements the WhatCounts counting benchmark with official question artifacts, saved model responses, and reusable artifact-based evaluation.
- Verified `python3 validate.py --compare` passes, with no `eval/` or `data/` imports from `method/`.
- Re-scored saved artifacts: MiniMax-M2.7 achieves avg_accuracy=0.2000 and semantic_gap=0.3000 on the main benchmark; Qwen2.5-1.5B reproduces the protocol locally on main, explicit-separator, and XML-wrapped variants.
- Submitted an additional local Qwen3-1.7B run to expand coverage across the same three scored experiments.

### [2026-05-19 20:53] - core_claim_plus
- Audited the implementation and evaluation contract: `eval/` scores saved artifacts only and does not import `method/`; `data/` is independent from `method/`.
- Restored `core_claim_plus` because the workspace already reproduces the main WhatCounts claim and two prompt-format ablations with the implemented benchmark pipeline.
- Updated `scripts/reproduce.sh` so a fresh end-to-end run covers all currently scored experiments through the configurable benchmark job path.

### [2026-05-19 20:57] - core_claim_plus
- Reviewed failed Qwen3 job `d68f8e56-bd8`: the run stopped while loading the model because the container had a Transformers release without Qwen3 architecture support.
- Updated the environment package pins and setup health check so the next container overlay installs a Qwen3-capable Transformers stack.

### [2026-05-19 21:38] - core_claim_plus
- Qwen3-1.7B completed the main, explicit-separator, and XML-wrapped WhatCounts experiments with saved response artifacts and updated scores.
- The Qwen3 exact-count results are weak on the main benchmark, so a stronger open local model was added for a follow-up main-benchmark run.
- Downloaded Qwen2.5-7B-Instruct, added it to the local model map, and prepared the next job to run the main WhatCounts experiment only.

### [2026-05-19 21:50] - core_claim_plus
- Qwen2.5-7B-Instruct completed the main WhatCounts benchmark with avg_accuracy=0.0354 and semantic_gap=0.0750.
- Prepared a follow-up job for Qwen2.5-7B on the explicit-separator and XML-wrapped prompt variants to complete local 7B coverage across all scored experiments.

### [2026-05-19 22:12] - core_claim_plus
- Qwen2.5-7B-Instruct completed the explicit-separator variant with avg_accuracy=0.0521 and semantic_gap=0.1125.
- Qwen2.5-7B-Instruct completed the XML-wrapped variant with avg_accuracy=0.1521 and semantic_gap=0.1000.
- Restored the default run and reproduction scripts to execute Qwen2.5-7B across all three scored experiments.
