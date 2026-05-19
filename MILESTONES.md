# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-19 23:44] - core_claim_plus
- Implemented and validated the WhatCounts benchmark procedure: fixed duplicate-free semantic-class lists, pipe-separated prompts, deterministic local LLM inference, exact-count scoring, and semantic-gap measurement.
- Reproduced the core semantic-dependence claim with Qwen2.5-14B on the main benchmark: avg_accuracy=0.1104, semantic_gap=0.1625.
- Extended the reproduction to explicit-separator and XML-wrapped variants; both preserve semantic-class variation while testing representation/segmentation controls.

### [2026-05-19 23:45] - core_claim_plus
- Continuation audit confirmed the implementation is the paper's actual WhatCounts procedure rather than a surrogate, and `eval/` remains independent from `method/`.
- Refreshed `scoring/baseline_scores.json` through `scripts/baseline.sh` so the baseline artifact includes all current target metrics.
- Re-ran `python validate.py --compare`; all scoring and structure checks passed.

## Stop Justification
- Completed at milestone `core_claim_plus`; higher milestones would require broader paper ablations or unavailable frontier/proprietary model access.
