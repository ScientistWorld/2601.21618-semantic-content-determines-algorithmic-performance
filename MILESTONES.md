# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-19 20:50] - core_claim
- Existing workspace implements the WhatCounts counting benchmark with official question artifacts, saved model responses, and reusable artifact-based evaluation.
- Verified `python3 validate.py --compare` passes, with no `eval/` or `data/` imports from `method/`.
- Re-scored saved artifacts: MiniMax-M2.7 achieves avg_accuracy=0.2000 and semantic_gap=0.3000 on the main benchmark; Qwen2.5-1.5B reproduces the protocol locally on main, explicit-separator, and XML-wrapped variants.
- Submitted an additional local Qwen3-1.7B run to expand coverage across the same three scored experiments.
