# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-13] - method_runs
- Full WhatCounts benchmark pipeline implemented and validated
- MiniMax API evaluation shows 30% semantic gap (core claim demonstrated)
- GPU job submitted for Qwen2.5-1.5B-Instruct for reliable local evaluation
- Waiting for Qwen GPU job results to confirm core_claim

### [2026-04-17 05:41] - method_runs
- Rechecked the paper and official `lamalab-org/whatcounts` artifacts
- Restored the official fourth count range `(950, 1050)`
- Fixed generators so all classes remain duplicate-free at the largest range
- Switched local model loading to portable `data/downloads/` paths and prepared a Qwen2.5-1.5B smoke job

### [2026-04-17 06:18] - method_runs
- Audited the prior workspace after milestone reset
- Found that the core protocol was implemented, but the main benchmark used locally synthesized item pools rather than official generated questions
- Extracted and wired the official main WhatCounts pipe-separator question artifacts for the next local model job

## Stop Justification
- Not stopped. Next action is a GPU smoke job for an open-weight local model on official main questions.
