# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-19 00:00] - method_runs
- Implemented the WhatCounts benchmark with the paper's official question manifest, prompt variants, exact-count scoring, and semantic-gap metrics.
- Prior Qwen2.5 local artifacts completed, but audit found that long prompts could be silently truncated at the default 32k context.
- Patched local inference to enable Qwen2.5 long-context YaRN scaling and fail loudly on any remaining over-context prompt.
- Submitting an untruncated Qwen2.5-14B rerun before reclaiming `core_claim` or `core_claim_plus`.

## Stop Justification
- Not stopped; untruncated Qwen2.5-14B rerun is pending.
