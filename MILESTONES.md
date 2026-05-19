# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-19 00:00] - method_runs
- Implemented the WhatCounts benchmark with the paper's official question manifest, prompt variants, exact-count scoring, and semantic-gap metrics.
- Prior Qwen2.5 local artifacts completed, but audit found that long prompts could be silently truncated at the default 32k context.
- Patched local inference to enable Qwen2.5 long-context YaRN scaling and fail loudly on any remaining over-context prompt.
- Submitting an untruncated Qwen2.5-14B rerun before reclaiming `core_claim` or `core_claim_plus`.

### [2026-05-19 23:56] - method_runs
- Job `5634c46d-12c` failed before model loading because an inner `import os` in `LocalRunner.__init__` shadowed the module-level import.
- Removed the inner import and resubmitting the same no-truncation Qwen2.5-14B rerun.

## Stop Justification
- Not stopped; fixed rerun is being submitted.
