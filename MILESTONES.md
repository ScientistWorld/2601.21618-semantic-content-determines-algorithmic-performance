# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-19 22:47] - method_runs
- Existing workspace implements the WhatCounts benchmark with official question artifacts, local LLM inference, exact-count parsing, semantic-gap evaluation, baseline generation, and reusable scripts.
- Validated that `python validate.py --compare` passes and that saved Qwen/MiniMax runs execute the paper's actual counting protocol end-to-end.
- Current open-weight scores are near floor on the main prompt, so `core_claim` is not yet justified; prepared a stronger Qwen2.5-14B run to test the core claim.

## Stop Justification
- Not stopped. Continuing with a submitted 14B main-benchmark job.
