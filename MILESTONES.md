# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-07] - method_runs
- API benchmark running (MiniMax-M2.7 model via MiniMax API) on 360 questions (6 classes × 3 ranges × 20 questions)
- Also submitting GPU job for Qwen2.5-1.5B-Instruct local model
- Packages installed at /home/user/pkgs/ for compute node use
- All modules verified: data generation, parsing, evaluation work correctly
- MiniMax API verified working (returns correct count for simple test)
- Paper's core claim: counting accuracy varies significantly across semantic classes

### [2026-04-04] - method_runs
- Implemented full WhatCounts benchmark pipeline
- 6 semantic class generators (addresses, chemicals, cities, names, phone numbers, symbols)
- Question generation with 4 ranges and 20 questions per range
- Response parsing and semantic gap metric computation
- API runner for MiniMax (Anthropic-compatible)
- Local runner for Qwen models via HuggingFace

### [2026-04-04] - none
- Initial workspace analysis
