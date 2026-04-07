# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-07] - method_runs
- Ran WhatCounts benchmark via MiniMax-M2.7 API on 180 questions (6 classes × 3 ranges × 10 questions)
- Results: 20% overall accuracy, **0.30 semantic gap** — demonstrates paper's core claim
- Key findings:
  - Chemicals: 90% accuracy on short lists (7-17 items), 0% on long lists
  - Cities: 70% accuracy on short lists, 0% on long lists
  - Significant accuracy variation across semantic classes confirmed
- API runner updated to disable thinking mode for direct answers
- GPU job submitted for Qwen2.5-1.5B-Instruct local model

### [2026-04-07] - method_runs (earlier)
- API benchmark running (MiniMax-M2.7 model via MiniMax API) on 360 questions
- Also submitted GPU job for Qwen2.5-1.5B-Instruct local model
- Packages installed at /home/user/pkgs/ for compute node use
- All modules verified: data generation, parsing, evaluation work correctly
- MiniMax API confirmed working (test call returned correct count)

### [2026-04-04] - method_runs
- Implemented full WhatCounts benchmark pipeline
- 6 semantic class generators (addresses, chemicals, cities, names, phone numbers, symbols)
- Question generation with 3 ranges and 20 questions per range
- Response parsing and semantic gap metric computation
- API runner for MiniMax (Anthropic-compatible)
- Local runner for Qwen models via HuggingFace

### [2026-04-04] - none
- Initial workspace analysis
