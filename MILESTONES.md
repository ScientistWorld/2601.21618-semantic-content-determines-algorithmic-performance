# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-04] - method_runs
- Read and analyzed the WhatCounts paper (2601.21618)
- Paper studies semantic invariance in LLM counting — LLMs show 40%+ accuracy variation depending on semantic class
- Implemented the full WhatCounts benchmark pipeline:
  - `data/generators.py`: 6 semantic class generators (addresses via Faker, chemicals, cities, names via Faker, phone numbers via Faker, symbols)
  - `data/dataset.py`: Question generation with 4 count ranges and 20 questions per range
  - `eval/parse.py`: Response parsing and binary accuracy evaluation
  - `eval/evaluator.py` + `eval/score.py`: Metric computation and scores.json writing
  - `method/api_runner.py`: API runner for MiniMax (Anthropic-compatible endpoint)
  - `method/local_runner.py`: Local model runner for Qwen models
  - `method/benchmark.py`: Full benchmark orchestrator
  - All shell scripts for evaluation pipeline
- Paper's method is the benchmark itself (evaluation methodology, not training)
- Available models differ from paper (MiniMax instead of Claude/DeepSeek/o3) but methodology is identical

### [2026-04-04] - none
- Initial workspace analysis
