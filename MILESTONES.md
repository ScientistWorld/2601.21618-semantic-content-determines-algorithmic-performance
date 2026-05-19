# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-19 23:45] - core_claim_plus
- Qwen2.5-14B completed the main, explicit-separator, and XML-wrapped WhatCounts experiments on the full 480-question official manifest.
- Full scores show non-trivial exact-count performance and semantic dependence across prompt formats: main avg_accuracy=0.1104/semantic_gap=0.1625, explicit_separator avg_accuracy=0.1375/semantic_gap=0.1625, XML avg_accuracy=0.2083/semantic_gap=0.1125.
- XML wrapping improves average exact-count accuracy over the main prompt while a semantic-class gap remains, reproducing the core paper claim plus representation-control settings on an accessible local model.

### [2026-05-19 23:10] - method_runs
- Qwen2.5-14B completed the full 480-question main WhatCounts run: avg_accuracy=0.1104, semantic_gap=0.1625, range_accuracy_gap=0.4417.
- Added Qwen2.5-14B as a tracked local baseline in `scoring/reference.json`; `python3 validate.py --compare` passes again.
- Keeping milestone at `method_runs` until the 14B explicit-separator and XML-wrapped representation-control variants finish, because the main run's correct answers are concentrated in the shortest count range.

### [2026-05-19 22:50] - method_runs
- Continuing-agent audit restored `method_runs`: the workspace implements the paper's WhatCounts computation directly, `eval/` remains independent of `method/`, and `python3 validate.py --compare` passes.
- No Qwen2.5-14B response artifact is present yet, so `core_claim` is still pending on a stronger local-model run.
- Updated the compute entrypoint to refresh full, train, and held-out test score files after new benchmark responses.
- Hardened evaluators to skip incomplete response artifacts; the partial historical MiniMax run is no longer included in current score files.

### [2026-05-19 22:47] - method_runs
- Existing workspace implements the WhatCounts benchmark with official question artifacts, local LLM inference, exact-count parsing, semantic-gap evaluation, baseline generation, and reusable scripts.
- Validated that `python validate.py --compare` passes and that saved Qwen/MiniMax runs execute the paper's actual counting protocol end-to-end.
- Current open-weight scores are near floor on the main prompt, so `core_claim` is not yet justified; prepared a stronger Qwen2.5-14B run to test the core claim.

## Stop Justification
- Stopping at `core_claim_plus`: the benchmark method, evaluator, data, environment, and end-to-end scripts are packaged, and the strongest local model reproduces the semantic-dependence pattern on the main prompt plus two representation-control variants.
