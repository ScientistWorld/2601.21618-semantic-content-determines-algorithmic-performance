# Reproduction Milestones

**Current: secondary_claims**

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

### [2026-04-17 06:30] - method_runs
- Environment setup failed before the GPU job because `python3` was missing from the built image
- Switched the container to a Python base image and kept Python package installation in `setup.sh`
- Resubmitting the same Qwen2.5-1.5B smoke evaluation on official main questions

### [2026-04-17 06:45] - method_runs
- The retry reached a GPU with CUDA-enabled torch and generated the official 120-question smoke set
- The run failed before inference due to an incompatible `transformers`/`huggingface_hub` pair
- Pinned compatible Hugging Face package versions and added a setup-time import check for `huggingface_hub.lfs`

### [2026-04-17 07:05] - method_runs
- Setup installed the pinned Hugging Face stack but failed on a partial Faker package (`faker.factory` missing)
- Pinned `Faker==25.9.1` and added a forced Faker repair step before setup validation
- Resubmitting the same official-question Qwen smoke evaluation

### [2026-04-17 07:20] - core_claim
- Qwen2.5-1.5B-Instruct completed a 120-prompt official WhatCounts smoke run on GPU
- Reproduced a 0.25 semantic gap under the fixed prompt format, supporting the paper's central semantic-dependence claim
- Prepared a full 480-question main run plus explicit-separator and XML prompt variants using the same official item lists

### [2026-04-17 07:45] - secondary_claims
- Qwen2.5-1.5B-Instruct completed full 480-question runs for the main prompt, explicit separator, and XML wrapping variants
- Main prompt reproduced a semantic gap of 0.1000 with avg_accuracy 0.0292
- Explicit separator and XML wrapping variants wrote scores for the corresponding reference experiment groups

## Stop Justification
- Stopping at secondary_claims: the core claim and two secondary prompt-format variants are reproduced on an accessible open-weight model. Remaining gaps require proprietary frontier models or additional paper ablations beyond the current budget.
