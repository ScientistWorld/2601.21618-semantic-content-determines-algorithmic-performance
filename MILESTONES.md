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

## Stop Justification
- Not stopped. Next action is a GPU smoke job for an open-weight local model on official main questions.
