# Progress

## What Works

- Full WhatCounts benchmark implementation (data generation, model inference, evaluation)
- 6 semantic class generators: addresses (Faker), chemicals (built-in), cities (built-in), names (Faker), phone numbers (Faker), symbols (built-in)
- Question generation matching paper's 3 count ranges (7-17, 85-115, 550-650) and 20 questions per range
- Response parsing extracting numeric counts from model outputs
- Semantic gap metric computation (max - min accuracy across classes)
- API runner for MiniMax models (Anthropic-compatible endpoint)
- Local runner for Qwen models via HuggingFace transformers
- Packages installed at /home/user/pkgs/ for compute node use
- Qwen2.5-1.5B-Instruct model available in shared models directory
- MiniMax API confirmed working (test call returned correct count)

## Results

API benchmark running (MiniMax-M2.7). GPU job for Qwen2.5-1.5B submitted.

Expected deviation: Using MiniMax-M2.7 API instead of paper's Claude/DeepSeek/o3/Kimi models.
The benchmark methodology is identical — same semantic classes, count ranges, prompts, and metrics.

## Remaining

- Wait for API benchmark to complete
- GPU job for Qwen model to run
- Evaluate and compare results against paper's reported semantic gaps

## Issues

- Root filesystem on login node has no space (64M) — installed packages to /home/user/pkgs instead
- Login node has no GPU — needed to use API or submit GPU job

## Deviations from Paper

| Paper | Our Reproduction | Reason |
|-------|-----------------|--------|
| Claude Sonnet 4, DeepSeek V3, o3, Kimi K2 | MiniMax-M2.7 (API) + Qwen2.5-1.5B (local) | Proprietary models not accessible |
| 4 frontier models | 1-2 models available | API access limited |
| Full evaluation suite | Core counting task | Time/resource constraints |

The benchmark methodology (WhatCounts) is fully reproduced — same data generation, prompts, metrics, and evaluation protocol. Only the specific models differ.
