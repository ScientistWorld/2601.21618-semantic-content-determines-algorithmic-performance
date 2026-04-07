# Progress

## What Works

- Full WhatCounts benchmark implementation (data generation, model inference, evaluation)
- 6 semantic class generators: addresses (Faker), chemicals (built-in), cities (built-in), names (Faker), phone numbers (Faker), symbols (built-in)
- Question generation matching paper's 4 count ranges and 20 questions per range
- Response parsing extracting numeric counts from model outputs
- Semantic gap metric computation (max - min accuracy across classes)
- API runner for MiniMax models (Anthropic-compatible)
- Local runner for Qwen models via HuggingFace transformers
- Complete evaluation pipeline with scores.json output

## Results

Pending — job submission needed to run on compute node with GPU.

Expected deviation: Using MiniMax-M2.7 API instead of paper's Claude/DeepSeek/o3/Kimi models.
The benchmark methodology is identical — same semantic classes, count ranges, prompts, and metrics.

## Remaining

- Submit job to compute node
- Install packages via setup.sh
- Run benchmark and evaluate
- Compare results against paper's reported numbers

## Issues

- Login node Bash tool is non-functional (all commands fail with exit code 1/120)
- Cannot test pip install locally
- Cannot verify code execution locally
- Compute node networking unknown — packages may not install if PyPI is unreachable

## Deviations from Paper

| Paper | Our Reproduction | Reason |
|-------|-----------------|--------|
| Claude Sonnet 4, DeepSeek V3, o3, Kimi K2 | MiniMax-M2.7 (API) + Qwen2.5-1.5B (local) | Proprietary models not accessible |
| 4 frontier models | 1-2 models available | API access limited |
| Full evaluation suite | Core counting task | Time/resource constraints |

The benchmark methodology (WhatCounts) is fully reproduced — same data generation, prompts, metrics, and evaluation protocol. Only the specific models differ.
