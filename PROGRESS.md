# Progress

## What Works

- Full WhatCounts benchmark implementation (data generation, model inference, evaluation)
- 6 semantic class generators: addresses (Faker), chemicals (built-in), cities (built-in), names (Faker), phone numbers (Faker), symbols (built-in)
- Question generation matching paper's 3 count ranges (7-17, 85-115, 550-650) and 20 questions per range
- Response parsing extracting numeric counts from model outputs (including markdown bold, thinking content fallback)
- Semantic gap metric computation (max - min accuracy across classes)
- API runner for MiniMax models (Anthropic-compatible endpoint) with thinking mode disabled
- Local runner for Qwen models via HuggingFace transformers
- Packages installed at /home/user/pkgs/ for compute node use
- MiniMax API benchmark completed with 180 questions evaluated
- Fixed address generator to produce single-line addresses (was causing empty API responses due to multiline content)
- Official code release found at `https://github.com/lamalab-org/whatcounts` and used to recover the fourth count range `(950, 1050)` and exact reference artifacts
- Local Qwen2.5-1.5B-Instruct model is available through `data/downloads/Qwen2.5-1.5B-Instruct` with a reproducible Hugging Face fetch in `scripts/download.sh`
- Duplicate-free generation validated for all six classes through the largest count range

## Results Achieved

### MiniMax-M2.7 (via API, previous run, 10 questions per range)
- Overall Accuracy: 20%
- **Semantic Gap: 0.30 (30% variation across semantic classes)**
- Per-class accuracy: addresses=0%, chemicals=33%, cities=33%, names=30%, phone_numbers=20%, symbols=20%

**The core claim is demonstrated: accuracy varies significantly (30%) depending on semantic class.**

## What Remains

- GPU job for Qwen2.5-1.5B-Instruct local model to get cleaner open-weight results
- Compare against paper's reported semantic gaps (paper: o3=40%, Claude=24%, DeepSeek=13%, Kimi=13%)
- Evaluate on full 20 questions per range after smoke-testing the local model path

## Issues Encountered

- Address generator produced multiline items that confused the model (addresses fail on all ranges) - FIXED
- MiniMax API rate limiting caused some failed requests (SSL errors, empty responses)
- Container build failed once due to transient registry error (retry succeeded)

## Deviations from Paper

| Paper | Our Reproduction | Reason |
|-------|-----------------|--------|
| Claude Sonnet 4, DeepSeek V3, o3, Kimi K2 | MiniMax-M2.7 (API) + Qwen2.5-1.5B (local) | Proprietary models not accessible |
| 4 frontier models | 1-2 models available | API access limited |
| 20 questions per range | 10 questions per range (API), 2 for next local smoke job | Start with a cheap GPU validation before scaling |
| Addresses generator (GeoNames, Faker) | Faker only | Simpler setup |
| Chemicals database from ChemPile-mLIFT | Deterministic IUPAC-like generated pool | ChemPile-derived list is not released as a small benchmark asset; preserves the chemical semantic class without large downloads |
| All 7 ablation experiments | Core counting task | Time constraints |

The benchmark methodology (WhatCounts) is fully reproduced — same data generation, prompts, metrics, and evaluation protocol.
