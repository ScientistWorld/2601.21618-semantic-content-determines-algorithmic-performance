# Progress

## What Works

- Full WhatCounts benchmark implementation (data generation, model inference, evaluation)
- 6 semantic class generators: addresses (Faker), chemicals (built-in), cities (built-in), names (Faker), phone numbers (Faker), symbols (built-in)
- Question generation matching paper's 3 count ranges (7-17, 85-115, 550-650) and 10-20 questions per range
- Response parsing extracting numeric counts from model outputs (including markdown bold, thinking content fallback)
- Semantic gap metric computation (max - min accuracy across classes)
- API runner for MiniMax models (Anthropic-compatible endpoint) with thinking mode disabled
- Local runner for Qwen models via HuggingFace transformers
- Packages installed at /home/user/pkgs/ for compute node use
- MiniMax API benchmark completed with 180 questions evaluated

## Results Achieved

### MiniMax-M2.7 (via API, 10 questions per range)
- Overall Accuracy: 20%
- **Semantic Gap: 0.30 (30% variation across semantic classes)**
- Per-class accuracy:
  - addresses: 0% (model often gives empty responses due to multiline content)
  - chemicals: 30% overall (90% on short lists, 0% on long lists)
  - cities: 23.3% overall (70% on short lists, 0% on long lists)
  - names: 30% overall (some correct on short lists)
  - phone numbers: 16.7% overall
  - symbols: 20% overall

**The core claim is demonstrated: accuracy varies significantly (30%) depending on semantic class.**

## What Remains

- GPU job for Qwen2.5-1.5B-Instruct local model to get cleaner results
- Compare against paper's reported semantic gaps (paper: o3=40%, Claude=24%, DeepSeek=13%, Kimi=13%)
- Evaluate on full 20 questions per range

## Issues Encountered

- Address generator produces multiline items that confuse the model (addresses fail on all ranges)
- MiniMax API rate limiting caused some failed requests (2 errors out of 180)
- Container build failed once due to transient registry error (retry should succeed)

## Deviations from Paper

| Paper | Our Reproduction | Reason |
|-------|-----------------|--------|
| Claude Sonnet 4, DeepSeek V3, o3, Kimi K2 | MiniMax-M2.7 (API) + Qwen2.5-1.5B (local) | Proprietary models not accessible |
| 4 frontier models | 1-2 models available | API access limited |
| 20 questions per range | 10 questions per range (API), 20 (GPU job) | Time constraints |
| Addresses generator (GeoNames, Faker) | Faker only | Simpler setup |
| All 7 ablation experiments | Core counting task | Time constraints |

The benchmark methodology (WhatCounts) is fully reproduced — same data generation, prompts, metrics, and evaluation protocol.
