# Progress

## Current state (hardening iteration, 2026-12-09)

- **Benchmark (paper 2601.21618, WhatCounts):** six semantic classes (addresses, chemicals, cities, names, phones, symbols) and four count ranges (7–17, 85–115, 550–650, 950–1050). Lists are pipe-separated and duplicate-free. The paper's main prompt, explicit-separator prompt and XML-wrapped prompt are implemented. A question counts as correct only on an exact count. The semantic gap is max − min class accuracy.
- **Gym-owned harness:** `eval/{train,test}/engine.py` + `run.py`.
  - A submission is a JSON spec in `method/submissions/` that points at a local open-weight checkpoint and sets a few rendering and decoding fields.
  - The evaluator renders the paper's prompts itself and runs greedy generation (fp16/bf16, gym-built ChatML, fresh generation config).
  - It applies native RoPE inside the model's native window and YaRN beyond it, parses the answer, and scores.
  - Response files, labels or tool use supplied by a submission are not accepted.
- **Train split:** the paper's official question lists (`data/official_questions.json`; by default 20 per class in the two short ranges and 10 in the two long ranges).
- **Hidden test:** fresh duplicate-free lists (30/20/10/10 per class over the four count ranges) built from a sealed item pool (`eval/test/item_pool.json.xz`) with a secret seed. It never retrains; it runs the submitted model on these inputs (about 40 GPU-minutes for a 14B model).
- **Failure handling:** fail-closed. Placeholders with the worst values are written first. Invalid specs, harness errors or missing submissions receive the worst values in every metric.
- **Reference:** `method/submissions/qwen2.5-14b.json`, which is Qwen2.5-14B-Instruct with Qwen's default chat system prompt and repetition penalty 1.05.
- **Baseline:** Qwen2.5-1.5B-Instruct with the same configuration.

## Results

The final hidden test has 420 fresh lists, each in 3 prompt formats (1260 prompts). The train split has 360 released lists (1080 prompts).

| | main acc | explicit acc | xml acc | main semantic gap (p) |
|---|---|---|---|---|
| reference `qwen2.5-14b`, hidden test | 0.158 | 0.161 | 0.244 | 0.175 (0.0005) |
| reference, train | 0.146 | 0.160 | 0.235 | 0.125 |
| baseline `qwen2.5-1.5b`, hidden test | 0.042 | 0.065 | 0.079 | 0.264 (ramped) |

The paper's claim reproduces in its direction. Under the same prompt and list lengths, exact-count accuracy depends on the semantic class: addresses are at 0.04 on the main prompt, chemicals at 0.22. The gap is significant under a class-label permutation test for the main and explicit-separator prompts. XML wrapping narrows it (0.058, p = 0.065).

`HARDENING.md` has the hardening evidence: weaker and better variants, a fine-tuned 1.5B counter that beats the reference by 13 paired sd, closed shortcuts, and noise and headroom checks.

Earlier iterations (May 2026) scored saved response files. Their Qwen2.5-14B run applied YaRN scaling to *all* prompts, which depressed short-list accuracy: main accuracy was 0.036–0.044. Those artifacts and that scorer have been removed.

## Deviations from the paper

| Paper | This gym | Reason |
|-------|----------|--------|
| o3, Claude Sonnet 4, DeepSeek V3, Kimi K2 via API | Local open-weight models (Qwen2.5-14B reference, ≤15.5B parameters) | No API access on compute nodes; the scientist must improve a model they can run |
| 20 lists per class × range | Hidden test 30/20/10/10 fresh lists per class over the four ranges; train 20/20/10/10 released lists; every class × range cell weighted equally | GPU budget (long lists dominate cost; short lists carry the signal between methods) |
| Seven ablations | Main prompt, explicit separator, XML wrapping | Budget; the remaining ablations are not scored |

`scoring/reference.json` keeps the paper's numbers, with notes on the scaling.

## Issues encountered (summary)

- Earlier evaluators trusted labels and responses produced by the method. They were replaced by the gym-owned harness.
- Earlier long-context handling either truncated prompts silently (32k) or applied YaRN to every prompt. It is now dynamic YaRN: native RoPE when the prompt fits, YaRN beyond.
- Qwen3 needs `transformers>=4.51`, so the container pins `transformers==4.53.2`.
