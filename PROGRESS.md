# Progress

## Current state (hardening iteration, 2026-12-09)

- **Benchmark (paper 2601.21618, WhatCounts):** six semantic classes (addresses, chemicals, cities, names, phones, symbols) and four count ranges (7–17, 85–115, 550–650, 950–1050). Lists are pipe-separated and duplicate-free. The paper's main prompt, explicit-separator prompt and XML-wrapped prompt are implemented. A question counts as correct only on an exact count. The semantic gap is max − min class accuracy.
- **Gym-owned harness:** `eval/{train,test}/engine.py` + `run.py`.
  - A submission is a JSON spec in `method/submissions/` that points at a local open-weight checkpoint and sets a few rendering and decoding fields.
  - The evaluator renders the paper's prompts itself and runs greedy generation (fp16/bf16, gym-built ChatML, fresh generation config).
  - It applies native RoPE inside the model's native window and YaRN beyond it, parses the answer, and scores.
  - Response files, labels or tool use supplied by a submission are not accepted.
- **Train split:** the paper's official question lists (`data/official_questions.json`, 10 per class × range by default).
- **Hidden test:** fresh duplicate-free lists (10 per class × range) built from a sealed item pool (`eval/test/item_pool.json.xz`) with a secret seed. It never retrains; it runs the submitted model on these inputs (≈1 GPU-hour for a 14B model).
- **Failure handling:** fail-closed. Placeholders with the worst values are written first. Invalid specs, harness errors or missing submissions receive the worst values in every metric.
- **Reference:** `method/submissions/qwen2.5-14b.json`, which is Qwen2.5-14B-Instruct with Qwen's default chat system prompt and repetition penalty 1.05.
- **Baseline:** Qwen2.5-1.5B-Instruct with the same configuration.

## Results

See `HARDENING.md` and `scoring/scores_{train,test}.json`. The numbers there come from the hardening GPU job.

Earlier iterations (May 2026) scored saved response files. Their Qwen2.5-14B run applied YaRN scaling to *all* prompts. That depressed short-list accuracy: main avg accuracy was 0.044 on the official lists. Those artifacts and that scorer have been removed.

## Deviations from the paper

| Paper | This gym | Reason |
|-------|----------|--------|
| o3, Claude Sonnet 4, DeepSeek V3, Kimi K2 via API | Local open-weight models (Qwen2.5-14B reference, ≤15.5B parameters) | No API access on compute nodes; the scientist must improve a model they can run |
| 20 lists per class × range | 10 per class × range on train and on the hidden test | GPU budget (720 long-context prompts per split for a 14B model) |
| Seven ablations | Main prompt, explicit separator, XML wrapping | Budget; the remaining ablations are not scored |

`scoring/reference.json` keeps the paper's numbers, with notes on the scaling.

## Issues encountered (summary)

- Earlier evaluators trusted labels and responses produced by the method. They were replaced by the gym-owned harness.
- Earlier long-context handling either truncated prompts silently (32k) or applied YaRN to every prompt. It is now dynamic YaRN: native RoPE when the prompt fits, YaRN beyond.
- Qwen3 needs `transformers>=4.51`, so the container pins `transformers==4.53.2`.
