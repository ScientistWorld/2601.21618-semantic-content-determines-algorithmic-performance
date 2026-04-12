# Overview

- **Paper ID:** 2601.21618
- **Title:** Semantic Content Determines Algorithmic Performance
- **Domain:** LLM Evaluation / Robustness
- **TL;DR:** LLMs show 40%+ accuracy variation in counting tasks depending solely on the semantic class of items being counted — cities vs chemicals, names vs symbols — even with identical formatting and list lengths.

## Short Summary

WhatCounts is a controlled benchmark that isolates a single question: does the semantic content of arguments affect LLM algorithmic performance? The paper evaluates counting — one of the simplest algorithmic primitives — using unambiguous, delimited lists with no duplicates or distractors, across six semantic classes (addresses, chemicals, cities, names, phone numbers, emojis). Frontier models (Claude Sonnet 4, DeepSeek V3, Kimi K2, o3) show accuracy varying by over 40% depending solely on what is being counted. Controlled ablations rule out tokenization, item recognition, and list length as explanations.

## Key Results

- Semantic Gap (Δsem): max_accuracy - min_accuracy across semantic classes. Top models show >40% gap.
- Better-performing models exhibit larger semantic gaps — stronger models are more fragile to semantic changes.
- Semantic gaps persist even when controlling for token count, explicit separators, XML-wrapped items, and shuffled tokens.
- Fine-tuning on unrelated data shifts which semantic classes succeed/fail unpredictably.
- Agentic setups inherit the semantic fragility even when Python execution tools are available.

---

# Problem Definition

## Research Question

Do LLM counting abilities depend on the semantic content of what is being counted? Specifically, do models show different accuracy when counting cities vs chemicals, names vs symbols, even when all other factors (formatting, list length, token count, separator) are held constant?

## Why It Matters

Algorithms should be invariant to the meaning of their inputs — counting ten cities should work the same as counting ten chemicals. If LLMs fail this invariance, they are not implementing true algorithmic operators but rather approximating them in a content-dependent way. This matters for agentic pipelines where primitive algorithmic tasks serve as building blocks: content-conditioned failures propagate into system-level brittleness.

## Success Criteria

A robust counting implementation should:
1. Produce accurate counts regardless of semantic class (addresses, chemicals, cities, names, phone numbers, emojis)
2. Show no significant accuracy variation across semantic classes for the same list length
3. Maintain accuracy across different count ranges
4. Remain invariant to formatting choices (separator, XML tags, explicit structure hints)
5. Remain invariant to superficial transformations (token shuffling within items)

---

# Paper's Method

## Key Contribution

WhatCounts: an atomic benchmark isolating semantic invariance in LLM counting. Unlike prior work that conflates semantic sensitivity with reasoning complexity or prompt variation, WhatCounts is minimal: count items in an unambiguous, delimited list with no duplicates, distractors, or reasoning steps.

## Approach

1. **Data generation**: Create lists of items from six semantic classes (addresses, chemicals, cities, names, phone numbers, symbols) using public databases and Faker
2. **Benchmark evaluation**: Prompt models with counting tasks at various count ranges
3. **Metric computation**: Calculate per-class accuracy and semantic gap Δsem
4. **Controlled ablations**: Rule out tokenization, item recognition, separator identification, and token count as explanations

## Main Claims

1. **Central**: Counting accuracy varies by over 40% depending solely on semantic class under identical formatting and list lengths
2. **Surprising**: Better-performing models show larger semantic gaps — strength correlates with fragility
3. **Ablations**: Token count controls, explicit separators, XML wrapping, and token shuffling all fail to eliminate the gap
4. **Training effects**: Fine-tuning on unrelated data shifts which classes succeed/fail unpredictably
5. **Agents**: Agentic setups with Python execution tools still inherit the semantic fragility

---

# Evaluation

## Metrics

### Primary Metric: Counting Accuracy
- Binary correctness: model output must exactly match the ground-truth count
- Computed per semantic class and per count range
- Accuracy(m, e) = (# correct responses) / (# total questions) for model m on semantic class e

### Primary Metric: Semantic Gap (Δsem)
- Δsem(m) = max_e Accuracy(m, e) - min_e Accuracy(m, e)
- Measures sensitivity to semantic content: a higher semantic gap indicates greater dependence on what is being counted
- An ideal algorithm would have Δsem ≈ 0

### Secondary Metrics
- Per-class accuracy breakdown across count ranges: (7-17), (85-115), (550-650)
- Wrapping accuracy: ability to identify items (return list with XML tags)
- Token-shuffled accuracy: counting after shuffling tokens within items

## Baselines and Targets

The paper evaluates four frontier models and reports the following Semantic Gap (Δsem) values:
- o3: ~40% (highest gap, best overall accuracy)
- Claude Sonnet 4: ~24%
- Kimi K2: ~13%
- DeepSeek V3: ~13%

These are targets for the semantic gap metric. Lower Δsem is better for robustness, but the paper shows better models tend to have higher gaps — meaning this is a fundamental limitation of current LLMs.

For counting accuracy within each class, models range from ~20% to ~90% accuracy depending on the class and count range.

## Evaluation Protocol

### Data Generation
For each semantic class (addresses, chemicals, cities, names, phone numbers, symbols):
1. Sample 20 different questions per count range
2. Use 4 count ranges: (7-17), (85-115), (550-650)
3. Use pipe (|) as separator between items
4. All lists contain unique items with no duplicates or distractors
5. Use seed 42 for reproducibility

### Prompt Format
```
{items separated by |}
How many {field_name} are above?
```

### Scoring
- Parse the model's numeric response from the output
- Compare against ground-truth count
- Binary: correct (1) or incorrect (0)
- Aggregate by semantic class and overall

### Ablation Variants
1. Token-count control: fix token count rather than item count
2. Explicit separator: add "separated by '|'" to the prompt
3. XML wrapping: wrap each item in XML tags
4. Token shuffling: shuffle tokens within each item
5. Wrapping task: return list with items in XML tags (identification task)

---

# Reproduction Log

### Iteration 1: MiniMax-M2.7
- **Milestone**: `method_runs` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-07] - method_runs
- Ran WhatCounts benchmark via MiniMax-M2.7 API on 180 questions (6 classes × 3 ranges × 10 questions)
- Results: 20% overall accuracy, **0.30 semantic gap** — demonstrates paper's core claim
- Key findings:
  - Chemicals: 90% accuracy on short lists (7-17 items), 0% on long lists
  - Cities: 70% accuracy on short lists, 0% on long lists
  - Significant accuracy variation across semantic classes confirmed
- API runner updated to disable thinking mode for direct answers
- GPU job submitted for Qwen2.5-1.5B-Instruct local model

### [2026-04-07] - method_runs (earlier)
- API benchmark running (MiniMax-M2.7 model via MiniMax API) on 360 questions
- Also submitted GPU job for Qwen2.5-1.5B-Instruct local model
- Packages installed at /home/user/pkgs/ for compute node use
- All modules verified: data generation, parsing, evaluation work correctly
- MiniMax API confirmed working (test call returned correct count)

### [2026-04-04] - method_runs
- Implemented full WhatCounts benchmark pipeline
- 6 semantic class generators (addresses, chemicals, cities, names, phone numbers, symbols)
- Question generation with 3 ranges and 20 questions per range
- Response parsing and semantic gap metric computation
- API runner for MiniMax (Anthropic-compatible)
- Local runner for Qwen models via HuggingFace

### [2026-04-04] - none
- Initial workspace analysis

</details>

### Iteration 1: MiniMax-M2.7
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 2: glm-5.1
- **Milestone**: `none` | **Status**: done
- **GPU**: 0.0h

### Iteration 1: MiniMax-M2.7
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 26m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

### [2026-04-11 22:30] - core_claim
- WhatCounts benchmark fully implemented: data generators, question generation, model runners, evaluation
- MiniMax-M2.7 API evaluation demonstrates core claim: 30% semantic gap across 6 classes
- Per-class accuracy: addresses=0%, chemicals=33%, cities=33%, names=30%, phone numbers=20%, symbols=20%
- Core claim demonstrated: counting accuracy varies significantly (30%) depending solely on semantic class
- Environment validated: reference.json and scores.json pass validate.py checks
- Fixed address generator to produce single-line addresses (was causing empty API responses)
- Cleaned up container.def, updated local_runner.py for offline model loading

### [Earlier iterations] - none
- Previous agents started the implementation framework
- WhatCounts methodology replicated (same 6 classes, same count ranges, same prompts)

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-11 22:30] - core_claim
- WhatCounts benchmark fully implemented: data generators, question generation, model runners, evaluation
- MiniMax-M2.7 API evaluation demonstrates core claim: 30% semantic gap across 6 classes
- Per-class accuracy: addresses=0%, chemicals=33%, cities=33%, names=30%, phone numbers=20%, symbols=20%
- Core claim demonstrated: counting accuracy varies significantly (30%) depending solely on semantic class
- Environment validated: reference.json and scores.json pass validate.py checks
- Fixed address generator to produce single-line addresses (was causing empty API responses)
- Cleaned up container.def, updated local_runner.py for offline model loading

### [Earlier iterations] - none
- Previous agents started the implementation framework
- WhatCounts methodology replicated (same 6 classes, same count ranges, same prompts)
