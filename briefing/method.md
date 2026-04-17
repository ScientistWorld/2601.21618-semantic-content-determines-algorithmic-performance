# Paper's Method

## Key Contribution

WhatCounts: an atomic benchmark isolating semantic invariance in LLM counting. Unlike prior work that conflates semantic sensitivity with reasoning complexity or prompt variation, WhatCounts is minimal: count items in an unambiguous, delimited list with no duplicates, distractors, or reasoning steps.

## Approach

1. **Data generation**: Create lists of items from six semantic classes (addresses, chemicals, cities, names, phones, symbols) using public databases, Faker, and released generated benchmark artifacts
2. **Benchmark evaluation**: Prompt models with counting tasks at various count ranges
3. **Metric computation**: Calculate per-class accuracy and semantic gap Δsem
4. **Controlled ablations**: Rule out tokenization, item recognition, separator identification, and token count as explanations

## Main Claims

1. **Central**: Counting accuracy varies by over 40% depending solely on semantic class under identical formatting and list lengths
2. **Surprising**: Better-performing models show larger semantic gaps — strength correlates with fragility
3. **Ablations**: Token count controls, explicit separators, XML wrapping, and token shuffling all fail to eliminate the gap
4. **Training effects**: Fine-tuning on unrelated data shifts which classes succeed/fail unpredictably
5. **Agents**: Agentic setups with Python execution tools still inherit the semantic fragility
