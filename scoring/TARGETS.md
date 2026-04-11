# Evaluation Targets

## Primary: semantic_gap
The semantic gap (max accuracy - min accuracy across semantic classes) measures how much LLM counting performance varies depending on what is being counted. Lower is better — a robust model should count equally well regardless of whether items are cities, chemicals, names, symbols, etc.
- **Metric**: semantic_gap (lower is better, coefficient: -1.0 in composite)
- **Experiment**: whatcounts_main
- **How to measure**: Run the WhatCounts benchmark, compute per-class accuracy, take max(accuracy) - min(accuracy)

## Primary: avg_accuracy
Average counting accuracy across all semantic classes. Higher is better — the model should count correctly.
- **Metric**: avg_accuracy (higher is better, coefficient: +0.5 in composite)
- **Experiment**: whatcounts_main
- **How to measure**: Average of per-class accuracies across the 6 semantic classes

## Ablation: token_count_control
Semantic gap should persist when controlling for token count (not item count). This rules out that the gap is due to tokenization differences.
- **Metric**: semantic_gap (lower is better)
- **Experiment**: token_count_control

## Ablation: explicit_separator
Semantic gap should persist even when the separator is explicitly mentioned in the prompt. This rules out that the gap is due to not recognizing list structure.
- **Metric**: semantic_gap (lower is better)
- **Experiment**: explicit_separator

## Ablation: xml_wrapping
Semantic gap should persist even when items are wrapped in XML tags. This rules out that the gap is due to item identification failure.
- **Metric**: semantic_gap (lower is better)
- **Experiment**: xml_wrapping

## Ablation: identification_vs_counting
Models should identify items better than they count them. The gap in identification accuracy across classes should be smaller than the gap in counting accuracy.
- **Metric**: counting_accuracy (higher is better)
- **Experiment**: identification_vs_counting

## Ablation: token_shuffling
Shuffling tokens within items should NOT change counting accuracy (if the algorithm is truly semantic-invariant). Large changes indicate semantic dependence.
- **Metric**: original_accuracy (higher is better)
- **Experiment**: token_shuffling

## Ablation: reasoning_effort
Higher reasoning effort (for models that support it) should not reduce the semantic gap. If anything, it may increase it.
- **Metric**: semantic_gap (lower is better)
- **Experiment**: reasoning_effort
