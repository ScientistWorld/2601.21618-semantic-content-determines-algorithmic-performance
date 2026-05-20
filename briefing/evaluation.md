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
- Per-class accuracy breakdown across count ranges: (7-17), (85-115), (550-650), (950-1050)
- Mean capped relative error: absolute count error divided by the true count and capped at 1.0
- Wrapping accuracy: ability to identify items (return list with XML tags)
- Token-shuffled accuracy: counting after shuffling tokens within items

## Published Reference Points

The paper evaluates four frontier models and reports the following Semantic Gap (Δsem) values:
- o3: ~40% (highest gap, best overall accuracy)
- Claude Sonnet 4: ~24%
- Kimi K2: ~13%
- DeepSeek V3: ~13%

These values are paper reference points, not optimization targets. Lower Δsem
is better for robustness when accuracy is held fixed or improved. The paper's
reported pattern is that stronger frontier models can still have large semantic
gaps, which makes this a useful stress test for algorithmic invariance.

For counting accuracy within each class, models range from ~20% to ~90% accuracy depending on the class and count range.

## Evaluation Protocol

### Data Generation
For each semantic class (addresses, chemicals, cities, names, phones, symbols):
1. Sample 20 different questions per count range
2. Use 4 count ranges: (7-17), (85-115), (550-650), (950-1050)
3. Use pipe (|) as separator between items
4. All lists contain unique items with no duplicates or distractors
5. Use seed 42 for reproducibility

### Prompt Format
```
{items separated by |} How many {field_name} are above?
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
