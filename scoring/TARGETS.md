# Evaluation Targets

All three experiments are scored on the hidden test (fresh lists; 30, 20, 10
and 10 per class in the four count ranges, 420 per experiment; every class x
range cell weighs the same) through the gym's own inference harness, with the
same metrics. The paper's claim is that counting accuracy
depends on the semantic class; an improvement must raise exact counting
without buying it with more semantic dependence.

## whatcounts_main (weight 0.5)

Counting under the paper's plain prompt.

- **Benefit:** `avg_accuracy` (higher; coefficient 1.0) and
  `worst_half_class_accuracy` (higher; 0.7), the mean accuracy of the three
  hardest classes.
- **Constraint:** `semantic_gap` (lower; 0.15), best minus worst class
  accuracy, taken towards its worst value when overall accuracy is below 0.05.
- **Protocol:** six classes, four count ranges, pipe-separated lists, exact
  count, greedy decoding, at most 256 new tokens.

## explicit_separator (weight 0.25)

The same lists with the prompt naming the pipe separator. Tests whether the
improvement holds when the list structure is spelled out.

- **Benefit:** `avg_accuracy`, `worst_half_class_accuracy`
- **Constraint:** `semantic_gap`

## xml_wrapping (weight 0.25)

The same lists with every item wrapped in `<item>...</item>` tags. Tests
whether the improvement holds when item boundaries are explicit.

- **Benefit:** `avg_accuracy`, `worst_half_class_accuracy`
- **Constraint:** `semantic_gap`

The reference (`qwen2.5-14b`) scores are in `scoring/scores_test.json` and
`scoring/scores_train.json`; the paper's frontier-model numbers in
`scoring/reference.json` are context on a different scale.
