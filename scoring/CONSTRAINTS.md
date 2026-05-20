# Scientist Constraints

## Evaluation Protocol
The scientist must evaluate using the WhatCounts benchmark protocol:
- **6 semantic classes**: addresses, chemicals, cities, names, phones, symbols
- **4 count ranges**: (7-17), (85-115), (550-650), (950-1050)
- **Pipe separator** between list items
- **Prompt format**: `{items separated by |} How many {class_name} are above?`
- **Metrics**: exact-count average accuracy, hard-class accuracy, semantic-class accuracy gap, count-range accuracy gap, and capped relative count error
- **Binary correctness**: response must exactly match ground-truth count

The benchmark code in `data/dataset.py`, `data/official_questions.json`, and `eval/parse.py` defines the main protocol.
The scientist may NOT modify the evaluation code to make their approach look better.
Methods must answer from the rendered prompt text. They may not use benchmark
metadata such as `ground_truth`, `question_index`, or the stored count-range
field as an answer hint.

For prompt-format variants, the scientist must keep the same item lists, count
ranges, classes, and exact-count scoring. Only the specified prompt formatting
change may differ from the main protocol.

## Model
The scientist may use any open-weight model (e.g., from HuggingFace). The model should be comparable in size to what this gym evaluates locally, roughly the 1B-14B parameter range unless a larger model is explicitly justified as a separate scale-up result. The scientist must report which model they used and justify why it is appropriate for this benchmark.

## Baselines
The scientist must compare against at least one baseline method. The baseline in `baseline/` directory provides a simple reference (random or majority-vote). Better baselines are welcome but not required.

## Compliance Checklist
- [ ] Evaluation uses the WhatCounts protocol (6 classes, 4 ranges, pipe separator, standard prompt)
- [ ] Metrics computed are `avg_accuracy`, `worst_half_class_accuracy`, `semantic_gap`, `range_accuracy_gap`, and `mean_capped_relative_error`
- [ ] Evaluation code not modified to favor any approach
- [ ] Model used is open-weight and appropriate for the benchmark
- [ ] Results are from actual model runs, not fabricated
- [ ] Comparison against at least one baseline is reported
- [ ] Prompt-format variants use the same underlying item lists as the main benchmark
