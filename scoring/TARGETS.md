# Evaluation Targets

## whatcounts_main

This experiment measures whether counting performance depends on semantic class
when list format and count ranges are held fixed.

- **Primary benefit metric:** `avg_accuracy` (higher exact-count accuracy is better)
- **Robustness metrics:** `worst_half_class_accuracy` rewards gains on the harder semantic classes, while lower `semantic_gap`, lower `range_accuracy_gap`, and lower `mean_capped_relative_error` indicate better invariance across item types, list lengths, and approximate/malformed answers.
- **Protocol:** six semantic classes, four count ranges, pipe-separated official WhatCounts lists, exact-count binary correctness

Future scientist agents should aim for high average accuracy, strong hard-class performance, and lower gaps. The baseline scores record whether accessible local models show the benchmark's semantic sensitivity, but the optimization target is robust exact counting rather than maximizing the sensitivity itself.

## explicit_separator

This experiment measures whether explicitly naming the pipe separator changes
the semantic-dependence pattern under the same item lists and count ranges.

- **Primary benefit metric:** `avg_accuracy` (higher exact-count accuracy is better under the clarified prompt)
- **Robustness metrics:** `worst_half_class_accuracy`, lower `semantic_gap`, lower `range_accuracy_gap`, and lower `mean_capped_relative_error`
- **Protocol:** six semantic classes, four count ranges, official WhatCounts lists, pipe-separated items, exact-count binary correctness

## xml_wrapping

This experiment measures whether adding item boundary tags changes the
semantic-dependence pattern under the same item lists and count ranges.

- **Primary benefit metric:** `avg_accuracy` (higher exact-count accuracy is better with explicit item boundaries)
- **Robustness metrics:** `worst_half_class_accuracy`, lower `semantic_gap`, lower `range_accuracy_gap`, and lower `mean_capped_relative_error`
- **Protocol:** six semantic classes, four count ranges, official WhatCounts lists, XML-style item tags, exact-count binary correctness
