# Evaluation Targets

## whatcounts_main

This experiment measures whether counting performance depends on semantic class
when list format and count ranges are held fixed.

- **Benefit metric:** `semantic_gap` (higher supports the paper's empirical claim that current LLM counting is semantic-dependent)
- **Constraint metric:** `avg_accuracy` (the gap must be interpreted alongside non-trivial counting performance)
- **Protocol:** six semantic classes, four count ranges, pipe-separated official WhatCounts lists, exact-count binary correctness

Future scientist agents should aim for high average accuracy with a lower semantic gap when improving robustness, but this reproduction target records whether the paper's observed semantic dependence appears in an accessible local model.

## explicit_separator

This experiment measures whether explicitly naming the pipe separator changes
the semantic-dependence pattern under the same item lists and count ranges.

- **Benefit metric:** `semantic_gap` (records whether semantic dependence remains under an explicit separator prompt)
- **Constraint metric:** `avg_accuracy` (format clarification should be interpreted alongside exact-count correctness)
- **Protocol:** six semantic classes, four count ranges, official WhatCounts lists, pipe-separated items, exact-count binary correctness

## xml_wrapping

This experiment measures whether adding item boundary tags changes the
semantic-dependence pattern under the same item lists and count ranges.

- **Benefit metric:** `semantic_gap` (records whether semantic dependence remains with explicit item boundaries)
- **Constraint metric:** `avg_accuracy` (boundary markup should be interpreted alongside exact-count correctness)
- **Protocol:** six semantic classes, four count ranges, official WhatCounts lists, XML-style item tags, exact-count binary correctness
