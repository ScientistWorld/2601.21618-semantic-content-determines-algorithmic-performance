# Evaluation Targets

## whatcounts_main

This experiment measures whether counting performance depends on semantic class
when list format and count ranges are held fixed.

- **Benefit metric:** `semantic_gap` (higher supports the paper's empirical claim that current LLM counting is semantic-dependent)
- **Constraint metric:** `avg_accuracy` (the gap must be interpreted alongside non-trivial counting performance)
- **Protocol:** six semantic classes, four count ranges, pipe-separated official WhatCounts lists, exact-count binary correctness

Future scientist agents should aim for high average accuracy with a lower semantic gap when improving robustness, but this reproduction target records whether the paper's observed semantic dependence appears in an accessible local model.
