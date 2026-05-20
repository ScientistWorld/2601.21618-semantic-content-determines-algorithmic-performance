# Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper calls `eval/train/score.py` and writes `scoring/scores_train.json`; the test wrapper calls `eval/test/score.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults. The wrappers pass a responses directory, and both scorers enumerate `responses_*.json` artifacts rather than pinning a fixed method name.
- Checked that evaluation remains attached to method outputs. Both slices read saved response JSON files and align them to `data/official_questions.json`; they do not import from `method/` or regenerate model answers inline.
- Checked for train/test cross-imports and paper-agreement metrics with grep. No `eval/train` to `eval/test` imports or paper-value deviation metrics were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both evaluation scripts. No shell syntax errors were reported.

## Changed

- Added `mean_capped_relative_error` to both train and held-out test scorers. It parses the same numeric answer used for exact accuracy, computes absolute error divided by the true count, caps each example at `1.0`, and averages over the slice.
- Added the same `mean_capped_relative_error` metric to all existing experiments in `scoring/reference.json` with `higher_is_better: false` and a negative coefficient. This triangulates exact-count accuracy with numeric closeness, making it harder to game visible binary accuracy while returning malformed or systematically approximate counts off-slice.
- Updated both evaluator wrappers to use `set -euo pipefail` and an explicit slice-specific output path variable while preserving the same command-line interface.

## Runtime Concerns For Next Iteration

- I did not run the Python scorers or produce scores, per the write-files-only instruction. The runner should verify that the new metric appears in both generated score files for every experiment/model entry.
- `eval/test/score.py` intentionally uses `scoring/scores_train.json` when present to score the same experiment/model entries on the held-out slice. If a stale train score file exists from a different responses directory, the test scorer can skip or fail entries; normal split evaluation should run train immediately before test.
- The paper markdown path provided in the prompt was not present on disk, so this pass used the repository's scoring docs and existing WhatCounts implementation to judge metric design.
