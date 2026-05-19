# Design Notes

## Checked

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. They call `eval/train/score.py` and `eval/test/score.py` respectively and write to `scoring/scores_train.json` / `scoring/scores_test.json`.
- Checked for hardcoded method names. The scripts accept a responses directory and the scorers enumerate `responses_*.json` files rather than pinning one method.
- Checked for train/test cross-imports and paper-agreement metrics with grep. No cross-imports or paper-value deviation metrics were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both evaluation scripts. No shell syntax errors were reported.

## Changed

- Fixed a held-out leakage pattern: the visible train scorer previously contained a generic train/test parity selector, making the test half easy to infer. The train scorer now exposes only the visible train selector.
- Changed the split from a simple 50/50 complement to a 40% visible train slice and a disjoint 40% held-out test slice, with the remaining examples unused as a buffer. The test scorer excludes visible train examples and then applies its own held-out selector, so test is not just the obvious complement of train.
- Added robustness triangulation metrics to both slices:
  - `min_class_accuracy` catches methods that improve average accuracy by only solving easy semantic classes.
  - `range_accuracy_gap` catches methods that only work for particular list-length ranges.
- Updated `scoring/reference.json` metric definitions so every active metric has `higher_is_better`, `coefficient`, and `description`.
- Reoriented scoring toward genuine robust counting improvement: `avg_accuracy` is now the primary metric, while `semantic_gap` and `range_accuracy_gap` are lower-is-better constraints instead of rewards for larger fragility.
- Made scorer question loading tolerate extra metadata fields in future response files.

## Runtime Concerns For Next Iteration

- I did not run the Python scorers or produce scores, per the write-files-only instruction. The runner should verify that each response file still yields nonzero train/test counts after the 40/40/buffer split.
- The new `min_class_accuracy` metric can be high-variance when a response file has very few examples per semantic-class/range cell, especially for the older `MiniMax-M2.7` response file with 180 total questions. The metric is still useful as an anti-shortcut constraint, but runner results should watch for instability.
- `scoring/TARGETS.md` still describes `semantic_gap` as a benefit metric from the reproduction perspective. I did not edit it because this iteration's scope marked `TARGETS.md` off-limits; the active scoring schema now treats lower semantic gap as better for future improvement mode.
