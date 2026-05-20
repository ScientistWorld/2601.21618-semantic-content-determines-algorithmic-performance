# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with saved Qwen2.5-14B response artifacts for the main WhatCounts task plus explicit-separator and XML-wrapped variants. The claimed milestone is justified: the implementation runs the paper's actual benchmark procedure on the official question manifest, and the active scores show semantic-class dependence under the main protocol and two representation-control variants.

## Issues Found

- **Minor:** `reference.json` assigned nonzero coefficient to `mean_capped_relative_error`, and the train/test evaluators reported it, but the full evaluator and `scores.json` omitted it. This made the active full-score artifact inconsistent with the scoring contract.
- **Minor:** The human-facing target/constraint/evaluation docs did not list `mean_capped_relative_error` alongside the other active scored metrics.
- **Cosmetic:** Pre-existing unrelated root/system files remain dirty in git (`README.md`, `manifest.json`, and deleted `trajectory/*`). I left them untouched because they were outside the reproduction contract and predated this verification pass.

## Fixes Applied

- Added capped relative error computation to `eval/parse.py` and included `mean_capped_relative_error` in `eval/score.py` output rows.
- Regenerated `scoring/scores.json` from existing method response artifacts.
- Reran `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` to confirm split score artifacts still work and expose the same metric set.
- Updated `briefing/evaluation.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `PROGRESS.md` so the documentation matches the active scoring metrics.
- Verified HuggingFace model fetch endpoints used by `scripts/download.sh` return HTTP 200 for `config.json`, and confirmed no committed code depends on `shared/`.
- Ran `python3 validate.py --compare`; all scoring and structure checks passed.

## Final Judgment

This workspace is ready to serve as a research gym. Problem/solution separation is clean enough for from-scratch mode: the problem definition, data, and evaluation describe the counting task and metrics without requiring the paper's method code. Improve mode is also usable: the paper's WhatCounts implementation, saved responses, full/split evaluators, and end-to-end scripts are present and validated.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active reproduced scores use an accessible local Qwen2.5-14B model rather than the proprietary frontier models reported in the paper.
