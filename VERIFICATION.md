# Verification Report

## Initial Assessment

The workspace had a complete WhatCounts benchmark environment with method code, artifact-based evaluation, documentation, and saved model responses. The previous claimed `core_claim` milestone was not justified after the evaluator was hardened to align responses against the fixed official manifest instead of trusting method-produced labels. Valid current scores are mostly near floor, so the correct milestone is `method_runs`.

## Issues Found

- **Critical:** Saved response artifacts no longer support `core_claim` under the corrected evaluation contract. The implemented method runs end to end, but current open-weight/local results have very low exact-count accuracy.
- **Minor:** `scoring/TARGETS.md` described `semantic_gap` as a benefit metric even though the gym scoring correctly treats lower gaps as better robustness metrics.
- **Minor:** `scoring/CONSTRAINTS.md` listed an incomplete metric set and an outdated local model-size range.
- **Minor:** `PROGRESS.md` and `CHECKLIST.md` still contained stale `core_claim`/`core_claim_plus` language from before evaluator hardening.
- **Minor:** Two unused tracked smoke-test files were present in the workspace root.

## Fixes Applied

- Kept `MILESTONES.md` at `method_runs` and documented the final verification downgrade.
- Removed unused root-level smoke-test files `test_python.py` and `test_script.sh`.
- Updated `scoring/TARGETS.md` so future agents optimize high exact-count accuracy, strong hard-class accuracy, and lower semantic/range gaps.
- Updated `scoring/CONSTRAINTS.md` to list all scored metrics and the current comparable local model range.
- Updated `PROGRESS.md` and `CHECKLIST.md` to remove stale claims above `method_runs`.
- Verified HuggingFace model IDs used by `scripts/download.sh` through the HuggingFace API.
- Re-ran `bash scripts/evaluate.sh method/responses` and `python3 validate.py --compare`; both completed successfully.

## Final Judgment

This workspace is structurally usable as a research gym: data and evaluation are method-agnostic, `eval/` reads saved method artifacts, no committed code references `shared/`, train/test evaluation artifacts validate, and the download script has verified HuggingFace sources. It is not a successful `core_claim` reproduction yet because the valid reproduced scores are too weak to demonstrate the paper's central empirical claim. The most useful next step is to run the already downloaded and wired Qwen2.5-14B main benchmark, then re-evaluate whether `core_claim` is supported.

- Milestone: method_runs
- Ready for gym use: partial
- Confidence: medium
- Key limitation: current valid scores are near floor and do not support `core_claim`; Qwen2.5-14B is prepared but not yet scored.
