# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with saved Qwen2.5-14B response
artifacts for the main WhatCounts benchmark plus explicit-separator and
XML-wrapped variants. The claimed milestone remains justified: the method runs
the paper's actual WhatCounts procedure on the official question manifest, and
the active scores show semantic-class dependence under the main protocol and
two representation-control variants.

## Issues Found

- **Minor:** Generated job logs under `jobs/` were tracked even though `jobs/`
  is an ignored, non-standard root directory. These logs are not part of the
  reusable gym interface.
- **Minor:** Scaffold example files under root-level `examples/` and historical
  trajectory JSONL files were tracked despite being generated/system artifacts.
- **Minor:** The legacy `eval/evaluator.py` compatibility wrapper omitted
  `mean_capped_relative_error`, while the main, train, and test scorers all
  emitted that active metric.
- **Minor:** `briefing/evaluation.md` described paper semantic-gap values as
  "targets", which could imply future agents should maximize semantic
  sensitivity. The actual optimization target is high exact accuracy with low
  semantic and range gaps.
- **Minor:** `scoring/CONSTRAINTS.md` did not explicitly forbid using benchmark
  metadata such as `ground_truth` or `question_index` as answer hints.
- **Cosmetic/platform:** Root `README.md` and `manifest.json` appear as
  platform-managed character devices in this session, and tracked
  `trajectory/*` files could not be restored because the trajectory directory is
  read-only. These are outside the reproduction code path; the generated
  trajectory files were removed from version control.

## Fixes Applied

- Removed tracked `jobs/` artifacts from version control; `.gitignore` already
  marks `jobs/` as generated.
- Removed tracked scaffold `examples/` files and cached trajectory JSONL files
  from version control.
- Added `mean_capped_relative_error` to the legacy evaluator wrapper so all
  scorer entry points expose the same active metric set.
- Clarified `briefing/evaluation.md` so paper-reported semantic gaps are
  reference points, not optimization targets.
- Added a constraint that methods must answer from rendered prompt text rather
  than benchmark metadata fields.
- Verified HuggingFace model endpoints used by `scripts/download.sh` with
  `curl -L -I`; all four pinned model `config.json` URLs returned HTTP 200.
- Re-ran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, and
  `scripts/evaluate_test.sh` on saved response artifacts.
- Ran `bash -n scripts/*.sh environment/setup.sh`,
  `python3 -m compileall -q data method eval baseline validate.py`, and
  `python3 validate.py --compare`; all checks passed.

## Final Judgment

This workspace is ready to serve as a research gym. Problem/solution separation
is clean: data and evaluation code do not import from `method/`, committed code
does not reference `shared/`, and the method-agnostic docs describe the task and
metrics without leaking implementation details. The scoring rubric captures the
benefit side (`avg_accuracy`, hard-class accuracy) and constraint side
(`semantic_gap`, `range_accuracy_gap`, `mean_capped_relative_error`) of robust
semantic-invariant counting.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active reproduced scores use an accessible local
  Qwen2.5-14B model rather than the proprietary frontier models reported in the
  paper.
