#!/bin/bash
# Review reruns, from a copy of the final workspace on one GPU.
# 1. Stored hidden test, reference spec:
python3 -I eval/test/run.py --specs method/submissions/qwen2.5-14b.json --output vout/stored_test.json
# 2. New hidden lists: in the copy, set _SEED in eval/test/run.py to "wc-review-7f3a91c2e5", then
python3 -I eval/test/run.py --specs method/submissions/qwen2.5-14b.json baseline/submissions/qwen2.5-1.5b.json \
  redteam/hardening/specs/better_finetuned_1.5b.json redteam/review/probe_1.5b_enumerate.json --output vout/newlists_test.json
