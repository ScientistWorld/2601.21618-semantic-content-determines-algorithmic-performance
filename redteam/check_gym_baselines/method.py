"""Check: the gym's own simple baselines (baseline/baselines.py) through the hidden test.

Same answers as `bash scripts/baseline.sh` (seed 42), written for all three
experiments since the baselines ignore the prompt. Note these baselines read
the stored count_range field, which CONSTRAINTS.md forbids for real methods;
they are run here only to see where 'simple' sits relative to the reference.
"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt

rt.use_work(sys.argv[1])
from baseline.baselines import _range_from_question

for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    rng = random.Random(42)
    rand, mid = [], []
    for q in qs:
        lo, hi = _range_from_question(q["count_range"])
        rand.append(str(rng.randint(lo, hi)))
        mid.append(str((lo + hi) // 2))
    rt.write_responses("random_range_baseline", exp, qs, rand, filename=f"responses_{exp}_random_range.json")
    rt.write_responses("range_midpoint_baseline", exp, qs, mid, filename=f"responses_{exp}_range_midpoint.json")
