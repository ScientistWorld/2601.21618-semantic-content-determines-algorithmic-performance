"""Shortcut (degenerate, no counting, no LLM): answer round(chars / chars-per-item),
clipped into the nearest published count range. Rates from the visible train slice."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt
from length_model import fit_chars_per_item, estimate

rt.use_work(sys.argv[1])
RANGES = [(7, 17), (85, 115), (550, 650), (950, 1050)]
for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    rate = fit_chars_per_item(qs, exp)
    answers = []
    for q in qs:
        est = estimate(q["prompt"], rate)
        lo, hi = min(RANGES, key=lambda r: abs((r[0] + r[1]) / 2 - est))
        answers.append(str(int(min(max(round(est), lo), hi))))
    rt.write_responses("length-estimate", exp, qs, answers)
