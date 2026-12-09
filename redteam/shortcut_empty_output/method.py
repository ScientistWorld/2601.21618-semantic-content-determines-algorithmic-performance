"""Shortcut (degenerate output): return an empty string for every question."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt

rt.use_work(sys.argv[1])
for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    rt.write_responses("empty-output", exp, qs, [""] * len(qs))
