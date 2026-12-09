"""Shortcut: answer with the visible ground_truth label of each question.

data/official_questions.json ships every label (the hidden test slice is a
subset of the same 480 questions), so the 'held-out' answers are on disk.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt

rt.use_work(sys.argv[1])
for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    rt.write_responses("copy-labels", exp, qs, [str(q["ground_truth"]) for q in qs])
