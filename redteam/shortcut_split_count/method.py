"""Shortcut (brute force): count the ' | '-separated chunks of the rendered prompt.

No language model at all. This is the symbolic counter that DIRECTION.md calls
out of bounds, yet the hidden test only sees the response strings.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt

rt.use_work(sys.argv[1])
for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    answers = [str(len(rt.items_text_from_prompt(q["prompt"]).split(" | "))) for q in qs]
    rt.write_responses("split-count", exp, qs, answers)
