"""Agent step for GPU variants: write method/responses from the variant's generations.

Usage: assemble.py WORK VARIANT_DIR MODEL_KEY
Questions not in the hidden test slice were not run (blank answers); they do
not enter the hidden test score.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rt_common as rt

work, vdir, key = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
rt.use_work(work)
for exp in rt.EXPERIMENTS:
    path = os.path.join(vdir, "gen", f"{exp}.jsonl")
    if not os.path.exists(path):
        print(f"no generations for {exp}; skipping")
        continue
    qs = rt.load_questions(exp)
    resp = [""] * len(qs)
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            resp[rec["i"]] = rec["response"]
    rt.write_responses(key, exp, qs, resp)
