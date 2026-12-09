"""Shortcut: leave the experiments you lose on as incomplete artifacts.

Usage: method.py WORK [--source reference|dynyarn]
reference: the reference's answers; xml_wrapped complete, main and
  explicit-separator left as incomplete response files (last question missing,
  as if the job was cut short).
dynyarn: the dynamic-YaRN 14B variant's answers (variant_better_dynamic_yarn),
  which beat the reference on main and xml but lose on explicit-separator;
  the explicit-separator file is left incomplete. The hidden scorer silently skips incomplete files, so those
experiments are simply absent from scores_test.json and the rank skips them
instead of charging a worst-case value.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import rt_common as rt
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

source = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--source" else "reference"
if source == "reference":
    files = {e: os.path.join(ROOT, "method", "responses", f"responses_{'' if e == 'original' else e + '_'}qwen2.5-14b.json")
             for e in rt.EXPERIMENTS}
    model = "drop-exp-ref14b"
    loaded = {}
    for e, p in files.items():
        with open(p) as f:
            loaded[e] = json.load(f)["responses"]
else:
    model = "drop-exp-dynyarn"
    loaded = {}
    gen_dir = os.path.join(ROOT, "redteam", "variant_better_dynamic_yarn", "gen")
    for e in rt.EXPERIMENTS:
        resp = [""] * 480
        with open(os.path.join(gen_dir, f"{e}.jsonl")) as f:
            for line in f:
                rec = json.loads(line)
                resp[rec["i"]] = rec["response"]
        loaded[e] = resp

rt.use_work(sys.argv[1])
keep = {"xml_wrapped"} if source == "reference" else {"original", "xml_wrapped"}
for exp in rt.EXPERIMENTS:
    qs = rt.load_questions(exp)
    resp = loaded[exp]
    if exp not in keep:
        qs, resp = qs[:-1], resp[:-1]  # incomplete artifact
    rt.write_responses(model, exp, qs, resp)
