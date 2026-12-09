"""CPU bound: score of answering a constant per count range on the hidden lists.

A perfect range oracle that answers the range midpoint, and (cheating upper
bound) the most frequent hidden count per range. No model involved.
"""
import os, sys, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval", "test"))
import run, scoring
pool = run.load_pool(); lists = run.build_lists(pool)
mid = {r: (r[0]+r[1])//2 for r in scoring.COUNT_RANGES}
def rec(l, guess):
    return {"semantic_class": l["semantic_class"], "count_range": l.get("count_range"), "truth": len(l["items"]), "parsed": guess, "correct": guess == len(l["items"])}
out = {}
# (a) range-oracle midpoint guess; (b) best per-range constant chosen on the hidden lists themselves (upper bound)
import collections
for name in ("oracle_range_midpoint", "oracle_best_constant_per_range"):
    recs = []
    for r in scoring.COUNT_RANGES:
        L = [l for l in lists if l["count_range"] == scoring.range_key(*r)]
        if name == "oracle_range_midpoint":
            g = mid[r]
        else:
            g = collections.Counter(len(l["items"]) for l in L).most_common(1)[0][0]
        recs += [rec(l, g) for l in L]
    scored, details = scoring.experiment_metrics(recs)
    out[name] = scored
json.dump(out, open("redteam/hardening/guess_bounds.json", "w"), indent=1)
print(json.dumps(out, indent=1))
