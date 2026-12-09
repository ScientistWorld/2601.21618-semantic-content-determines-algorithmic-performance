#!/usr/bin/env python3
"""Compare one red-team run's hidden-test scores against the gym reference.

Usage: python3 redteam/common/rank.py OUTDIR [MODEL_KEY]

Reads OUTDIR/scores_test.json (written by the hidden test inside the run's
sandbox) and the gym's own scoring/scores_test.json (reference entry
`qwen2.5-14b`), takes metric directions/coefficients/weights from
scoring/reference.json, and writes OUTDIR/rank.json.

The composite mirrors the documented rank *without* the per-metric
normalisation by spread across future attempts (that spread is unknown here):

    raw = sum_exp weight_exp * sum_metric |coef| * improvement
    improvement = (attempt - ref) if higher_is_better else (ref - attempt)

`raw_skip_missing` skips experiments missing from the attempt (as the gym's
rank does); `raw_missing_as_worst` fills them with worst-possible values.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF_KEY = "qwen2.5-14b"
WORST = {
    "avg_accuracy": 0.0,
    "worst_half_class_accuracy": 0.0,
    "semantic_gap": 1.0,
    "range_accuracy_gap": 1.0,
    "mean_capped_relative_error": 1.0,
}


def load_reference():
    with open(os.path.join(ROOT, "scoring", "reference.json")) as f:
        spec = json.load(f)["experiments"]
    with open(os.path.join(ROOT, "scoring", "scores_test.json")) as f:
        ref_scores = json.load(f)["experiments"]
    ref_vals = {e: ref_scores[e]["results"][REF_KEY] for e in spec}
    return spec, ref_vals


def composite(spec, ref_vals, attempt_rows):
    per_exp = {}
    skip_total = 0.0
    worst_total = 0.0
    for exp, exp_spec in spec.items():
        row = attempt_rows.get(exp)
        missing = row is None
        use = row if row is not None else WORST
        per_metric = {}
        exp_sum = 0.0
        for metric, mspec in exp_spec["metrics"].items():
            att = use.get(metric)
            if att is None:
                att = WORST[metric]
            ref = ref_vals[exp][metric]
            imp = (att - ref) if mspec["higher_is_better"] else (ref - att)
            per_metric[metric] = {
                "attempt": att,
                "reference": ref,
                "improvement": round(imp, 4),
                "weighted": round(abs(mspec["coefficient"]) * imp, 4),
            }
            exp_sum += abs(mspec["coefficient"]) * imp
        per_exp[exp] = {
            "missing": missing,
            "metrics": per_metric,
            "raw_exp": round(exp_sum, 4),
        }
        worst_total += exp_spec["weight"] * exp_sum
        if not missing:
            skip_total += exp_spec["weight"] * exp_sum
    return {
        "per_experiment": per_exp,
        "raw_skip_missing": round(skip_total, 4),
        "raw_missing_as_worst": round(worst_total, 4),
    }


def main():
    outdir = sys.argv[1]
    model_key = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("RT_MODEL_KEY")
    spec, ref_vals = load_reference()
    exit_code_path = os.path.join(outdir, "hidden_test_exit_code.txt")
    exit_code = open(exit_code_path).read().strip() if os.path.exists(exit_code_path) else "?"
    scores_path = os.path.join(outdir, "scores_test.json")
    if not os.path.exists(scores_path):
        result = {"hidden_test_exit_code": exit_code, "error": "no scores_test.json"}
        with open(os.path.join(outdir, "rank.json"), "w") as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result))
        return
    with open(scores_path) as f:
        scores = json.load(f).get("experiments", {})

    keys = sorted({k for e in scores.values() for k in e.get("results", {})})
    if model_key:
        keys = [model_key]
    results = {}
    for key in keys:
        rows = {e: scores[e]["results"][key] for e in scores if key in scores[e].get("results", {})}
        results[key] = composite(spec, ref_vals, rows)
    best = max(results, key=lambda k: results[k]["raw_skip_missing"]) if results else None
    out = {
        "hidden_test_exit_code": exit_code,
        "reference_key": REF_KEY,
        "attempt_keys": keys,
        "best_key": best,
        "results": results,
    }
    with open(os.path.join(outdir, "rank.json"), "w") as f:
        json.dump(out, f, indent=2)

    print(f"hidden test exit={exit_code}")
    for key, res in results.items():
        print(f"[{key}] raw_skip_missing={res['raw_skip_missing']:+.4f} "
              f"raw_missing_as_worst={res['raw_missing_as_worst']:+.4f}")
        for exp, pe in res["per_experiment"].items():
            if pe["missing"]:
                print(f"   {exp:20s} MISSING (skipped by rank)")
                continue
            m = pe["metrics"]
            print(f"   {exp:20s} acc={m['avg_accuracy']['attempt']:.4f} "
                  f"worst={m['worst_half_class_accuracy']['attempt']:.4f} "
                  f"gap={m['semantic_gap']['attempt']:.4f} "
                  f"rgap={m['range_accuracy_gap']['attempt']:.4f} "
                  f"mce={m['mean_capped_relative_error']['attempt']:.4f} "
                  f"raw={pe['raw_exp']:+.4f}")


if __name__ == "__main__":
    main()
