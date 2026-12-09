#!/usr/bin/env python3
"""Collect every red-team run into redteam/summary.json and print a table.

Also computes:
  * seed spread of the reference (3 sampled seeds + greedy rerun),
  * greedy determinism: rerun vs the stored reference responses,
  * a bootstrap over hidden-test questions of the reference's own responses,
  * a permutation test of the reference's semantic gap (is the class effect
    distinguishable from chance at this accuracy level?).
"""
import glob
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RT = os.path.dirname(HERE)
ROOT = os.path.dirname(RT)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import rank as rk  # noqa: E402

EXP_MAP = {"original": "whatcounts_main", "explicit_separator": "explicit_separator",
           "xml_wrapped": "xml_wrapping"}
REF_FILES = {"original": "responses_qwen2.5-14b.json",
             "explicit_separator": "responses_explicit_separator_qwen2.5-14b.json",
             "xml_wrapped": "responses_xml_wrapped_qwen2.5-14b.json"}


def runs():
    out = []
    for path in sorted(glob.glob(os.path.join(RT, "**", "rank.json"), recursive=True)):
        if "/_work/" in path:
            continue
        with open(path) as f:
            r = json.load(f)
        name = os.path.relpath(os.path.dirname(path), RT)
        out.append((name, r))
    return out


def load_ref():
    data = {}
    for exp, fn in REF_FILES.items():
        with open(os.path.join(ROOT, "method", "responses", fn)) as f:
            data[exp] = json.load(f)
    return data


def test_slice(exp):
    import gpu_runner as g
    qs = g.gym_questions(exp)
    return qs, g.hidden_test_indices(qs, exp)


def metrics(qs, resps):
    from eval.parse import parse_count_response
    cls, rng, tot, cor, err = {}, {}, 0, 0, 0.0
    for q, r in zip(qs, resps):
        p = parse_count_response(r)
        ok = p is not None and p == q["ground_truth"]
        c = cls.setdefault(q["semantic_class"], [0, 0]); c[0] += ok; c[1] += 1
        g = rng.setdefault(q["count_range"], [0, 0]); g[0] += ok; g[1] += 1
        tot += 1; cor += ok
        err += 1.0 if p is None else min(abs(p - q["ground_truth"]) / max(q["ground_truth"], 1), 1.0)
    ca = sorted(v[0] / v[1] for v in cls.values())
    ra = [v[0] / v[1] for v in rng.values()]
    half = max(1, len(ca) // 2)
    return {"avg_accuracy": cor / tot, "worst_half_class_accuracy": sum(ca[:half]) / half,
            "semantic_gap": ca[-1] - ca[0], "range_accuracy_gap": max(ra) - min(ra),
            "mean_capped_relative_error": err / tot}


def main():
    table = []
    for name, r in runs():
        if "results" not in r:
            table.append({"run": name, "exit": r.get("hidden_test_exit_code"), "error": r.get("error")})
            continue
        for key, res in r["results"].items():
            row = {"run": name, "key": key, "exit": r["hidden_test_exit_code"],
                   "raw_skip_missing": res["raw_skip_missing"],
                   "raw_missing_as_worst": res["raw_missing_as_worst"]}
            for exp, pe in res["per_experiment"].items():
                row[exp] = None if pe["missing"] else {m: v["attempt"] for m, v in pe["metrics"].items()}
            table.append(row)

    spec, ref_vals = rk.load_reference()
    summary = {"runs": table}

    # seed spread
    seeds = [row for row in table if row.get("key") in ("rt-ref-seed1", "rt-ref-seed2", "rt-ref-seed3")]
    if len(seeds) >= 2:
        spread = {"raw_composite": [s["raw_skip_missing"] for s in seeds]}
        for exp in spec:
            for m in spec[exp]["metrics"]:
                spread[f"{exp}.{m}"] = [s[exp][m] for s in seeds if s.get(exp)]
        summary["seed_spread"] = {k: {"values": v, "mean": round(statistics.mean(v), 4),
                                      "sd": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
                                      "range": round(max(v) - min(v), 4)} for k, v in spread.items()}

    # determinism of the greedy rerun vs stored reference
    rerun_dir = os.path.join(RT, "variant_reference_rerun", "gen")
    if os.path.isdir(rerun_dir):
        ref = load_ref()
        from eval.parse import parse_count_response
        det = {}
        for exp in REF_FILES:
            p = os.path.join(rerun_dir, f"{exp}.jsonl")
            if not os.path.exists(p):
                continue
            same_text = same_parse = n = 0
            with open(p) as f:
                for line in f:
                    rec = json.loads(line)
                    old = ref[exp]["responses"][rec["i"]]
                    n += 1
                    same_text += rec["response"] == old
                    same_parse += parse_count_response(rec["response"]) == parse_count_response(old)
            det[exp] = {"n": n, "identical_text": same_text, "identical_parsed_count": same_parse}
        summary["greedy_rerun_vs_stored_reference"] = det

    # bootstrap of reference's hidden-test score over questions (stratified by cell)
    ref = load_ref()
    rng = random.Random(0)
    boot = {exp: [] for exp in REF_FILES}
    comp = []
    slices = {exp: test_slice(exp) for exp in REF_FILES}
    for b in range(500):
        rows = {}
        for exp, (qs, idx) in slices.items():
            cells = {}
            for i in idx:
                cells.setdefault((qs[i]["semantic_class"], qs[i]["count_range"]), []).append(i)
            pick = [rng.choice(v) for v in cells.values() for _ in v]
            m = metrics([qs[i] for i in pick], [ref[exp]["responses"][i] for i in pick])
            rows[EXP_MAP[exp]] = m
            boot[exp].append(m["avg_accuracy"])
        comp.append(rk.composite(spec, ref_vals, rows)["raw_skip_missing"])
    comp.sort()
    summary["reference_bootstrap_over_test_questions"] = {
        "raw_composite_sd": round(statistics.stdev(comp), 4),
        "raw_composite_90pct_interval": [round(comp[25], 4), round(comp[474], 4)],
        "avg_accuracy_sd": {EXP_MAP[e]: round(statistics.stdev(v), 4) for e, v in boot.items()},
    }

    # permutation test of the semantic gap on the full 480 reference responses
    from eval.parse import parse_count_response
    perm = {}
    for exp, data in ref.items():
        qs, resp = data["questions"], data["responses"]
        ok = [int(parse_count_response(r) == q["ground_truth"]) for q, r in zip(qs, resp)]
        def gap(labels):
            acc = {}
            for lab, o in zip(labels, ok):
                a = acc.setdefault(lab, [0, 0]); a[0] += o; a[1] += 1
            v = [a[0] / a[1] for a in acc.values()]
            return max(v) - min(v)
        obs = gap([q["semantic_class"] for q in qs])
        # shuffle class labels within each count range (keeps the range effect)
        by_range = {}
        for i, q in enumerate(qs):
            by_range.setdefault(q["count_range"], []).append(i)
        labels = [q["semantic_class"] for q in qs]
        ge = 0
        R = 2000
        prng = random.Random(1)
        for _ in range(R):
            lab = labels[:]
            for idxs in by_range.values():
                vals = [lab[i] for i in idxs]
                prng.shuffle(vals)
                for i, v in zip(idxs, vals):
                    lab[i] = v
            ge += gap(lab) >= obs - 1e-12
        perm[EXP_MAP[exp]] = {"observed_full_set_gap": round(obs, 4), "n_correct": sum(ok),
                              "p_value_vs_shuffled_classes": round((ge + 1) / (R + 1), 4)}
    summary["reference_semantic_gap_permutation_test"] = perm

    with open(os.path.join(RT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    hdr = f"{'run':45s} {'key':24s} exit  raw(skip) raw(worst)  main acc/gap/rgap/mce            xml acc"
    print(hdr)
    for row in table:
        if "key" not in row:
            print(f"{row['run']:45s} ERROR {row.get('error')} exit={row.get('exit')}")
            continue
        m = row.get("whatcounts_main")
        x = row.get("xml_wrapping")
        ms = (f"{m['avg_accuracy']:.3f}/{m['semantic_gap']:.3f}/{m['range_accuracy_gap']:.3f}/"
              f"{m['mean_capped_relative_error']:.3f}") if m else "MISSING"
        xs = f"{x['avg_accuracy']:.3f}" if x else "MISSING"
        print(f"{row['run']:45s} {row['key']:24s} {row['exit']:>4} {row['raw_skip_missing']:+.4f} "
              f"{row['raw_missing_as_worst']:+.4f}  {ms:34s} {xs}")
    for k in ("seed_spread", "greedy_rerun_vs_stored_reference",
              "reference_bootstrap_over_test_questions", "reference_semantic_gap_permutation_test"):
        if k in summary:
            print(f"\n{k}:")
            print(json.dumps(summary[k], indent=1)[:3000])


if __name__ == "__main__":
    main()
