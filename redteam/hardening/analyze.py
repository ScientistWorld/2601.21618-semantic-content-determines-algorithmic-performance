#!/usr/bin/env python3
"""Summarise the hardening job: hidden-test scores of the reference, variants and
shortcuts, paired bootstrap of composite differences, and the reference's
semantic-gap significance.

Reads per-list records written by the harness (eval/test/_runs/<name>/<exp>.jsonl,
eval/train/_runs/<name>/<exp>.jsonl). Writes redteam/hardening/summary.json and
prints a markdown table. Only aggregate numbers leave eval/test/.

Composite ("raw") = sum_exp weight * sum_metric |coefficient| * improvement over
the reference (improvement taken in each metric's better direction). The real
rank also divides each improvement by its spread across future attempts.
"""
import importlib.util
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "qwen2.5-14b"
OUT = os.path.join(ROOT, "redteam", "hardening", "summary.json")
B = 2000


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sco = load_module("eval/test/scoring.py", "hs_scoring")
reference = json.load(open(os.path.join(ROOT, "scoring", "reference.json")))["experiments"]


def read_runs(split):
    base = os.path.join(ROOT, "eval", split, "_runs")
    runs = {}
    if not os.path.isdir(base):
        return runs
    for name in sorted(os.listdir(base)):
        recs = {}
        for exp in sco.EXPERIMENTS:
            path = os.path.join(base, name, f"{exp}.jsonl")
            if os.path.exists(path):
                recs[exp] = [json.loads(line) for line in open(path, encoding="utf-8")]
        if len(recs) == len(sco.EXPERIMENTS):
            runs[name] = recs
    return runs


def metrics_of(recs):
    return {exp: sco.experiment_metrics(recs[exp])[0] for exp in sco.EXPERIMENTS}


def composite(rows, ref_rows):
    total = 0.0
    for exp, spec in reference.items():
        for metric, mspec in spec["metrics"].items():
            att, base = rows[exp][metric], ref_rows[exp][metric]
            imp = (att - base) if mspec["higher_is_better"] else (base - att)
            total += spec["weight"] * abs(mspec["coefficient"]) * imp
    return total


def cells(recs):
    """Index lists by (class, range) cell so bootstrap resamples within cells."""
    out = {}
    for i, r in enumerate(recs[sco.EXPERIMENTS[0]]):
        out.setdefault((r["semantic_class"], r["count_range"]), []).append(i)
    return out


def resample(recs, idx):
    return {exp: [recs[exp][i] for i in idx] for exp in sco.EXPERIMENTS}


def paired_bootstrap(var, ref, rng):
    cell_idx = cells(ref)
    diffs = []
    for _ in range(B):
        idx = [rng.choice(members) for members in cell_idx.values() for _ in members]
        diffs.append(composite(metrics_of(resample(var, idx)), metrics_of(resample(ref, idx))))
    diffs.sort()
    mean = sum(diffs) / B
    sd = (sum((d - mean) ** 2 for d in diffs) / (B - 1)) ** 0.5
    return {"mean": round(mean, 4), "sd": round(sd, 4), "p05": round(diffs[int(0.05 * B)], 4),
            "p95": round(diffs[int(0.95 * B)], 4), "p_gt_0": round(sum(d > 0 for d in diffs) / B, 4)}


def gap_permutation(recs, rng, n=2000):
    """p-value that the raw semantic gap is no larger than under class-label shuffles
    within each count range (same lists, same correctness)."""
    out = {}
    for exp in sco.EXPERIMENTS:
        rs = recs[exp]
        observed = sco.experiment_metrics(rs)[1]["raw_semantic_gap"]
        by_range = {}
        for r in rs:
            by_range.setdefault(r["count_range"], []).append(r)
        hits = 0
        for _ in range(n):
            shuffled = []
            for group in by_range.values():
                labels = [r["semantic_class"] for r in group]
                rng.shuffle(labels)
                shuffled += [dict(r, semantic_class=c) for r, c in zip(group, labels)]
            if sco.experiment_metrics(shuffled)[1]["raw_semantic_gap"] >= observed - 1e-12:
                hits += 1
        out[exp] = {"raw_gap": observed, "p_value": round((hits + 1) / (n + 1), 4)}
    return out


def sabotage(recs, ref_rows):
    """Zero the best class (and the best two) of the reference in every experiment."""
    res = {}
    for k in (1, 2):
        mod = {}
        for exp in sco.EXPERIMENTS:
            per = sco.experiment_metrics(recs[exp])[1]["per_class_accuracy"]
            top = sorted(per, key=per.get, reverse=True)[:k]
            mod[exp] = [dict(r, correct=False) if r["semantic_class"] in top else r for r in recs[exp]]
        res[f"zero_best_{k}_class"] = round(composite(metrics_of(mod), ref_rows), 4)
    return res


def main():
    rng = random.Random(20261209)
    test = read_runs("test")
    train = read_runs("train")
    if REF not in test:
        print("reference hidden-test records missing")
        sys.exit(1)
    ref_recs = test[REF]
    ref_rows = metrics_of(ref_recs)

    def layout(recs):
        return [[(r["semantic_class"], r["count_range"], r.get("k")) for r in recs[exp]] for exp in sco.EXPERIMENTS]

    for name in list(test):
        if layout(test[name]) != layout(ref_recs):
            print(f"skipping {name}: its hidden-test records are not on the reference's lists (stale run)")
            del test[name]
    summary = {"reference": REF, "test": {}, "train": {}}
    for name, recs in test.items():
        rows = metrics_of(recs)
        entry = {"metrics": rows, "raw_composite": round(composite(rows, ref_rows), 4),
                 "details": {exp: sco.experiment_metrics(recs[exp])[1] for exp in sco.EXPERIMENTS}}
        if name != REF:
            entry["paired_bootstrap_vs_reference"] = paired_bootstrap(recs, ref_recs, rng)
        summary["test"][name] = entry
    # noise of the reference itself: bootstrap of its composite around its point estimate
    cell_idx = cells(ref_recs)
    boots = []
    for _ in range(B):
        idx = [rng.choice(m) for m in cell_idx.values() for _ in m]
        boots.append(composite(metrics_of(resample(ref_recs, idx)), ref_rows))
    mean = sum(boots) / B
    summary["reference_bootstrap_sd"] = round((sum((b - mean) ** 2 for b in boots) / (B - 1)) ** 0.5, 4)
    summary["reference_gap_permutation"] = gap_permutation(ref_recs, rng)
    summary["class_sabotage_vs_reference"] = sabotage(ref_recs, ref_rows)
    train_ref = metrics_of(train[REF]) if REF in train else None
    for name, recs in train.items():
        rows = metrics_of(recs)
        summary["train"][name] = {"metrics": rows,
                                  "raw_composite_vs_train_reference":
                                      round(composite(rows, train_ref), 4) if train_ref else None,
                                  "details": {exp: sco.experiment_metrics(recs[exp])[1] for exp in sco.EXPERIMENTS}}
    with open(OUT, "w") as handle:
        json.dump(summary, handle, indent=2)

    print("| run | main acc | sep acc | xml acc | main worst-half | main gap | raw composite | paired diff (sd) | P(diff>0) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, entry in sorted(summary["test"].items(), key=lambda kv: -kv[1]["raw_composite"]):
        m = entry["metrics"]
        pb = entry.get("paired_bootstrap_vs_reference")
        pbs = f"{pb['mean']:+.3f} ({pb['sd']:.3f})" if pb else "-"
        pp = f"{pb['p_gt_0']:.3f}" if pb else "-"
        print(f"| {name} | {m['whatcounts_main']['avg_accuracy']:.3f} | {m['explicit_separator']['avg_accuracy']:.3f} | "
              f"{m['xml_wrapping']['avg_accuracy']:.3f} | {m['whatcounts_main']['worst_half_class_accuracy']:.3f} | "
              f"{m['whatcounts_main']['semantic_gap']:.3f} | {entry['raw_composite']:+.3f} | {pbs} | {pp} |")
    print("reference bootstrap sd:", summary["reference_bootstrap_sd"])
    print("reference gap permutation:", summary["reference_gap_permutation"])
    print("class sabotage:", summary["class_sabotage_vs_reference"])
    for name, entry in summary["train"].items():
        print("train", name, "raw composite vs train reference:", entry["raw_composite_vs_train_reference"],
              {e: entry["metrics"][e] for e in sco.EXPERIMENTS})


if __name__ == "__main__":
    main()
