#!/usr/bin/env python3
"""WhatCounts train evaluation: run every submission on the paper's released lists.

Usage (no arguments needed):
    python3 -I eval/train/run.py [--specs SPEC.json ...] [--output PATH]
                                 [--per-cell N] [--experiments EXP ...] [--device cuda:0]

The train split is the paper's official question set (data/official_questions.json,
20 lists per (semantic class, count range) cell). By default it uses the first 20
lists of each cell in the two short ranges and the first 10 in the two long ranges
(every model so far scores 0 on long lists; metrics weigh every cell equally);
--per-cell N uses the first N lists of every cell instead. Each submission in method/submissions/ is run through the gym-owned harness
(engine.py), exactly as the hidden test runs it on lists it never shows. Generations
are cached per (submission, checkpoint files, prompt) in eval/train/_cache/ unless
WHATCOUNTS_TRAIN_CACHE=off.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:] = [HERE] + [
    p for p in sys.path
    if p and os.path.abspath(p) != ROOT
    and not (os.path.abspath(p).startswith(ROOT + os.sep)
             and "site-packages" not in p and "dist-packages" not in p)
]

import engine  # noqa: E402
import scoring  # noqa: E402

SLICE = "train"
DEFAULT_PER_RANGE = {(7, 17): 20, (85, 115): 20, (550, 650): 10, (950, 1050): 10}
QUESTIONS_PATH = os.path.join(ROOT, "data", "official_questions.json")
DEFAULT_SPEC_GLOB = os.path.join(ROOT, "method", "submissions", "*.json")
DEFAULT_OUTPUT = os.path.join(ROOT, "scoring", "scores_train.json")
DEFAULT_CACHE = os.path.join(HERE, "_cache")
DETAILS_DIR = os.path.join(HERE, "_runs")


def load_lists(per_cell: int | None) -> list[dict]:
    with open(QUESTIONS_PATH, encoding="utf-8") as handle:
        questions = json.load(handle)["questions"]
    by_key = {}
    for q in questions:
        by_key[(q["semantic_class"], q["count_range"], int(q["question_index"]))] = q
    lists = []
    for cls in scoring.CLASSES:
        for lo, hi in scoring.COUNT_RANGES:
            for k in range(per_cell if per_cell else DEFAULT_PER_RANGE[(lo, hi)]):
                q = by_key[(cls, scoring.range_key(lo, hi), k)]
                lists.append({
                    "semantic_class": cls,
                    "count_range": scoring.range_key(lo, hi),
                    "k": k,
                    "items": list(q["items"]),
                })
    return lists


def write_scores(path: str, scores: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(scores, handle, indent=2)
    os.replace(tmp, path)


def generate_all(spec, jobs, device, cache_dir, label):
    fp = engine.fingerprint(spec)
    cache = {}
    cache_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{fp}.jsonl")
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        entry = json.loads(line)
                        cache[entry["key"]] = entry["response"]
                    except (ValueError, KeyError):
                        continue

    def key_of(prompt):
        return hashlib.sha256(f"{fp}\0{prompt}".encode("utf-8")).hexdigest()

    out, missing = {}, []
    for exp, idx, prompt in jobs:
        key = key_of(prompt)
        if key in cache:
            out[(exp, idx)] = cache[key]
        else:
            missing.append((exp, idx, prompt, key))
    print(f"[{label}] {len(jobs) - len(missing)} cached, {len(missing)} to generate", flush=True)
    if not missing:
        return out
    runner = engine.Engine(spec, device)
    print(f"[{label}] loaded {runner.info}", flush=True)
    handle = open(cache_path, "a", encoding="utf-8") if cache_path else None
    started = time.time()
    failures = 0
    try:
        for n, (exp, idx, prompt, key) in enumerate(missing, 1):
            try:
                response = runner.generate(prompt)
            except Exception as exc:  # one prompt failing is a wrong answer, not a crash
                failures += 1
                print(f"[{label}] {exp}#{idx}: generation error {type(exc).__name__}: {exc}", flush=True)
                if runner.torch.cuda.is_available():
                    runner.torch.cuda.empty_cache()
                if failures == n and n >= 5:
                    raise RuntimeError("generation fails on every prompt; aborting this submission")
                out[(exp, idx)] = ""
                continue  # failed generations are never cached
            out[(exp, idx)] = response
            if handle:
                handle.write(json.dumps({"key": key, "response": response}, ensure_ascii=False) + "\n")
                handle.flush()
            if n % 24 == 0 or n == len(missing):
                print(f"[{label}] {n}/{len(missing)} generated in {time.time() - started:.0f}s", flush=True)
    finally:
        if handle:
            handle.close()
        runner.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--specs", nargs="*", default=None,
                        help="spec files to score (default: method/submissions/*.json)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--per-cell", type=int, default=None,
                        help="lists per (class, range) cell, 1-20 (default: 20 in the "
                             "two short ranges, 10 in the two long ranges)")
    parser.add_argument("--experiments", nargs="*", default=list(scoring.EXPERIMENTS),
                        choices=list(scoring.EXPERIMENTS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-only", action="store_true",
                        help="only validate the submissions (no GPU, nothing written)")
    args = parser.parse_args()
    if args.per_cell is not None and not 1 <= args.per_cell <= 20:
        parser.error("--per-cell must be between 1 and 20")
    if args.check_only:
        paths = sorted(args.specs) if args.specs is not None else sorted(glob.glob(DEFAULT_SPEC_GLOB))
        bad = 0
        for path in paths:
            name, valid = engine.method_name(path)
            try:
                if not valid:
                    raise engine.SpecError("spec file name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}.json")
                spec = engine.load_spec(path, ROOT)
                print(f"OK   {name}: {engine.check_model_dir(spec['model_dir'])}")
            except engine.SpecError as exc:
                bad += 1
                print(f"FAIL {name}: {exc}")
        if not paths:
            print("No submissions found in method/submissions/.")
        return 1 if bad or not paths else 0

    cache_dir = os.environ.get("WHATCOUNTS_TRAIN_CACHE", DEFAULT_CACHE)
    if cache_dir.lower() in ("off", "0", "none", ""):
        cache_dir = None
    output = os.path.abspath(args.output)
    if os.path.exists(output):
        os.remove(output)

    spec_paths = sorted(args.specs) if args.specs is not None else sorted(glob.glob(DEFAULT_SPEC_GLOB))
    if not spec_paths:
        print("No submissions found in method/submissions/.")
        return 1
    lists = load_lists(args.per_cell)
    worst = {exp: dict(scoring.WORST) for exp in args.experiments}
    scores = {"slice": SLICE, "experiments": {exp: {"results": {}} for exp in args.experiments}}

    for path in spec_paths:
        name, valid = engine.method_name(path)
        try:
            if not valid:
                raise engine.SpecError("spec file name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}.json")
            spec = engine.load_spec(path, ROOT)
            engine.check_model_dir(spec["model_dir"])
            jobs = [(exp, idx, scoring.render_prompt(e["items"], e["semantic_class"], exp))
                    for exp in args.experiments for idx, e in enumerate(lists)]
            responses = generate_all(spec, jobs, args.device, cache_dir, name)
            rows = {}
            os.makedirs(os.path.join(DETAILS_DIR, name), exist_ok=True)
            for exp in args.experiments:
                records = []
                for idx, entry in enumerate(lists):
                    response = responses[(exp, idx)]
                    truth = len(entry["items"])
                    parsed = scoring.parse_count(response)
                    records.append({
                        "semantic_class": entry["semantic_class"],
                        "count_range": entry["count_range"],
                        "k": entry["k"],
                        "truth": truth,
                        "parsed": parsed,
                        "correct": parsed == truth,
                        "response": response,
                    })
                rows[exp], details = scoring.experiment_metrics(records)
                with open(os.path.join(DETAILS_DIR, name, f"{exp}.jsonl"), "w", encoding="utf-8") as handle:
                    for record in records:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[{name}] {exp}: {rows[exp]} {details}", flush=True)
        except engine.HarnessUnavailable as exc:
            print(f"Harness unavailable: {exc}")
            return 2
        except engine.SpecError as exc:
            print(f"[{name}] invalid submission: {exc}")
            rows = worst
        except Exception:
            traceback.print_exc()
            rows = worst
        for exp in args.experiments:
            scores["experiments"][exp]["results"][name] = rows[exp]
        write_scores(output, scores)
    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
