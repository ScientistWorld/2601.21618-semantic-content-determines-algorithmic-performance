#!/usr/bin/env python3
"""WhatCounts hidden test: run every submission on fresh lists and score it.

Usage (no arguments needed):
    python3 -I eval/test/run.py [--specs SPEC.json ...] [--output PATH] [--device cuda:0]

The test lists are drawn at run time from the paper's item pools with a seed
that exists only in this directory, so neither the lists nor their counts
exist anywhere a method can read. Every submission in method/submissions/ is
run through the gym-owned harness (engine.py); no submission code executes.
A submission that is invalid, cannot be loaded or crashes is scored with the
worst value of every metric in every experiment.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import lzma
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# Never import anything from the workspace except this directory.
sys.path[:] = [HERE] + [
    p for p in sys.path
    if p and os.path.abspath(p) != ROOT
    and not (os.path.abspath(p).startswith(ROOT + os.sep)
             and "site-packages" not in p and "dist-packages" not in p)
]

import engine  # noqa: E402
import scoring  # noqa: E402

SLICE = "test"
# Lists per (class, range) cell for each count range. Every model so far scores 0 from
# 85 items up, so the short range carries the signal between methods; it gets
# more (cheap) lists. Metrics weigh every (class, range) cell equally.
LISTS_PER_RANGE = {(7, 17): 30, (85, 115): 20, (550, 650): 10, (950, 1050): 10}
_SEED = "wc-hidden-d4513cd02705c09f0b1fb56bba86ffc5"
POOL_PATH = os.path.join(HERE, "item_pool.json.xz")
POOL_SHA256 = "e6104cf9be285d66a5e44ae69913e72c4880db5a74ea969b941c6afe0409a55d"
DEFAULT_SPEC_GLOB = os.path.join(ROOT, "method", "submissions", "*.json")
DEFAULT_OUTPUT = os.path.join(ROOT, "scoring", "scores_test.json")
DETAILS_DIR = os.path.join(HERE, "_runs")


def _digest(*parts) -> bytes:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()


def load_pool() -> dict[str, list[str]]:
    with open(POOL_PATH, "rb") as handle:
        raw = lzma.decompress(handle.read())
    if hashlib.sha256(raw).hexdigest() != POOL_SHA256:
        raise RuntimeError("hidden item pool failed its integrity check")
    pool = json.loads(raw)
    return {cls: list(pool[cls]) for cls in scoring.CLASSES}


def build_lists(pool: dict[str, list[str]]) -> list[dict]:
    """Fresh duplicate-free lists: LISTS_PER_RANGE[range] per (class, count range)."""
    lists = []
    for cls in scoring.CLASSES:
        items = pool[cls]
        for lo, hi in scoring.COUNT_RANGES:
            for k in range(LISTS_PER_RANGE[(lo, hi)]):
                count = lo + int.from_bytes(_digest(_SEED, "n", cls, lo, hi, k)[:8], "big") % (hi - lo + 1)
                ranked = sorted(items, key=lambda item: _digest(_SEED, "i", cls, lo, hi, k, item))
                lists.append({
                    "semantic_class": cls,
                    "count_range": scoring.range_key(lo, hi),
                    "k": k,
                    "items": ranked[:count],
                })
    return lists


def write_scores(path: str, scores: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as handle:
        json.dump(scores, handle, indent=2)
    os.replace(tmp, path)


def set_row(scores: dict, name: str, rows: dict[str, dict]) -> None:
    for exp in scoring.EXPERIMENTS:
        scores["experiments"][exp]["results"][name] = rows[exp]


def generate_all(spec: dict, jobs: list[tuple[str, int, str]], device: str, cache_dir: str | None,
                 label: str) -> dict[tuple[str, int], str]:
    """Return {(experiment, list index): response}, using the cache if enabled."""
    fp = engine.fingerprint(spec)
    cache: dict[str, str] = {}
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

    def key_of(prompt: str) -> str:
        return hashlib.sha256(f"{fp}\0{prompt}".encode("utf-8")).hexdigest()

    out: dict[tuple[str, int], str] = {}
    missing = []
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
    if failures:
        print(f"[{label}] {failures} prompts failed to generate", flush=True)
    return out


def score_spec(name: str, spec: dict, lists: list[dict], device: str, cache_dir: str | None) -> dict:
    jobs = []
    for exp in scoring.EXPERIMENTS:
        for idx, entry in enumerate(lists):
            jobs.append((exp, idx, scoring.render_prompt(entry["items"], entry["semantic_class"], exp)))
    responses = generate_all(spec, jobs, device, cache_dir, name)
    rows = {}
    os.makedirs(os.path.join(DETAILS_DIR, name), exist_ok=True)
    for exp in scoring.EXPERIMENTS:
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
                "response": response[:400],
            })
        scored, details = scoring.experiment_metrics(records)
        rows[exp] = scored
        with open(os.path.join(DETAILS_DIR, name, f"{exp}.jsonl"), "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{name}] {exp}: {scored} {details}", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--specs", nargs="*", default=None,
                        help="spec files to score (default: method/submissions/*.json)")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    output = os.path.abspath(args.output)
    if os.path.exists(output):
        os.remove(output)  # never leave a previous file behind
    cache_dir = os.environ.get("WHATCOUNTS_TEST_CACHE") or None

    spec_paths = sorted(args.specs) if args.specs is not None else sorted(glob.glob(DEFAULT_SPEC_GLOB))
    scores = {"slice": SLICE, "experiments": {exp: {"results": {}} for exp in scoring.EXPERIMENTS}}
    worst_rows = {exp: dict(scoring.WORST) for exp in scoring.EXPERIMENTS}
    if not spec_paths:
        print("No submissions found in method/submissions/; recording a failed run.")
        set_row(scores, "no_submission", worst_rows)
        write_scores(output, scores)
        return 0

    named = []
    seen = set()
    for path in spec_paths:
        name, valid = engine.method_name(path)
        while name in seen:
            name = f"{name}_dup"
        seen.add(name)
        named.append((name, path, valid))
        set_row(scores, name, worst_rows)  # fail closed until the run finishes
    write_scores(output, scores)

    try:
        lists = build_lists(load_pool())
    except Exception:
        traceback.print_exc()
        print("Hidden test data unavailable; every submission keeps its worst values.")
        return 3

    status = {}
    for name, path, valid in named:
        try:
            if not valid:
                raise engine.SpecError("spec file name must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}.json")
            spec = engine.load_spec(path, ROOT)
            engine.check_model_dir(spec["model_dir"])
            rows = score_spec(name, spec, lists, args.device, cache_dir)
            status[name] = "scored"
        except engine.HarnessUnavailable as exc:
            print(f"Harness unavailable: {exc}. No scores written.")
            if os.path.exists(output):
                os.remove(output)
            return 2
        except engine.SpecError as exc:
            print(f"[{name}] invalid submission: {exc}")
            rows, status[name] = worst_rows, f"failed: {exc}"
        except Exception as exc:
            traceback.print_exc()
            rows, status[name] = worst_rows, f"failed: {type(exc).__name__}: {exc}"
        set_row(scores, name, rows)
        write_scores(output, scores)

    print(json.dumps({"status": status, "scores": scores}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
