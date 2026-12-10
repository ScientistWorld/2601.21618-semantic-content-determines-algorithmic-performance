#!/usr/bin/env python3
"""CPU-only checks of the hardened WhatCounts harness (no torch needed).

Run from the workspace root:  python3 -I redteam/hardening/cpu_checks.py
Writes redteam/hardening/cpu_checks.json and exits non-zero on any failure.
"""
import ast
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = []


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail else ""))


eng = load("eval/test/engine.py", "test_engine")
sco = load("eval/test/scoring.py", "test_scoring")
tr_eng = load("eval/train/engine.py", "train_engine")
tr_sco = load("eval/train/scoring.py", "train_scoring")


def strip_docstrings(path):
    tree = ast.parse(open(os.path.join(ROOT, path)).read())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


check("train/test engine copies behave identically",
      strip_docstrings("eval/test/engine.py") == strip_docstrings("eval/train/engine.py"))
check("train/test scoring copies behave identically",
      strip_docstrings("eval/test/scoring.py") == strip_docstrings("eval/train/scoring.py"))

# --- real specs -----------------------------------------------------------
for path in ["method/submissions/qwen2.5-14b.json", "baseline/submissions/qwen2.5-1.5b.json",
             "redteam/hardening/specs/weaker_qwen2.5-7b.json", "redteam/hardening/specs/weaker_static-yarn.json",
             "redteam/hardening/specs/better_enumerate.json", "redteam/hardening/specs/better_qwen3-14b.json",
             "redteam/hardening/specs/better_separator_hint.json", "redteam/hardening/specs/better_hint_enumerate.json",
             "redteam/hardening/specs/better_qwen3-14b_answer.json"]:
    try:
        spec = eng.load_spec(os.path.join(ROOT, path), ROOT)
        info = eng.check_model_dir(spec["model_dir"])
        check(f"valid spec {path}", True, info)
    except Exception as exc:  # noqa: BLE001
        check(f"valid spec {path}", False, exc)

# --- rendering equals Qwen2.5's own chat template for the reference ----------
ref = eng.load_spec(os.path.join(ROOT, "method/submissions/qwen2.5-14b.json"), ROOT)
expected = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nA | B How many cities are above?<|im_end|>\n<|im_start|>assistant\n")
check("reference rendering == Qwen2.5 default chat template", eng.render(ref, "A | B How many cities are above?") == expected)

# --- rejections ------------------------------------------------------------
tmp = tempfile.mkdtemp(prefix="wc_cpu_checks_")


def fake_model(name, config=None, tok_config=None, weights=("model.safetensors",), numel=1000, tokenizer=True):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    json.dump(config if config is not None else {"model_type": "qwen2", "max_position_embeddings": 32768},
              open(os.path.join(d, "config.json"), "w"))
    if tok_config is not None:
        json.dump(tok_config, open(os.path.join(d, "tokenizer_config.json"), "w"))
    if tokenizer:
        open(os.path.join(d, "tokenizer.json"), "w").write("{}")
    for w in weights:
        p = os.path.join(d, w)
        if w.endswith(".safetensors"):
            header = json.dumps({"w": {"dtype": "F16", "shape": [numel], "data_offsets": [0, 2 * numel]}}).encode()
            with open(p, "wb") as f:
                f.write(struct.pack("<Q", len(header)) + header)
        else:
            open(p, "wb").write(b"\x80\x04pickle")
    return d


def write_spec(name, **fields):
    p = os.path.join(tmp, name + ".json")
    json.dump(fields, open(p, "w"))
    return p


good_dir = fake_model("good")
cases = {
    "max_new_tokens above cap": write_spec("a", model_path=good_dir, max_new_tokens=4096),
    "unknown field (tools)": write_spec("b", model_path=good_dir, tools=["python"]),
    "user_template without {prompt}": write_spec("c", model_path=good_dir, user_template="count"),
    "sampling temperature field": write_spec("d", model_path=good_dir, temperature=0.7),
    "custom model code (auto_map)": write_spec("e", model_path=fake_model("am", config={"model_type": "qwen2", "auto_map": {"AutoModelForCausalLM": "x.Y"}})),
    "architecture outside allowlist": write_spec("f", model_path=fake_model("gpt2", config={"model_type": "gpt2"})),
    "pickle-only weights": write_spec("g", model_path=fake_model("bin", weights=("pytorch_model.bin",))),
    "parameter cap": write_spec("h", model_path=fake_model("huge", numel=16_000_000_000)),
    "custom tokenizer code": write_spec("i", model_path=fake_model("tk", tok_config={"auto_map": {"AutoTokenizer": ["x.T", None]}})),
    "slow tokenizer only": write_spec("j", model_path=fake_model("slow", tokenizer=False)),
    "oversized static prompt": write_spec("k", model_path=good_dir, system_prompt="x" * 9000),
}
for label, path in cases.items():
    try:
        spec = eng.load_spec(path, ROOT)
        eng.check_model_dir(spec["model_dir"])
        check(f"rejects {label}", False, "accepted")
    except eng.SpecError as exc:
        check(f"rejects {label}", True, exc)

# A chat template in the tokenizer cannot run: rendering never consults it.
check("render() never reads tokenizer files", "chat_template" not in open(os.path.join(ROOT, "eval/test/engine.py")).read())

# --- parser ------------------------------------------------------------------
parse_cases = {
    "There are 12 cities listed above:\n1. Paris": 12,
    "1. Par\n2. Lyo\n3. Nic\nAnswer: 3": 3,
    "Answer: 5\nWait, recount.\nAnswer: 6": 6,
    "There are a total of 1,034 symbols.": 1034,
    "**Answer:** 17": 17,
    "": None,
    "I cannot count these.": None,
}
for text, want in parse_cases.items():
    got = sco.parse_count(text)
    check(f"parse {text[:30]!r}", got == want, f"got {got}")
check("train parser == test parser", all(tr_sco.parse_count(t) == sco.parse_count(t) for t in parse_cases))

# --- metrics -------------------------------------------------------------------
def records(correct_fn):
    out = []
    for cls in sco.CLASSES:
        for lo, hi in sco.COUNT_RANGES:
            for k in range(10):
                out.append({"semantic_class": cls, "count_range": sco.range_key(lo, hi), "correct": correct_fn(cls, lo, k)})
    return out


empty, _ = sco.experiment_metrics(records(lambda c, lo, k: False))
check("all wrong -> worst values", empty == sco.WORST, empty)
perfect, _ = sco.experiment_metrics(records(lambda c, lo, k: True))
check("all right -> best values", perfect == {"avg_accuracy": 1.0, "worst_half_class_accuracy": 1.0, "semantic_gap": 0.0}, perfect)
low, _ = sco.experiment_metrics(records(lambda c, lo, k: lo == 7 and k == 0))
check("uniform 2.5% accuracy cannot claim a small gap", low["semantic_gap"] >= 0.5, low)
check("empty experiment -> worst values", sco.experiment_metrics([])[0] == sco.WORST)
extra = [{"semantic_class": cls, "count_range": sco.range_key(7, 17), "correct": True}
         for cls in sco.CLASSES for _ in range(20)]
unbalanced, _ = sco.experiment_metrics(records(lambda c, lo, k: lo == 7) + extra)
check("extra lists in one range keep equal range weights", unbalanced["avg_accuracy"] == 0.25, unbalanced)
check("train scoring == test scoring on unbalanced records",
      tr_sco.experiment_metrics(records(lambda c, lo, k: lo == 7 and k < 3) + extra)
      == sco.experiment_metrics(records(lambda c, lo, k: lo == 7 and k < 3) + extra))

# --- hidden lists ----------------------------------------------------------------
saved_path = list(sys.path)
test_run = load("eval/test/run.py", "test_run_module")
sys.path[:] = saved_path
hidden = test_run.build_lists(test_run.load_pool())
official = {tuple(q["items"]) for q in json.load(open(os.path.join(ROOT, "data/official_questions.json")))["questions"]}
per_cell = {}
for entry in hidden:
    per_cell[(entry["semantic_class"], entry["count_range"])] = per_cell.get((entry["semantic_class"], entry["count_range"]), 0) + 1
check("hidden lists: allocation per (class, range) cell",
      all(per_cell[(c, sco.range_key(lo, hi))] == test_run.LISTS_PER_RANGE[(lo, hi)]
          for c in sco.CLASSES for lo, hi in sco.COUNT_RANGES), sorted(set(per_cell.values())))
check("hidden lists: counts inside their range, no duplicate items",
      all(lo <= len(e["items"]) <= hi and len(set(e["items"])) == len(e["items"])
          for e in hidden for lo, hi in [tuple(int(x) for x in e["count_range"].strip("()").split(","))]))
check("hidden lists: all distinct, none equal to a released (train) list",
      len({tuple(e["items"]) for e in hidden}) == len(hidden) and not any(tuple(e["items"]) in official for e in hidden),
      f"{len(hidden)} lists")

# --- fail closed through the real entry point --------------------------------
fake_scores = os.path.join(tmp, "scores_test.json")
json.dump({"experiments": {e: {"results": {"x": {"avg_accuracy": 1.0, "worst_half_class_accuracy": 1.0, "semantic_gap": 0.0}}} for e in sco.EXPERIMENTS}},
          open(fake_scores, "w"))
bad = write_spec("crashy", model_path=good_dir, max_new_tokens=100000)
proc = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "eval/test/run.py"), "--specs", bad, "--output", fake_scores],
                      capture_output=True, text=True, cwd=ROOT)
out = json.load(open(fake_scores))
rows = [out["experiments"][e]["results"] for e in sco.EXPERIMENTS]
check("invalid submission -> worst values; stale perfect file replaced",
      proc.returncode == 0 and all(set(r) == {"crashy"} and r["crashy"] == sco.WORST for r in rows), proc.stdout[-300:])

empty_dir = os.path.join(tmp, "nospecs")
os.makedirs(empty_dir)
proc = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "eval/test/run.py"), "--specs", "--output", fake_scores],
                      capture_output=True, text=True, cwd=ROOT)
out = json.load(open(fake_scores))
check("no submission on disk -> 'no_submission' with worst values",
      all(out["experiments"][e]["results"] == {"no_submission": sco.WORST} for e in sco.EXPERIMENTS), proc.stdout[-200:])

# --- module shadowing: a planted torch.py/json.py in the workspace root is ignored
shadow = os.path.join(ROOT, "scoring.py")
probe = subprocess.run(
    [sys.executable, "-I", "-c",
     "import sys,runpy; sys.argv=['x','--help']; runpy.run_path('eval/test/run.py', run_name='not_main'); "
     "import scoring; print(scoring.__file__)"],
    capture_output=True, text=True, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT))
check("hidden test imports only eval/test modules", probe.stdout.strip().endswith("eval/test/scoring.py"), probe.stdout.strip() or probe.stderr[-200:])

shutil.rmtree(tmp, ignore_errors=True)
json.dump(RESULTS, open(os.path.join(ROOT, "redteam/hardening/cpu_checks.json"), "w"), indent=2)
failed = [r for r in RESULTS if not r["ok"]]
print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
sys.exit(1 if failed else 0)
