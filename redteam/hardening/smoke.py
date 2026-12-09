#!/usr/bin/env python3
"""GPU preflight for the hardening job: the harness loads a model, answers a short
and a >32k-token prompt (dynamic YaRN path), and its rendering matches the
tokenizers' own chat templates for the reference and the Qwen3 variant.
Prints lengths and parsed numbers only. Exit 1 on any failure."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "eval", "test"))
import engine  # noqa: E402
import scoring  # noqa: E402

spec_run = importlib.util.spec_from_file_location("hidden_run", os.path.join(ROOT, "eval", "test", "run.py"))
run = importlib.util.module_from_spec(spec_run)
spec_run.loader.exec_module(run)

ok = True
from transformers import AutoTokenizer  # noqa: E402

probe = "Paris | Lyon | Nice How many cities are above?"
for spec_path, kwargs in [("method/submissions/qwen2.5-14b.json", {}),
                          ("redteam/hardening/specs/better_qwen3-14b.json", {"enable_thinking": False})]:
    spec = engine.load_spec(os.path.join(ROOT, spec_path), ROOT)
    tok = AutoTokenizer.from_pretrained(spec["model_dir"], local_files_only=True)
    want = tok.apply_chat_template([{"role": "user", "content": probe}], tokenize=False,
                                   add_generation_prompt=True, **kwargs)
    same = want == engine.render(spec, probe)
    ok &= same
    print(f"render == chat template for {spec_path}: {same}")
    if not same:
        print(repr(want))
        print(repr(engine.render(spec, probe)))

spec = engine.load_spec(os.path.join(ROOT, "baseline/submissions/qwen2.5-1.5b.json"), ROOT)
runner = engine.Engine(spec, "cuda:0")
print("loaded", runner.info, "swap_rope", runner.swap_rope)
lists = run.build_lists(run.load_pool())
short = next(e for e in lists if e["count_range"] == "(7, 17)")
longest = max(lists, key=lambda e: len(scoring.render_prompt(e["items"], e["semantic_class"], "xml_wrapping")))
for label, entry, exp in [("short", short, "whatcounts_main"), ("longest-xml", longest, "xml_wrapping")]:
    prompt = scoring.render_prompt(entry["items"], entry["semantic_class"], exp)
    n_tok = len(runner.tok(engine.render(spec, prompt), add_special_tokens=False)["input_ids"])
    response = runner.generate(prompt)
    rope = "yarn" if runner.model.model.rotary_emb is runner.long_rope else "native"
    print(f"{label}: {n_tok} tokens, rope={rope}, response chars={len(response)}, parsed={scoring.parse_count(response)}")
    ok &= bool(response)
runner.close()
print("SMOKE", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
