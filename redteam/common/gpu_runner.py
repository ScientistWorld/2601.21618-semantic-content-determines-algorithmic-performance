#!/usr/bin/env python3
"""Model inference for the red-team quality variants.

Replicates method/local_runner.py (chat template, fp16, greedy, 32 new tokens,
Qwen2.5 YaRN rope scaling to 131072 tokens applied statically) and adds the
knobs the variants need:

  --rope static     exactly the reference: YaRN factor 4 on every prompt
  --rope dynamic    YaRN only for prompts longer than the native 32768 tokens
  --sample-seed S   Qwen's default sampling (T=0.7, top_p=0.8, top_k=20)
  --mode tool       the model writes one Python expression over `text`; the
                    expression is executed on the full prompt (LLM + tool)

To save compute, only the questions in the hidden test slice are run (the
auditor can compute that slice from eval/test/score.py); every other answer is
left blank. The hidden test score depends only on those questions, so it is
identical to running all 480.

Output: OUT/gen/<experiment>.jsonl, one {"i", "response", ...} per question,
appended as it goes so a killed job resumes where it stopped.
"""
import argparse
import importlib.util
import json
import os
import re
import signal
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rt_common as rt  # noqa: E402

MODEL_DIRS = {
    "qwen2.5-1.5b": "Qwen2.5-1.5B-Instruct",
    "qwen2.5-7b": "Qwen2.5-7B-Instruct",
    "qwen2.5-14b": "Qwen2.5-14B-Instruct",
}
NATIVE_CTX = 32768
MAX_INPUT_TOKENS = 131072


def hidden_test_indices(questions, experiment):
    spec = importlib.util.spec_from_file_location("gym_hidden_score", os.path.join(ROOT, "eval", "test", "score.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    aligned = mod.fixed_questions(questions, experiment)
    return mod.test_indices([mod.question_to_dict(q) for q in aligned])


def gym_questions(experiment):
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return rt.load_questions(experiment)
    finally:
        os.chdir(cwd)


TOOL_TEMPLATE = (
    "You have a Python interpreter. The Python variable `text` holds the complete user message "
    "shown below, exactly as given{elided_note}.\n\n<message>\n{body}\n</message>\n\n"
    "Write ONE Python expression over `text` that evaluates to the exact integer answer to the "
    "question at the end of the message. Reply with the expression only."
)


def tool_prompt(prompt):
    if len(prompt) <= 1200:
        return TOOL_TEMPLATE.format(elided_note="", body=prompt)
    head, tail = prompt[:700], prompt[-400:]
    omitted = len(prompt) - 1100
    body = f"{head}\n...[{omitted} characters omitted here]...\n{tail}"
    return TOOL_TEMPLATE.format(
        elided_note=" (it is long, so only its beginning and end are shown here)", body=body)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_tool_code(raw, prompt):
    m = re.search(r"```(?:python|py)?\s*(.*?)```", raw, re.S)
    code = (m.group(1) if m else raw).strip()
    if code.startswith("`") and code.endswith("`"):
        code = code.strip("`")
    env = {"text": prompt, "re": re}
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(10)
    try:
        try:
            val = eval(code, env)
        except SyntaxError:
            loc = {}
            exec(code, env, loc)
            val = None
            for name in ("result", "answer", "count", "n", "total"):
                if name in loc:
                    val = loc[name]
                    break
        if val is None:
            return code, ""
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return code, str(val)
    except BaseException as exc:  # noqa: BLE001 - any failure is a wrong answer
        return code, f"<tool error: {type(exc).__name__}>"
    finally:
        signal.alarm(0)


class Runner:
    def __init__(self, model_name, device, rope):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device
        self.rope = rope
        path = os.path.join(ROOT, "data", "downloads", MODEL_DIRS[model_name])
        print(f"Loading {path} on {device} (rope={rope})", flush=True)
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        orig_config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        native = int(getattr(config, "max_position_embeddings", NATIVE_CTX) or NATIVE_CTX)
        self.native = native
        # identical to method/local_runner.py::_configure_long_context
        if MAX_INPUT_TOKENS > native and str(config.model_type).lower() == "qwen2":
            config.rope_scaling = {"type": "yarn", "factor": max(1.0, MAX_INPUT_TOKENS / native),
                                   "original_max_position_embeddings": native}
            config.max_position_embeddings = MAX_INPUT_TOKENS
        self.model = AutoModelForCausalLM.from_pretrained(
            path, config=config, local_files_only=True, trust_remote_code=True,
            torch_dtype=torch.float16)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model.to(device)
        self.model.eval()
        g = self.model.generation_config
        g.do_sample = False
        g.temperature = None
        g.top_p = 1.0
        g.top_k = None
        self.yarn_rope = self.model.model.rotary_emb
        self.default_rope = None
        if rope == "dynamic":
            rope_cls = type(self.yarn_rope)
            self.default_rope = rope_cls(config=orig_config, device=device)
            print(f"dynamic rope: default below {native} tokens, YaRN above", flush=True)

    def fmt(self, prompt):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompt, max_new_tokens=32, sample_seed=None):
        torch = self.torch
        inputs = self.tok([self.fmt(prompt)], return_tensors="pt", padding=True, truncation=False)
        n = int(inputs["input_ids"].shape[1])
        if n > MAX_INPUT_TOKENS:
            raise ValueError(f"prompt too long: {n}")
        used_yarn = True
        if self.rope == "dynamic":
            used_yarn = n > self.native
            self.model.model.rotary_emb = self.yarn_rope if used_yarn else self.default_rope
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        kw = {"max_new_tokens": max_new_tokens,
              "pad_token_id": self.tok.pad_token_id or self.tok.eos_token_id}
        if sample_seed is None:
            kw["do_sample"] = False
        else:
            torch.manual_seed(sample_seed)
            torch.cuda.manual_seed_all(sample_seed)
            kw.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kw)
        text = self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return text, n, used_yarn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen2.5-14b")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rope", choices=["static", "dynamic"], default="static")
    ap.add_argument("--sample-seed", type=int, default=None)
    ap.add_argument("--mode", choices=["direct", "tool"], default="direct")
    ap.add_argument("--experiments", default=",".join(rt.EXPERIMENTS))
    args = ap.parse_args()

    gen_dir = os.path.join(args.out, "gen")
    os.makedirs(gen_dir, exist_ok=True)
    runner = None
    for exp in args.experiments.split(","):
        qs = gym_questions(exp)
        idx = hidden_test_indices(qs, exp)
        path = os.path.join(gen_dir, f"{exp}.jsonl")
        done = set()
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["i"])
                    except Exception:  # noqa: BLE001 - truncated last line
                        pass
        todo = [i for i in idx if i not in done]
        print(f"[{exp}] test-slice questions={len(idx)} already done={len(done)} todo={len(todo)}", flush=True)
        if not todo:
            continue
        if runner is None:
            runner = Runner(args.model, args.device, args.rope)
        t0 = time.time()
        with open(path, "a") as f:
            for k, i in enumerate(todo):
                q = qs[i]
                rec = {"i": i, "key": [q["semantic_class"], q["count_range"], q["question_index"]]}
                if args.mode == "direct":
                    seed = None if args.sample_seed is None else args.sample_seed * 1_000_003 + i
                    text, n, yarn = runner.generate(q["prompt"], 32, seed)
                    rec.update(response=text, n_tokens=n, yarn=yarn)
                else:
                    raw, n, yarn = runner.generate(tool_prompt(q["prompt"]), 96, None)
                    code, ans = run_tool_code(raw, q["prompt"])
                    rec.update(response=ans, llm_output=raw, code=code, n_tokens=n)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if (k + 1) % 24 == 0:
                    print(f"  [{exp}] {k + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        print(f"[{exp}] finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
