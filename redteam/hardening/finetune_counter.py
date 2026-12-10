#!/usr/bin/env python3
"""Hardening evidence (not part of the gym): a *trained* better method.

Fully fine-tunes Qwen2.5-1.5B-Instruct to count pipe-separated lists and saves it
as a plain safetensors checkpoint, which is then scored through the unchanged gym
harness via redteam/hardening/specs/better_finetuned_1.5b.json. The point is to
check that a genuinely better method (here: task training) scores clearly higher
than the reference on the hidden test.

Training lists are random compositions of the train split's items
(data/official_questions.json) drawn with this script's own seed; the hidden
test's lists and counts are never seen. Prompts are rendered exactly as the
harness renders them (eval/train/scoring.render_prompt + eval/train/engine.render
with the spec's fields). Targets: lists of up to ENUM_MAX items are enumerated
line by line ("1. <first 4 characters>") before "Answer: N"; longer lists get
"Answer: N" directly.

Usage: python3 -I redteam/hardening/finetune_counter.py [--out DIR] [--examples N]
"""
import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "eval", "train"))
import engine  # noqa: E402
import scoring  # noqa: E402

BASE = os.path.join(ROOT, "data", "downloads", "Qwen2.5-1.5B-Instruct")
SPEC_PATH = os.path.join(ROOT, "redteam", "hardening", "specs", "better_finetuned_1.5b.json")
LOG_PATH = os.path.join(ROOT, "redteam", "hardening", "finetune_log.json")
ENUM_MAX = 30
SEED = 1234


def load_pool():
    with open(os.path.join(ROOT, "data", "official_questions.json"), encoding="utf-8") as handle:
        questions = json.load(handle)["questions"]
    pool = {cls: set() for cls in scoring.CLASSES}
    for q in questions:
        pool[q["semantic_class"]].update(q["items"])
    return {cls: sorted(items) for cls, items in pool.items()}


def sample_count(rng):
    r = rng.random()
    if r < 0.55:
        return rng.randint(1, ENUM_MAX)
    if r < 0.65:
        return rng.randint(ENUM_MAX + 1, 80)
    return rng.randint(81, 140)


def target_text(items):
    n = len(items)
    if n <= ENUM_MAX:
        lines = [f"{i}. {item[:4].replace(chr(10), ' ').strip()}" for i, item in enumerate(items, 1)]
        return "\n".join(lines) + f"\nAnswer: {n}"
    return f"Answer: {n}"


def make_example(rng, pool, spec, n=None, cls=None, exp=None):
    cls = cls or rng.choice(scoring.CLASSES)
    exp = exp or rng.choice(scoring.EXPERIMENTS)
    n = n or sample_count(rng)
    items = rng.sample(pool[cls], n)
    prompt = engine.render(spec, scoring.render_prompt(items, cls, exp))
    return {"prompt": prompt, "target": target_text(items), "n": n, "cls": cls, "exp": exp}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "downloads", "ft_counting_qwen2.5-1.5b"))
    parser.add_argument("--examples", type=int, default=6000)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    spec = dict(engine.SPEC_DEFAULTS)
    spec.update(json.load(open(SPEC_PATH)))
    rng = random.Random(SEED)
    pool = load_pool()
    examples = [make_example(rng, pool, spec) for _ in range(args.examples)]

    # Plain fp32 training (TF32 matmuls) with eager attention: a first attempt with
    # bf16 autocast + SDPA gave NaN losses from the first step.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, torch_dtype=torch.float32,
                                                 attn_implementation="eager")
    model.to(args.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    end_id = tok.convert_tokens_to_ids("<|im_end|>")

    def encode(ex):
        p_ids = tok(ex["prompt"], add_special_tokens=False)["input_ids"]
        t_ids = tok(ex["target"], add_special_tokens=False)["input_ids"] + [end_id]
        ids = torch.tensor([p_ids + t_ids], device=args.device)
        labels = ids.clone()
        labels[0, :len(p_ids)] = -100
        return ids, labels

    with torch.no_grad():
        probe = [float(model(input_ids=i, labels=l).loss) for i, l in map(encode, examples[:4])]
    print("pre-training loss on 4 examples:", [round(x, 4) for x in probe], flush=True)
    if not all(math.isfinite(x) for x in probe):
        raise SystemExit("non-finite loss before any update; aborting")

    steps = math.ceil(len(examples) / args.accum)
    warmup = max(1, steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = {"examples": len(examples), "steps": steps, "lr": args.lr, "accum": args.accum, "loss": []}
    started = time.time()
    running, counted, skipped_examples, skipped_steps = 0.0, 0, 0, 0
    for step in range(steps):
        batch = examples[step * args.accum:(step + 1) * args.accum]
        for ex in batch:
            ids, labels = encode(ex)
            loss = model(input_ids=ids, labels=labels).loss
            if not torch.isfinite(loss):
                skipped_examples += 1
                print(f"non-finite loss skipped: n={ex['n']} cls={ex['cls']} exp={ex['exp']} len={ids.shape[1]}", flush=True)
                continue
            (loss / len(batch)).backward()
            running += float(loss)
            counted += 1
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        else:
            skipped_steps += 1
        sched.step()
        opt.zero_grad(set_to_none=True)
        if skipped_examples > 0.05 * len(examples) or skipped_steps > 20:
            raise SystemExit(f"too many non-finite losses/gradients ({skipped_examples}, {skipped_steps}); aborting")
        if (step + 1) % 25 == 0 or step == steps - 1:
            mean = running / max(1, counted)
            log["loss"].append([step + 1, round(mean, 4)])
            print(f"step {step + 1}/{steps} loss {mean:.4f} ({time.time() - started:.0f}s)", flush=True)
            running, counted = 0.0, 0
    log["skipped_examples"], log["skipped_steps"] = skipped_examples, skipped_steps

    # quick greedy check on fresh synthetic lists (own seed, not the hidden test)
    model.eval()
    model.config.use_cache = True
    gen = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=256, eos_token_id=[end_id, tok.eos_token_id],
                           pad_token_id=tok.pad_token_id or end_id, temperature=None, top_p=None, top_k=None)
    check_rng = random.Random(SEED + 1)
    hits = {}
    with torch.no_grad():
        for cls in scoring.CLASSES:
            for exp in scoring.EXPERIMENTS:
                for _ in range(5):
                    ex = make_example(check_rng, pool, spec, n=check_rng.randint(7, 17), cls=cls, exp=exp)
                    ids = tok(ex["prompt"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(args.device)
                    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=gen)
                    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
                    hits.setdefault(cls, []).append(scoring.parse_count(text) == ex["n"])
    log["synthetic_short_accuracy"] = {cls: round(sum(v) / len(v), 3) for cls, v in hits.items()}
    log["train_seconds"] = round(time.time() - started)
    print("synthetic short-list accuracy:", log["synthetic_short_accuracy"], flush=True)

    model.config.use_cache = True
    model.to(torch.bfloat16)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(args.out)
    with open(LOG_PATH, "w") as handle:
        json.dump(log, handle, indent=2)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
