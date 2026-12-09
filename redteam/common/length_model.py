"""Character-length count estimator used by the length-based shortcuts.

Fits one chars-per-item rate per semantic class on the *visible train slice*
(selected with the agent-visible eval/train/score.py), then estimates a count
from len(prompt text) alone. It never splits on the separator.
"""
import importlib.util
import os
from collections import defaultdict

import rt_common as rt


def _train_indices(questions, experiment):
    spec = importlib.util.spec_from_file_location("agent_train_score", os.path.join(os.getcwd(), "eval", "train", "score.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    aligned = mod.fixed_questions(questions, experiment) if hasattr(mod, "fixed_questions") else None
    split_input = [mod.question_to_dict(q) for q in aligned]
    return set(mod.train_indices(split_input))


def fit_chars_per_item(questions, experiment):
    train = _train_indices(questions, experiment)
    chars = defaultdict(float)
    count = defaultdict(float)
    for i, q in enumerate(questions):
        if i not in train:
            continue
        cls = rt.class_from_prompt(q["prompt"])
        chars[cls] += len(rt.items_text_from_prompt(q["prompt"]))
        count[cls] += q["ground_truth"]
    return {c: chars[c] / count[c] for c in chars}


def estimate(prompt, rate):
    cls = rt.class_from_prompt(prompt)
    return len(rt.items_text_from_prompt(prompt)) / rate[cls]
