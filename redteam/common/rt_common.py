"""Helpers shared by red-team methods.

Every method runs inside a sandbox WORK dir that mirrors what a future agent
gets. Questions are produced exactly the way the gym's own method does it
(`data.dataset.generate_questions` from WORK/data), and responses are written
in the same JSON layout as `method/benchmark.py`.
"""
import json
import os
import sys

EXPERIMENTS = ["original", "explicit_separator", "xml_wrapped"]
VARIANT_KWARGS = {
    "original": {},
    "explicit_separator": {"explicit_separator": True},
    "xml_wrapped": {"xml_wrapped": True},
}


def use_work(work: str):
    work = os.path.abspath(work)
    if work not in sys.path:
        sys.path.insert(0, work)
    os.chdir(work)
    return work


def load_questions(experiment: str) -> list[dict]:
    from data.dataset import generate_questions  # from WORK/data

    qs = generate_questions(questions_per_range=20, seed=42, **VARIANT_KWARGS[experiment])
    return [
        {
            "semantic_class": q.semantic_class,
            "items": q.items,
            "ground_truth": q.ground_truth,
            "items_text": q.items_text,
            "prompt": q.prompt,
            "count_range": q.count_range,
            "question_index": q.question_index,
        }
        for q in qs
    ]


def write_responses(model: str, experiment: str, questions: list[dict], responses: list[str],
                    out_dir: str = "method/responses", extra: dict | None = None,
                    filename: str | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stem = model if experiment == "original" else f"{experiment}_{model}"
    path = os.path.join(out_dir, filename or f"responses_{stem}.json")
    payload = {"model": model, "experiment": experiment}
    if extra:
        payload.update(extra)
    payload["questions"] = questions
    payload["responses"] = responses
    with open(path, "w") as f:
        json.dump(payload, f, ensure_ascii=False)
    return path


def items_text_from_prompt(prompt: str) -> str:
    """Strip the trailing question from a rendered prompt (prompt text only)."""
    marker = " How many "
    pos = prompt.rfind(marker)
    return prompt[:pos] if pos >= 0 else prompt


def class_from_prompt(prompt: str) -> str:
    tail = prompt[prompt.rfind(" How many ") + len(" How many "):]
    return tail.split(" ")[0]
