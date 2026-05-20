#!/usr/bin/env python3
"""
WhatCounts evaluation script.
Evaluates benchmark results and writes scoring/scores.json.

Usage:
    python eval/score.py [responses_dir] [output_path]
    python eval/score.py method/responses scoring/scores.json
    python eval/score.py  # defaults
"""
import json
import os
import sys
import re
import glob
from dataclasses import dataclass
from pathlib import Path

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import COUNT_RANGES, generate_prompt, load_official_questions
from eval.parse import compute_accuracy, compute_accuracy_by_range

FULL_BENCHMARK_CLASSES = ["addresses", "chemicals", "cities", "names", "phones", "symbols"]
FULL_QUESTIONS_PER_RANGE = 20


@dataclass
class QObj:
    semantic_class: str
    items: list
    ground_truth: int
    items_text: str
    prompt: str
    count_range: str
    question_index: int


_CLASS_ALIASES = {
    "phone numbers": "phones",
}


def _normalize_class(name: str) -> str:
    return _CLASS_ALIASES.get(name, name)


def _range_tuple(range_text: str) -> tuple[int, int]:
    numbers = re.findall(r"\d+", range_text)
    if len(numbers) != 2:
        raise ValueError(f"Cannot parse count range: {range_text!r}")
    return int(numbers[0]), int(numbers[1])


def _variant_question(base: QObj, experiment: str) -> QObj:
    """Return the fixed benchmark question for a scored prompt variant."""
    kwargs = {
        "original": {},
        "explicit_separator": {"explicit_separator": True},
        "xml_wrapped": {"xml_wrapped": True},
        "shuffled": {"shuffle_tokens_flag": True, "seed": 42 + base.question_index},
    }.get(experiment, {})
    items_text, prompt = generate_prompt(base.items, base.semantic_class, **kwargs)
    return QObj(
        semantic_class=base.semantic_class,
        items=base.items,
        ground_truth=base.ground_truth,
        items_text=items_text,
        prompt=prompt,
        count_range=base.count_range,
        question_index=base.question_index,
    )


def _fixed_question_lookup(response_questions: list, experiment: str) -> dict[tuple[str, str, int], QObj]:
    """Build fixed labels from data/official_questions.json for response alignment.

    Response artifacts may include the prompts they answered, but evaluation
    must not trust method-produced labels. We use only stable metadata
    (semantic class, count range, question index) to align each response with
    the tracked benchmark manifest.
    """
    classes = sorted({_normalize_class(q["semantic_class"]) for q in response_questions})
    count_ranges = sorted(
        {_range_tuple(q["count_range"]) for q in response_questions},
        key=lambda pair: (pair[0], pair[1]),
    )
    questions_per_range = max(int(q["question_index"]) for q in response_questions) + 1
    official = load_official_questions(
        semantic_classes=classes,
        count_ranges=count_ranges,
        questions_per_range=questions_per_range,
    )
    lookup = {}
    for question in official:
        fixed = _variant_question(QObj(**question.__dict__), experiment)
        key = (fixed.semantic_class, fixed.count_range, fixed.question_index)
        lookup[key] = fixed
    return lookup


def _coverage_error(response_questions: list, responses: list) -> str | None:
    """Return a reason if a response artifact is not the full scored benchmark."""
    if len(response_questions) != len(responses):
        return f"{len(response_questions)} questions but {len(responses)} responses"

    expected_keys = {
        (cls, f"({lo}, {hi})", idx)
        for cls in FULL_BENCHMARK_CLASSES
        for lo, hi in COUNT_RANGES
        for idx in range(FULL_QUESTIONS_PER_RANGE)
    }
    seen_keys = {
        (_normalize_class(q["semantic_class"]), q["count_range"], int(q["question_index"]))
        for q in response_questions
    }
    if seen_keys != expected_keys:
        missing = len(expected_keys - seen_keys)
        extra = len(seen_keys - expected_keys)
        return (
            f"incomplete benchmark coverage: expected {len(expected_keys)} unique keys, "
            f"found {len(seen_keys)} (missing={missing}, extra={extra})"
        )
    if len(response_questions) != len(expected_keys):
        return (
            f"duplicate benchmark keys: expected {len(expected_keys)} questions, "
            f"found {len(response_questions)}"
        )
    return None


def evaluate_response_file(resp_file: str) -> dict:
    """Evaluate a single response file."""
    with open(resp_file) as f:
        data = json.load(f)

    questions = data.get("questions", [])
    responses = data.get("responses", [])

    if not questions:
        return None
    coverage_error = _coverage_error(questions, responses)
    if coverage_error:
        return {"skip_reason": coverage_error}

    # Extract model name and experiment before aligning with the fixed manifest.
    fname = os.path.basename(resp_file)
    match = re.match(r'responses_(.+)\.json', fname)
    model_name = data.get("model") or (match.group(1) if match else "unknown")
    experiment = data.get("experiment", "original")

    fixed_lookup = _fixed_question_lookup(questions, experiment)
    q_objs = []
    seen_keys = set()
    for q in questions:
        key = (_normalize_class(q["semantic_class"]), q["count_range"], int(q["question_index"]))
        if key in seen_keys:
            raise ValueError(f"{resp_file}: duplicate benchmark question key {key}")
        seen_keys.add(key)
        if key not in fixed_lookup:
            raise ValueError(f"{resp_file}: question key {key} is not in the fixed benchmark manifest")
        q_objs.append(fixed_lookup[key])

    metrics = compute_accuracy(q_objs, responses)
    range_metrics = compute_accuracy_by_range(q_objs, responses)
    class_accuracies = sorted(metrics["per_class_accuracy"].values())
    lower_half_size = max(1, len(class_accuracies) // 2)
    worst_half_class_accuracy = sum(class_accuracies[:lower_half_size]) / lower_half_size

    range_accuracies = []
    for class_scores in range_metrics.values():
        if class_scores:
            range_accuracies.append(sum(class_scores.values()) / len(class_scores))
    range_accuracy_gap = (max(range_accuracies) - min(range_accuracies)) if range_accuracies else 0.0

    return {
        "model": model_name,
        "experiment": experiment,
        "overall_accuracy": round(metrics["overall_accuracy"], 4),
        "semantic_gap": round(metrics["semantic_gap"], 4),
        "mean_capped_relative_error": round(metrics["mean_capped_relative_error"], 4),
        "worst_half_class_accuracy": round(worst_half_class_accuracy, 4),
        "range_accuracy_gap": round(range_accuracy_gap, 4),
        "per_class_accuracy": {k: round(v, 4) for k, v in metrics["per_class_accuracy"].items()},
        "range_metrics": range_metrics,
        "total_questions": metrics["total_questions"],
    }


def main():
    responses_dir = sys.argv[1] if len(sys.argv) > 1 else "method/responses"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "scoring/scores.json"

    print("WhatCounts Evaluation")
    print("=" * 50)
    print(f"Responses dir: {responses_dir}")
    print(f"Output path: {output_path}")
    print()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Find all response files
    pattern = os.path.join(responses_dir, "responses_*.json")
    resp_files = sorted(glob.glob(pattern))

    if not resp_files:
        print(f"No response files found in {responses_dir}")
        print("Run the benchmark first: bash scripts/method.sh")
        sys.exit(1)

    scores = {"experiments": {}}

    for resp_file in resp_files:
        print(f"Evaluating: {os.path.basename(resp_file)}")

        result = evaluate_response_file(resp_file)
        if result is None:
            print(f"  Skipping (no questions)")
            continue
        if "skip_reason" in result:
            print(f"  Skipping ({result['skip_reason']})")
            continue

        print(f"  Overall Accuracy: {result['overall_accuracy']:.4f}")
        print(f"  Semantic Gap:      {result['semantic_gap']:.4f}")
        for cls, acc in sorted(result['per_class_accuracy'].items()):
            print(f"    {cls:20s}: {acc:.4f}")
        print()

        # Map response variants to reference experiments.
        exp_name = {
            "original": "whatcounts_main",
            "explicit_separator": "explicit_separator",
            "xml_wrapped": "xml_wrapping",
            "shuffled": "token_shuffling",
        }.get(result["experiment"], result["experiment"])

        if exp_name not in scores["experiments"]:
            scores["experiments"][exp_name] = {"results": {}}

        row = {
            "avg_accuracy": result["overall_accuracy"],
            "worst_half_class_accuracy": result["worst_half_class_accuracy"],
            "semantic_gap": result["semantic_gap"],
            "range_accuracy_gap": result["range_accuracy_gap"],
            "mean_capped_relative_error": result["mean_capped_relative_error"],
        }
        if exp_name == "token_shuffling":
            row = {
                "shuffled_accuracy": result["overall_accuracy"],
                "semantic_gap": result["semantic_gap"],
            }
        scores["experiments"][exp_name]["results"][result["model"]] = row

    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"Scores written to {output_path}")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
