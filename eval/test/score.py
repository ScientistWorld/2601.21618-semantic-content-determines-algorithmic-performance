#!/usr/bin/env python3
"""
Held-out test-slice scorer for WhatCounts.

This script mirrors eval/score.py's command-line contract:
    python eval/test/score.py [responses_dir] [output_path]

When scoring/scores_train.json exists, the test slice scores exactly the same
experiment/model entries found there. Otherwise it falls back to all response
files on disk for standalone syntax-compatible use.
"""
import glob
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.dataset import COUNT_RANGES, generate_prompt, load_official_questions


SPLIT_NAME = "test"
VISIBLE_TRAIN_SPLIT_SEED = "whatcounts-visible-train-v2"
TEST_SPLIT_SEED = "whatcounts-heldout-test-v2"
TRAIN_BUCKETS = {0, 1}
SPLIT_MODULUS = 5
TRAIN_SCORES_PATH = "scoring/scores_train.json"
FULL_BENCHMARK_CLASSES = ["addresses", "chemicals", "cities", "names", "phones", "symbols"]
FULL_QUESTIONS_PER_RANGE = 20


@dataclass
class Question:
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


def _variant_question(base: Question, experiment: str) -> Question:
    kwargs = {
        "original": {},
        "explicit_separator": {"explicit_separator": True},
        "xml_wrapped": {"xml_wrapped": True},
        "shuffled": {"shuffle_tokens_flag": True, "seed": 42 + base.question_index},
    }.get(experiment, {})
    items_text, prompt = generate_prompt(base.items, base.semantic_class, **kwargs)
    return Question(
        semantic_class=base.semantic_class,
        items=base.items,
        ground_truth=base.ground_truth,
        items_text=items_text,
        prompt=prompt,
        count_range=base.count_range,
        question_index=base.question_index,
    )


def fixed_questions(response_questions: list[dict], experiment: str) -> list[Question]:
    """Align response metadata to labels from the tracked official manifest."""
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
        base = Question(**question.__dict__)
        fixed = _variant_question(base, experiment)
        lookup[(fixed.semantic_class, fixed.count_range, fixed.question_index)] = fixed

    aligned = []
    seen_keys = set()
    for question in response_questions:
        key = (
            _normalize_class(question["semantic_class"]),
            question["count_range"],
            int(question["question_index"]),
        )
        if key in seen_keys:
            raise ValueError(f"duplicate benchmark question key {key}")
        seen_keys.add(key)
        if key not in lookup:
            raise ValueError(f"question key {key} is not in the fixed benchmark manifest")
        aligned.append(lookup[key])
    return aligned


def coverage_error(response_questions: list[dict], responses: list[str]) -> str | None:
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


def question_to_dict(question: Question) -> dict:
    return {
        "semantic_class": question.semantic_class,
        "items": question.items,
        "ground_truth": question.ground_truth,
        "items_text": question.items_text,
        "prompt": question.prompt,
        "count_range": question.count_range,
        "question_index": question.question_index,
    }


def parse_count_response(response_text: str) -> int | None:
    """Extract the first plausible exact-count integer from a response."""
    if not response_text:
        return None

    text = response_text.strip()
    patterns = [
        r"^(\d+)",
        r"(?:the\s+)?(?:answer|count|number|total|there are|there's)\s+(?:is\s+)?(\d+)",
        r"^(\d+)\s+(?:items?|things?|entries?|elements?|objects?|cities?|chemicals?|names?|addresses?|numbers?|symbols?)",
        r"(?:^|\s)(\d{1,6})(?:\s|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            try:
                value = int(match.group(1))
            except (ValueError, IndexError):
                continue
            if 0 <= value <= 10000:
                return value

    for value_text in re.findall(r"\b(\d+)\b", text):
        try:
            value = int(value_text)
        except ValueError:
            continue
        if 1 <= value <= 10000:
            return value
    return None


def is_correct(response_text: str, ground_truth: int) -> bool:
    """Return whether the parsed response exactly matches the ground truth."""
    predicted = parse_count_response(response_text)
    return predicted is not None and predicted == ground_truth


def capped_relative_error(response_text: str, ground_truth: int) -> float:
    """Return per-question relative count error capped at 1.0."""
    predicted = parse_count_response(response_text)
    if predicted is None:
        return 1.0
    return min(abs(predicted - ground_truth) / max(ground_truth, 1), 1.0)


def stable_question_key(question: dict, index: int, seed: str) -> str:
    """Build a deterministic key that remains stable across response files."""
    payload = {
        "semantic_class": question.get("semantic_class"),
        "count_range": question.get("count_range"),
        "question_index": question.get("question_index", index),
        "ground_truth": question.get("ground_truth"),
        "prompt": question.get("prompt"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f"{seed}:{encoded}".encode("utf-8")).hexdigest()


def visible_train_indices(questions: list[dict]) -> set[int]:
    """Reconstruct the public train slice so held-out scoring can exclude it."""
    grouped: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for index, question in enumerate(questions):
        key = (
            str(question.get("semantic_class", "")),
            str(question.get("count_range", "")),
        )
        grouped[key].append((stable_question_key(question, index, VISIBLE_TRAIN_SPLIT_SEED), index))

    selected: set[int] = set()
    for items in grouped.values():
        for rank, (_, index) in enumerate(sorted(items)):
            if rank % SPLIT_MODULUS in TRAIN_BUCKETS:
                selected.add(index)
    return selected


def test_indices(questions: list[dict]) -> list[int]:
    """
    Select a held-out stratified slice that is disjoint from visible train.

    The visible train scorer exposes its own 40% slice. Test excludes those
    examples, then takes a separately hashed 40% slice from each
    semantic-class/count-range cell. The remaining examples are an unused buffer,
    so held-out scoring is not simply the obvious complement of train.
    """
    train_members = visible_train_indices(questions)
    grouped: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for index, question in enumerate(questions):
        if index in train_members:
            continue
        key = (
            str(question.get("semantic_class", "")),
            str(question.get("count_range", "")),
        )
        grouped[key].append((stable_question_key(question, index, TEST_SPLIT_SEED), index))

    selected: list[int] = []
    for items in grouped.values():
        target = min(len(items), max(1, round(len(items) * 2 / 3)))
        selected.extend(index for _, index in sorted(items)[:target])
    return sorted(selected)


def compute_metrics(questions: Iterable[Question], responses: Iterable[str]) -> dict:
    """Compute exact-count accuracy plus class/range robustness metrics."""
    class_results: dict[str, dict[str, int]] = {}
    range_results: dict[str, dict[str, int]] = {}
    total = 0
    correct_total = 0
    relative_error_total = 0.0

    for question, response in zip(questions, responses):
        correct = is_correct(response, question.ground_truth)
        bucket = class_results.setdefault(question.semantic_class, {"correct": 0, "total": 0})
        bucket["correct"] += int(correct)
        bucket["total"] += 1
        range_bucket = range_results.setdefault(question.count_range, {"correct": 0, "total": 0})
        range_bucket["correct"] += int(correct)
        range_bucket["total"] += 1
        correct_total += int(correct)
        relative_error_total += capped_relative_error(response, question.ground_truth)
        total += 1

    per_class = {
        name: values["correct"] / values["total"] if values["total"] else 0.0
        for name, values in class_results.items()
    }
    per_range = {
        name: values["correct"] / values["total"] if values["total"] else 0.0
        for name, values in range_results.items()
    }
    class_values = sorted(per_class.values())
    semantic_gap = max(class_values) - min(class_values) if class_values else 0.0
    bottom_count = max(1, len(class_values) // 2) if class_values else 0
    worst_half_class_accuracy = (
        sum(class_values[:bottom_count]) / bottom_count if bottom_count else 0.0
    )
    range_accuracy_gap = max(per_range.values()) - min(per_range.values()) if per_range else 0.0
    avg_accuracy = correct_total / total if total else 0.0
    mean_capped_relative_error = relative_error_total / total if total else 0.0
    return {
        "avg_accuracy": round(avg_accuracy, 4),
        "worst_half_class_accuracy": round(worst_half_class_accuracy, 4),
        "semantic_gap": round(semantic_gap, 4),
        "range_accuracy_gap": round(range_accuracy_gap, 4),
        "mean_capped_relative_error": round(mean_capped_relative_error, 4),
        "per_class_accuracy": {name: round(value, 4) for name, value in per_class.items()},
        "per_range_accuracy": {name: round(value, 4) for name, value in per_range.items()},
        "total_questions": total,
    }


def question_from_dict(question: dict) -> Question:
    """Construct a Question while tolerating extra metadata fields."""
    return Question(
        semantic_class=question["semantic_class"],
        items=question["items"],
        ground_truth=question["ground_truth"],
        items_text=question["items_text"],
        prompt=question["prompt"],
        count_range=question["count_range"],
        question_index=question["question_index"],
    )


def experiment_name(raw_experiment: str) -> str:
    """Map response-file experiment labels to reference.json experiment names."""
    return {
        "original": "whatcounts_main",
        "explicit_separator": "explicit_separator",
        "xml_wrapped": "xml_wrapping",
        "shuffled": "token_shuffling",
    }.get(raw_experiment, raw_experiment)


def train_score_entries(path: str) -> set[tuple[str, str]] | None:
    """Return experiment/model entries from scores_train.json, if present."""
    if not os.path.exists(path):
        return None

    with open(path) as handle:
        train_scores = json.load(handle)

    entries: set[tuple[str, str]] = set()
    for exp_name, exp_data in train_scores.get("experiments", {}).items():
        for model in exp_data.get("results", {}):
            entries.add((exp_name, model))
    return entries


def evaluate_response_file(response_file: str) -> tuple[str, str, dict] | None:
    """Evaluate one response JSON on the held-out test slice."""
    with open(response_file) as handle:
        data = json.load(handle)

    questions = data.get("questions", [])
    responses = data.get("responses", [])
    if not questions:
        return None
    incomplete = coverage_error(questions, responses)
    if incomplete:
        return None

    filename = os.path.basename(response_file)
    match = re.match(r"responses_(.+)\.json", filename)
    model = data.get("model") or (match.group(1) if match else "unknown")
    raw_experiment = data.get("experiment", "original")
    exp_name = experiment_name(raw_experiment)

    aligned_questions = fixed_questions(questions, raw_experiment)
    split_input = [question_to_dict(question) for question in aligned_questions]
    indices = test_indices(split_input)
    sliced_questions = [aligned_questions[index] for index in indices]
    sliced_responses = [responses[index] for index in indices]
    metrics = compute_metrics(sliced_questions, sliced_responses)

    row = {
        "avg_accuracy": metrics["avg_accuracy"],
        "worst_half_class_accuracy": metrics["worst_half_class_accuracy"],
        "semantic_gap": metrics["semantic_gap"],
        "range_accuracy_gap": metrics["range_accuracy_gap"],
        "mean_capped_relative_error": metrics["mean_capped_relative_error"],
    }
    return exp_name, model, row, metrics["total_questions"]


def main() -> None:
    responses_dir = sys.argv[1] if len(sys.argv) > 1 else "method/responses"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "scoring/scores_test.json"

    print("WhatCounts Held-Out Test Evaluation")
    print("=" * 50)
    print(f"Responses dir: {responses_dir}")
    print(f"Output path: {output_path}")
    print()

    expected_entries = train_score_entries(TRAIN_SCORES_PATH)
    response_files = sorted(glob.glob(os.path.join(responses_dir, "responses_*.json")))
    if not response_files:
        print(f"No response files found in {responses_dir}")
        sys.exit(1)

    scores = {"slice": SPLIT_NAME, "experiments": {}}
    seen_entries: set[tuple[str, str]] = set()
    for response_file in response_files:
        result = evaluate_response_file(response_file)
        if result is None:
            print(f"Skipping {response_file}: incomplete or empty benchmark artifact")
            continue

        exp_name, model, row, total_questions = result
        entry = (exp_name, model)
        if expected_entries is not None and entry not in expected_entries:
            continue

        scores["experiments"].setdefault(exp_name, {"results": {}})
        scores["experiments"][exp_name]["results"][model] = row
        seen_entries.add(entry)
        print(
            f"{exp_name:20s} {model:24s} "
            f"acc={row['avg_accuracy']:.4f} worst_half={row['worst_half_class_accuracy']:.4f} "
            f"sem_gap={row['semantic_gap']:.4f} range_gap={row['range_accuracy_gap']:.4f} "
            f"rel_err={row['mean_capped_relative_error']:.4f} "
            f"n={total_questions}"
        )

    if expected_entries is not None:
        missing = sorted(expected_entries - seen_entries)
        if missing:
            formatted = ", ".join(f"{exp}/{model}" for exp, model in missing)
            raise SystemExit(f"Missing response files for train-scored entries: {formatted}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(scores, handle, indent=2)
    print(f"Scores written to {output_path}")


if __name__ == "__main__":
    main()
