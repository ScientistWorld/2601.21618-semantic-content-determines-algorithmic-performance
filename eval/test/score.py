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


SPLIT_NAME = "test"
SPLIT_SEED = "whatcounts-eval-split-v1"
TRAIN_SCORES_PATH = "scoring/scores_train.json"


@dataclass
class Question:
    semantic_class: str
    items: list
    ground_truth: int
    items_text: str
    prompt: str
    count_range: str
    question_index: int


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


def stable_question_key(question: dict, index: int) -> str:
    """Build a deterministic key that remains stable across response files."""
    payload = {
        "semantic_class": question.get("semantic_class"),
        "count_range": question.get("count_range"),
        "question_index": question.get("question_index", index),
        "ground_truth": question.get("ground_truth"),
        "prompt": question.get("prompt"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f"{SPLIT_SEED}:{encoded}".encode("utf-8")).hexdigest()


def slice_indices(questions: list[dict], split_name: str) -> list[int]:
    """
    Select a stratified half of the questions.

    Within each semantic-class/count-range cell, examples are ordered by a stable
    hash and alternated between train and test. This keeps the slices close in
    size and class/range balance without depending on the generation order.
    """
    grouped: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    for index, question in enumerate(questions):
        key = (
            str(question.get("semantic_class", "")),
            str(question.get("count_range", "")),
        )
        grouped[key].append((stable_question_key(question, index), index))

    parity = 0 if split_name == "train" else 1
    selected: list[int] = []
    for items in grouped.values():
        for rank, (_, index) in enumerate(sorted(items)):
            if rank % 2 == parity:
                selected.append(index)
    return sorted(selected)


def compute_metrics(questions: Iterable[Question], responses: Iterable[str]) -> dict:
    """Compute exact-count accuracy and semantic-class accuracy gap."""
    class_results: dict[str, dict[str, int]] = {}
    total = 0
    correct_total = 0

    for question, response in zip(questions, responses):
        correct = is_correct(response, question.ground_truth)
        bucket = class_results.setdefault(question.semantic_class, {"correct": 0, "total": 0})
        bucket["correct"] += int(correct)
        bucket["total"] += 1
        correct_total += int(correct)
        total += 1

    per_class = {
        name: values["correct"] / values["total"] if values["total"] else 0.0
        for name, values in class_results.items()
    }
    semantic_gap = max(per_class.values()) - min(per_class.values()) if per_class else 0.0
    avg_accuracy = correct_total / total if total else 0.0
    return {
        "avg_accuracy": round(avg_accuracy, 4),
        "semantic_gap": round(semantic_gap, 4),
        "per_class_accuracy": {name: round(value, 4) for name, value in per_class.items()},
        "total_questions": total,
    }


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
    if len(questions) != len(responses):
        raise ValueError(
            f"{response_file} has {len(questions)} questions but {len(responses)} responses"
        )

    indices = slice_indices(questions, SPLIT_NAME)
    sliced_questions = [Question(**questions[index]) for index in indices]
    sliced_responses = [responses[index] for index in indices]
    metrics = compute_metrics(sliced_questions, sliced_responses)

    filename = os.path.basename(response_file)
    match = re.match(r"responses_(.+)\.json", filename)
    model = data.get("model") or (match.group(1) if match else "unknown")
    raw_experiment = data.get("experiment", "original")
    exp_name = experiment_name(raw_experiment)

    row = {
        "avg_accuracy": metrics["avg_accuracy"],
        "semantic_gap": metrics["semantic_gap"],
        "slice": SPLIT_NAME,
        "total_questions": metrics["total_questions"],
    }
    return exp_name, model, row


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
            print(f"Skipping {response_file}: no questions")
            continue

        exp_name, model, row = result
        entry = (exp_name, model)
        if expected_entries is not None and entry not in expected_entries:
            continue

        scores["experiments"].setdefault(exp_name, {"results": {}})
        scores["experiments"][exp_name]["results"][model] = row
        seen_entries.add(entry)
        print(
            f"{exp_name:20s} {model:24s} "
            f"acc={row['avg_accuracy']:.4f} gap={row['semantic_gap']:.4f} n={row['total_questions']}"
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
