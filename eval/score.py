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

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.parse import compute_accuracy, compute_accuracy_by_range


@dataclass
class QObj:
    semantic_class: str
    items: list
    ground_truth: int
    items_text: str
    prompt: str
    count_range: str
    question_index: int


def evaluate_response_file(resp_file: str) -> dict:
    """Evaluate a single response file."""
    with open(resp_file) as f:
        data = json.load(f)

    questions = data.get("questions", [])
    responses = data.get("responses", [])

    if not questions:
        return None

    # Parse questions
    q_objs = [QObj(**q) for q in questions]

    # Evaluate
    metrics = compute_accuracy(q_objs, responses)
    range_metrics = compute_accuracy_by_range(q_objs, responses)

    # Extract model name
    fname = os.path.basename(resp_file)
    match = re.match(r'responses_(.+)\.json', fname)
    model_name = data.get("model") or (match.group(1) if match else "unknown")
    experiment = data.get("experiment", "original")

    return {
        "model": model_name,
        "experiment": experiment,
        "overall_accuracy": round(metrics["overall_accuracy"], 4),
        "semantic_gap": round(metrics["semantic_gap"], 4),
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
            "semantic_gap": result["semantic_gap"],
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
