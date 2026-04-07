"""
Evaluation orchestrator for WhatCounts benchmark.
Computes metrics and writes scores.json.
"""
import json
import os
from pathlib import Path
from typing import Dict, Any

from eval.parse import compute_accuracy, compute_accuracy_by_range


def load_reference(path: str = "scoring/reference.json") -> dict:
    """Load the reference.json file."""
    with open(path) as f:
        return json.load(f)


def load_responses(method_dir: str, experiment_name: str) -> Dict[str, list]:
    """
    Load model responses for a given experiment.

    Expected structure:
        method_dir/
            responses_<experiment_name>.json
        Each file contains: {"questions": [...], "responses": [...]}

    Returns:
        Dict mapping question_id/index to response text.
    """
    response_file = os.path.join(method_dir, f"responses_{experiment_name}.json")
    if not os.path.exists(response_file):
        return {}

    with open(response_file) as f:
        data = json.load(f)

    # Build a mapping
    responses = {}
    for i, (q, r) in enumerate(zip(data.get("questions", []), data.get("responses", []))):
        responses[i] = {
            "question": q,
            "response": r
        }
    return responses


def evaluate_experiment(
    questions: list,
    responses: list,
    experiment_name: str,
    reference: dict = None,
) -> Dict[str, Any]:
    """
    Evaluate a single experiment and return metrics.

    Args:
        questions: List of Question objects.
        responses: List of response strings.
        experiment_name: Name of the experiment.
        reference: Optional reference.json dict for comparison.

    Returns:
        Dict of computed metrics.
    """
    metrics = compute_accuracy(questions, responses)
    range_metrics = compute_accuracy_by_range(questions, responses)

    result = {
        "overall_accuracy": round(metrics["overall_accuracy"], 4),
        "semantic_gap": round(metrics["semantic_gap"], 4),
        "per_class_accuracy": {k: round(v, 4) for k, v in metrics["per_class_accuracy"].items()},
        "total_questions": metrics["total_questions"],
    }

    if reference:
        ref_exp = reference.get("experiments", {}).get(experiment_name, {})
        if ref_exp:
            primary = ref_exp.get("primary_metric", "overall_accuracy")
            if primary == "semantic_gap":
                result["primary_metric_value"] = result["semantic_gap"]
            else:
                result["primary_metric_value"] = result["overall_accuracy"]

    return result


def evaluate_all_experiments(
    method_dir: str,
    output_path: str = "scoring/scores.json",
    reference_path: str = "scoring/reference.json",
) -> Dict[str, Any]:
    """
    Evaluate all experiments found in the method directory.

    Looks for response files matching patterns and evaluates each.
    Writes results to scoring/scores.json.
    """
    reference = None
    if os.path.exists(reference_path):
        with open(reference_path) as f:
            reference = json.load(f)

    results = {}
    experiments_found = []

    # Find all response files
    if os.path.exists(method_dir):
        for fname in os.listdir(method_dir):
            if fname.startswith("responses_") and fname.endswith(".json"):
                exp_name = fname[len("responses_"):-len(".json")]

                fpath = os.path.join(method_dir, fname)
                with open(fpath) as f:
                    data = json.load(f)

                questions = data.get("questions", [])
                responses = data.get("responses", [])

                if not questions:
                    continue

                # Convert dict questions back to Question objects if needed
                from dataclasses import dataclass
                @dataclass
                class Question:
                    semantic_class: str
                    items: list
                    ground_truth: int
                    items_text: str
                    prompt: str
                    count_range: str
                    question_index: int

                q_objs = []
                for q in questions:
                    if isinstance(q, dict):
                        q_objs.append(Question(**q))
                    else:
                        q_objs.append(q)

                exp_result = evaluate_experiment(q_objs, responses, exp_name, reference)
                results[exp_name] = exp_result
                experiments_found.append(exp_name)

    # Structure results like reference.json
    scores = {"experiments": results}

    # Write output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"Evaluation complete. Wrote results to {output_path}")
    print(f"Experiments evaluated: {experiments_found}")

    return scores
