"""Compatibility evaluation orchestrator for WhatCounts benchmark.

The authoritative scorer is :mod:`eval.score`, which aligns response artifacts
against the fixed official question manifest before reading labels.  This
module keeps the older ``evaluate_all_experiments`` API available without
reintroducing label leakage from method-produced question JSON.
"""
import glob
import json
import os
from typing import Any, Dict

from eval.parse import compute_accuracy, compute_accuracy_by_range
from eval.score import evaluate_response_file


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
    """Evaluate all response files using the manifest-based scorer.

    ``method_dir`` may point either at ``method/responses`` or at ``method``.
    The output mirrors ``eval/score.py`` so future agents get the same scores
    regardless of which evaluator entry point they call.
    """
    responses_dir = method_dir
    if os.path.isdir(os.path.join(method_dir, "responses")):
        responses_dir = os.path.join(method_dir, "responses")

    response_files = sorted(glob.glob(os.path.join(responses_dir, "responses_*.json")))
    scores = {"experiments": {}}
    experiments_found = []

    for response_file in response_files:
        result = evaluate_response_file(response_file)
        if result is None or "skip_reason" in result:
            continue

        exp_name = {
            "original": "whatcounts_main",
            "explicit_separator": "explicit_separator",
            "xml_wrapped": "xml_wrapping",
            "shuffled": "token_shuffling",
        }.get(result["experiment"], result["experiment"])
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
        scores["experiments"].setdefault(exp_name, {"results": {}})
        scores["experiments"][exp_name]["results"][result["model"]] = row
        experiments_found.append(f"{exp_name}:{result['model']}")

    # Write output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"Evaluation complete. Wrote results to {output_path}")
    print(f"Experiments evaluated: {experiments_found}")

    return scores
