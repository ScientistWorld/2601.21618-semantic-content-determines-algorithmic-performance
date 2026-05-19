"""
WhatCounts benchmark runner.
Orchestrates data generation, model inference, and evaluation.
"""
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_DOWNLOADS_DIR = os.path.join(_REPO_ROOT, "data", "downloads")
_DEFAULT_HF_HOME = os.path.join(_DEFAULT_DOWNLOADS_DIR, "hf_cache")

from data.dataset import generate_questions, Question, COUNT_RANGES
from eval.evaluator import evaluate_all_experiments


def run_benchmark(
    model_type: str = "api",
    model_name: str = "MiniMax-M2.7",
    questions_output_dir: str = "data/questions",
    responses_output_dir: str = "method/responses",
    api_key: Optional[str] = None,
    local_model_path: Optional[str] = None,
    num_questions_per_range: int = 20,
    seed: int = 42,
    experiment: str = "original",
) -> Dict[str, Any]:
    """
    Run the WhatCounts benchmark.

    Args:
        model_type: "api" or "local"
        model_name: Name of the model to use
        questions_output_dir: Where to save generated questions
        responses_output_dir: Where to save responses
        api_key: API key for API models
        local_model_path: Path to local model
        num_questions_per_range: Questions per count range per class
        seed: Random seed
        experiment: Question variant to run: original, explicit_separator,
            shuffled, or xml_wrapped.

    Returns:
        Dict with benchmark results.
    """
    print(f"\n{'='*60}")
    print(f"WhatCounts Benchmark - Model: {model_name}")
    print(f"{'='*60}\n")

    # Create output directories
    os.makedirs(questions_output_dir, exist_ok=True)
    os.makedirs(responses_output_dir, exist_ok=True)

    # Generate questions
    print("Generating questions...")
    variant_kwargs = {
        "original": {},
        "explicit_separator": {"explicit_separator": True},
        "shuffled": {"shuffle_tokens_flag": True},
        "xml_wrapped": {"xml_wrapped": True},
    }
    if experiment not in variant_kwargs:
        raise ValueError(f"Unknown experiment '{experiment}'. Expected one of {sorted(variant_kwargs)}")

    questions = generate_questions(
        count_ranges=COUNT_RANGES,
        questions_per_range=num_questions_per_range,
        seed=seed,
        **variant_kwargs[experiment],
    )
    print(f"  Generated {len(questions)} questions across {len(set(q.semantic_class for q in questions))} classes")

    # Save questions
    safe_name = model_name.replace("/", "__")
    questions_file = os.path.join(questions_output_dir, f"questions_{experiment}_{safe_name}.json")
    with open(questions_file, "w") as f:
        json.dump([{
            "semantic_class": q.semantic_class,
            "items": q.items,
            "ground_truth": q.ground_truth,
            "items_text": q.items_text,
            "prompt": q.prompt,
            "count_range": q.count_range,
            "question_index": q.question_index,
        } for q in questions], f, indent=2, ensure_ascii=False)
    print(f"  Saved questions to {questions_file}")

    # Run model
    print(f"\nRunning {model_name} on questions...")
    prompts = [q.prompt for q in questions]

    if model_type == "api":
        from method.api_runner import create_api_runner
        runner = create_api_runner(model_name, api_key)
        responses = runner.run(prompts, batch_size=1)
        runner_config = {"type": "api"}
    elif model_type == "local":
        from method.local_runner import create_local_runner
        hf_home = os.environ.get("HF_HOME", _DEFAULT_HF_HOME)
        runner = create_local_runner(
            model_name,
            base_path=local_model_path or _DEFAULT_DOWNLOADS_DIR,
            hf_home=hf_home,
        )
        responses = runner.run(prompts, batch_size=1)
        runner_config = {
            "type": "local",
            "model_path": getattr(runner, "model_path", None),
            "max_input_tokens": getattr(runner, "max_input_tokens", None),
            "max_new_tokens": getattr(runner, "max_new_tokens", None),
            "temperature": getattr(runner, "temperature", None),
        }
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(f"  Got {len(responses)} responses")

    # Save responses
    response_stem = safe_name if experiment == "original" else f"{experiment}_{safe_name}"
    responses_file = os.path.join(responses_output_dir, f"responses_{response_stem}.json")
    with open(responses_file, "w") as f:
        json.dump({
            "model": model_name,
            "experiment": experiment,
            "runner_config": runner_config,
            "questions": [{
                "semantic_class": q.semantic_class,
                "items": q.items,
                "ground_truth": q.ground_truth,
                "items_text": q.items_text,
                "prompt": q.prompt,
                "count_range": q.count_range,
                "question_index": q.question_index,
            } for q in questions],
            "responses": responses,
        }, f, indent=2, ensure_ascii=False)
    print(f"  Saved responses to {responses_file}")

    # Evaluate
    print("\nEvaluating...")
    from eval.parse import compute_accuracy, compute_accuracy_by_range

    q_dicts = [{
        "semantic_class": q.semantic_class,
        "items": q.items,
        "ground_truth": q.ground_truth,
        "items_text": q.items_text,
        "prompt": q.prompt,
        "count_range": q.count_range,
        "question_index": q.question_index,
    } for q in questions]

    # Create Question-like objects for evaluation
    from dataclasses import dataclass
    @dataclass
    class QObj:
        semantic_class: str
        items: list
        ground_truth: int
        items_text: str
        prompt: str
        count_range: str
        question_index: int

    q_objs = [QObj(**q) for q in q_dicts]

    metrics = compute_accuracy(q_objs, responses)
    range_metrics = compute_accuracy_by_range(q_objs, responses)

    print(f"\nResults for {model_name}:")
    print(f"  Overall Accuracy: {metrics['overall_accuracy']:.4f}")
    print(f"  Semantic Gap:     {metrics['semantic_gap']:.4f}")
    print(f"  Per-class accuracy:")
    for cls, acc in sorted(metrics["per_class_accuracy"].items()):
        print(f"    {cls:20s}: {acc:.4f}")

    return {
        "model": model_name,
        "overall_accuracy": metrics["overall_accuracy"],
        "semantic_gap": metrics["semantic_gap"],
        "per_class_accuracy": metrics["per_class_accuracy"],
        "range_metrics": range_metrics,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="WhatCounts benchmark runner")
    parser.add_argument("--model-type", choices=["api", "local"], default="api",
                        help="Type of model to run")
    parser.add_argument("--model-name", default="MiniMax-M2.7",
                        help="Model name (API) or directory (local)")
    parser.add_argument("--api-key", default=None,
                        help="API key (defaults to ANTHROPIC_AUTH_TOKEN env var)")
    parser.add_argument("--local-model-path", default=None,
                        help="Base path for local models")
    parser.add_argument("--questions-per-range", type=int, default=20,
                        help="Questions per count range per semantic class")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--output-dir", default="method",
                        help="Output directory for responses")
    parser.add_argument("--experiment", choices=["original", "explicit_separator", "shuffled", "xml_wrapped"],
                        default="original", help="WhatCounts question variant to run")
    args = parser.parse_args()

    result = run_benchmark(
        model_type=args.model_type,
        model_name=args.model_name,
        api_key=args.api_key,
        local_model_path=args.local_model_path,
        num_questions_per_range=args.questions_per_range,
        seed=args.seed,
        experiment=args.experiment,
        responses_output_dir=os.path.join(args.output_dir, "responses"),
    )

    print(f"\n{'='*60}")
    print("Benchmark complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
