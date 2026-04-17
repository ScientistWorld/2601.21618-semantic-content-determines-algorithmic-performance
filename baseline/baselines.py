"""Simple non-LLM baselines for WhatCounts.

These baselines are intentionally weak sanity checks. They produce response
files in the same format as method outputs so the reusable evaluator can score
them without importing method code.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from dataclasses import asdict
from pathlib import Path

from data.dataset import generate_questions


def _range_from_question(count_range: str) -> tuple[int, int]:
    match = re.fullmatch(r"\((\d+),\s*(\d+)\)", count_range)
    if not match:
        raise ValueError(f"Unexpected count_range format: {count_range!r}")
    return int(match.group(1)), int(match.group(2))


def _write_responses(path: Path, model_name: str, questions: list, responses: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(
            {
                "model": model_name,
                "experiment": "original",
                "questions": [asdict(q) for q in questions],
                "responses": responses,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


def build_baselines(questions_per_range: int, seed: int, output_dir: str) -> None:
    questions = generate_questions(questions_per_range=questions_per_range, seed=seed)
    rng = random.Random(seed)

    random_range = []
    midpoint_range = []
    for question in questions:
        low, high = _range_from_question(question.count_range)
        random_range.append(str(rng.randint(low, high)))
        midpoint_range.append(str((low + high) // 2))

    out = Path(output_dir)
    _write_responses(out / "responses_random_range.json", "random_range_baseline", questions, random_range)
    _write_responses(out / "responses_range_midpoint.json", "range_midpoint_baseline", questions, midpoint_range)
    print(f"Wrote {len(questions)} baseline questions to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate WhatCounts baseline response files")
    parser.add_argument("--questions-per-range", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="baseline/responses")
    args = parser.parse_args()

    build_baselines(
        questions_per_range=args.questions_per_range,
        seed=args.seed,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
