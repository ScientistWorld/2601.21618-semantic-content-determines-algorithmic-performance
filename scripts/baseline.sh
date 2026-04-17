#!/bin/bash
# Run a baseline method from the paper.
#
# WhatCounts is an evaluation benchmark, so "baselines" are simpler
# counting strategies rather than competing methods.
#
# The primary "baseline" is a random/constant-answer baseline to
# demonstrate that the benchmark is non-trivial.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

echo "WhatCounts Baseline Evaluation"
echo "=============================="

# Generate questions
echo "Generating questions..."
python3 << 'PYEOF'
import json
import os
import random
import sys

sys.path.insert(0, "/home/user")
from data.dataset import generate_questions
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

questions = generate_questions(questions_per_range=20, seed=42)
print(f"Generated {len(questions)} questions")

# Random baseline
print("\nRandom baseline (random count 1-20):")
random.seed(42)
random_responses = [str(random.randint(1, 20)) for _ in questions]

from eval.parse import compute_accuracy
q_objs = [QObj(
    semantic_class=q.semantic_class,
    items=q.items,
    ground_truth=q.ground_truth,
    items_text=q.items_text,
    prompt=q.prompt,
    count_range=q.count_range,
    question_index=q.question_index,
) for q in questions]

metrics = compute_accuracy(q_objs, random_responses)
print(f"  Overall accuracy: {metrics['overall_accuracy']:.4f}")
print(f"  Semantic gap: {metrics['semantic_gap']:.4f}")

# Constant baseline (always answer "10")
print("\nConstant baseline (always answer 10):")
const_responses = ["10"] * len(questions)
metrics_const = compute_accuracy(q_objs, const_responses)
print(f"  Overall accuracy: {metrics_const['overall_accuracy']:.4f}")
print(f"  Semantic gap: {metrics_const['semantic_gap']:.4f}")

# Save baseline results
os.makedirs("baseline", exist_ok=True)
with open("baseline/responses_random.json", "w") as f:
    json.dump({
        "model": "random_baseline",
        "questions": [{k: v for k, v in [
            ("semantic_class", q.semantic_class),
            ("items", q.items),
            ("ground_truth", q.ground_truth),
            ("items_text", q.items_text),
            ("prompt", q.prompt),
            ("count_range", q.count_range),
            ("question_index", q.question_index),
        ]} for q in questions],
        "responses": random_responses,
    }, f, indent=2)

print("\nBaseline results saved to baseline/responses_random.json")
PYEOF

echo ""
echo "Baseline evaluation complete."
