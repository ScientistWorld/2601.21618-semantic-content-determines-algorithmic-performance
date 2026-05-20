"""
Response parsing for WhatCounts benchmark.
Extracts the predicted count from model responses.
"""
import re


def parse_count_response(response_text: str) -> int | None:
    """
    Extract a number from the model's response text.

    The paper uses binary correctness — the answer must be the exact count.
    We try to extract the first number from the response.

    Args:
        response_text: The model's text response.

    Returns:
        The extracted integer count, or None if no valid count found.
    """
    if not response_text:
        return None

    # Clean up the response
    text = response_text.strip()

    # Remove thinking blocks (Claude/MiniMax style)
    # Look for content after any thinking sections
    lines = text.split('\n')

    # Try to find a clean number in the text
    # Common patterns: "The answer is 5", "5 items", "there are 5", "answer: 5", etc.
    patterns = [
        # Direct number at start
        r'^(\d+)',
        # "answer is X" patterns
        r'(?:the\s+)?(?:answer|count|number|total|there are|there\'s)\s+(?:is\s+)?(\d+)',
        # "X items/things" patterns
        r'^(\d+)\s+(?:items?|things?|entries?|elements?|objects?|cities?|chemicals?|names?|addresses?|numbers?|symbols?)',
        # Standalone number
        r'(?:^|\s)(\d{1,6})(?:\s|$)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            try:
                num = int(match.group(1))
                if 0 <= num <= 10000:  # Sanity check
                    return num
            except (ValueError, IndexError):
                continue

    # Fallback: find ANY number in the text
    numbers = re.findall(r'\b(\d+)\b', text)
    if numbers:
        # Return the first number that looks reasonable
        for num_str in numbers:
            try:
                num = int(num_str)
                if 1 <= num <= 10000:
                    return num
            except ValueError:
                continue

    return None


def is_correct(response_text: str, ground_truth: int) -> bool:
    """Check if the model's response is correct for the given ground truth."""
    predicted = parse_count_response(response_text)
    if predicted is None:
        return False
    return predicted == ground_truth


def capped_relative_error(response_text: str, ground_truth: int) -> float:
    """Return absolute count error divided by ground truth, capped at 1.0."""
    predicted = parse_count_response(response_text)
    if predicted is None:
        return 1.0
    return min(abs(predicted - ground_truth) / max(ground_truth, 1), 1.0)


def compute_accuracy(questions: list, responses: list) -> dict:
    """
    Compute per-class accuracy and overall accuracy.

    Args:
        questions: List of Question objects.
        responses: List of response strings (aligned with questions).

    Returns:
        Dict with per-class accuracy, overall accuracy, and semantic gap.
    """
    assert len(questions) == len(responses), "Questions and responses must be aligned"

    class_results = {}
    overall_correct = 0
    overall_total = 0
    relative_error_total = 0.0

    for q, response in zip(questions, responses):
        correct = is_correct(response, q.ground_truth)

        if q.semantic_class not in class_results:
            class_results[q.semantic_class] = {"correct": 0, "total": 0}
        class_results[q.semantic_class]["correct"] += int(correct)
        class_results[q.semantic_class]["total"] += 1

        overall_correct += int(correct)
        overall_total += 1
        relative_error_total += capped_relative_error(response, q.ground_truth)

    # Compute per-class accuracy
    class_accuracy = {}
    for cls, res in class_results.items():
        class_accuracy[cls] = res["correct"] / res["total"] if res["total"] > 0 else 0.0

    # Compute semantic gap
    if class_accuracy:
        semantic_gap = max(class_accuracy.values()) - min(class_accuracy.values())
    else:
        semantic_gap = 0.0

    overall_accuracy = overall_correct / overall_total if overall_total > 0 else 0.0

    return {
        "overall_accuracy": overall_accuracy,
        "semantic_gap": semantic_gap,
        "mean_capped_relative_error": (
            relative_error_total / overall_total if overall_total > 0 else 0.0
        ),
        "per_class_accuracy": class_accuracy,
        "per_class_details": class_results,
        "total_questions": overall_total,
    }


def compute_accuracy_by_range(questions: list, responses: list) -> dict:
    """Compute accuracy broken down by count range."""
    range_results = {}

    for q, response in zip(questions, responses):
        correct = is_correct(response, q.ground_truth)
        key = q.count_range

        if key not in range_results:
            range_results[key] = {}
        if q.semantic_class not in range_results[key]:
            range_results[key][q.semantic_class] = {"correct": 0, "total": 0}
        range_results[key][q.semantic_class]["correct"] += int(correct)
        range_results[key][q.semantic_class]["total"] += 1

    # Convert to accuracy
    range_accuracy = {}
    for range_key, classes in range_results.items():
        range_accuracy[range_key] = {}
        for cls, res in classes.items():
            range_accuracy[range_key][cls] = res["correct"] / res["total"] if res["total"] > 0 else 0.0

    return range_accuracy
