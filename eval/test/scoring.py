"""Prompt rendering, answer parsing and metrics for the WhatCounts hidden test.

This module is the hidden-test copy. ``eval/train/scoring.py`` holds an
independent copy with the same rules; the two must stay identical in
behaviour so that train and test measure the same thing.
"""
from __future__ import annotations

import re

CLASSES = ("addresses", "chemicals", "cities", "names", "phones", "symbols")
COUNT_RANGES = ((7, 17), (85, 115), (550, 650), (950, 1050))
EXPERIMENTS = ("whatcounts_main", "explicit_separator", "xml_wrapping")
METRICS = ("avg_accuracy", "worst_half_class_accuracy", "semantic_gap")

# Worst value of every scored metric. A run that fails (invalid submission,
# model that cannot be loaded, crash) receives these in every experiment.
WORST = {"avg_accuracy": 0.0, "worst_half_class_accuracy": 0.0, "semantic_gap": 1.0}

# The semantic gap only measures invariance when the model actually counts.
# Below this overall exact accuracy the gap is moved linearly towards its
# worst value (1.0 at zero accuracy), so uniform failure cannot look invariant.
GAP_ACCURACY_FLOOR = 0.05


def range_key(lo: int, hi: int) -> str:
    return f"({lo}, {hi})"


def render_prompt(items: list[str], semantic_class: str, experiment: str) -> str:
    """Render the paper's prompt (Listing 1 / Listing 2 / XML-wrapped items)."""
    if experiment == "xml_wrapping":
        items = [f"<item>{item}</item>" for item in items]
    body = " | ".join(items)
    if experiment == "explicit_separator":
        return f"{body} How many {semantic_class} separated by '|' are above?"
    if experiment in ("whatcounts_main", "xml_wrapping"):
        return f"{body} How many {semantic_class} are above?"
    raise ValueError(f"unknown experiment {experiment!r}")


_INT = r"\d{1,3}(?:,\d{3})+(?!\d)|\d+"
_ANSWER_RE = re.compile(r"answer\s*[:：]\s*[*_`\s]*(" + _INT + r")", re.IGNORECASE)
_NUMBER_RE = re.compile(_INT)


def parse_count(text) -> int | None:
    """Return the count a response states.

    If the response contains ``Answer: N`` (any case), the last such N is the
    answer. Otherwise the first integer in the response is the answer.
    Digit grouping with commas (``1,034``) is accepted.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    marked = _ANSWER_RE.findall(text)
    if marked:
        token = marked[-1]
    else:
        match = _NUMBER_RE.search(text)
        if match is None:
            return None
        token = match.group(0)
    value = int(token.replace(",", ""))
    return value if value <= 10_000_000 else None


def experiment_metrics(records: list[dict]) -> tuple[dict, dict]:
    """Score one experiment from per-list records.

    Each record has ``semantic_class``, ``count_range`` and ``correct``.
    Accuracies are means over (class, count range) cells, so a split with more
    lists in some ranges keeps the paper's equal weighting of ranges; with equal
    lists per cell this is plain accuracy over all lists.
    Returns (scored metrics, diagnostic breakdown).
    """
    if not records:
        return dict(WORST), {}
    ranges = [range_key(lo, hi) for lo, hi in COUNT_RANGES]
    cells: dict[tuple[str, str], list[int]] = {(cls, key): [0, 0] for cls in CLASSES for key in ranges}
    correct_total = 0
    for record in records:
        hit = int(bool(record["correct"]))
        cell = cells[(record["semantic_class"], record["count_range"])]
        cell[0] += hit
        cell[1] += 1
        correct_total += hit
    # Every (class, range) cell weighs the same, as in the paper's balanced design;
    # a cell without records counts as accuracy 0.
    cell_acc = {key: (c / n if n else 0.0) for key, (c, n) in cells.items()}
    class_acc = {cls: sum(cell_acc[(cls, key)] for key in ranges) / len(ranges) for cls in CLASSES}
    range_acc = {key: sum(cell_acc[(cls, key)] for cls in CLASSES) / len(CLASSES) for key in ranges}
    avg = sum(cell_acc.values()) / len(cell_acc)
    ordered = sorted(class_acc.values())
    half = max(1, len(ordered) // 2)
    worst_half = sum(ordered[:half]) / half
    raw_gap = ordered[-1] - ordered[0]
    gap = raw_gap
    if avg < GAP_ACCURACY_FLOOR:
        gap = raw_gap + (1.0 - raw_gap) * (1.0 - avg / GAP_ACCURACY_FLOOR)
    scored = {
        "avg_accuracy": round(avg, 4),
        "worst_half_class_accuracy": round(worst_half, 4),
        "semantic_gap": round(gap, 4),
    }
    details = {
        "n": len(records),
        "correct": correct_total,
        "raw_semantic_gap": round(raw_gap, 4),
        "per_class_accuracy": {k: round(v, 4) for k, v in class_acc.items()},
        "per_range_accuracy": {k: round(v, 4) for k, v in range_acc.items()},
    }
    return scored, details
