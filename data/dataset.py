"""Dataset generation for the WhatCounts benchmark."""
import json
import random
from dataclasses import dataclass, asdict
from typing import Dict, List

from data.generators import get_all_generators, shuffle_tokens


@dataclass
class Question:
    """A single counting question."""
    semantic_class: str
    items: List[str]
    ground_truth: int
    items_text: str  # pipe-separated list
    prompt: str       # full prompt
    count_range: str  # e.g., "(7, 17)"
    question_index: int  # index within this range/class


# Count ranges from the paper's official WhatCounts configuration.
COUNT_RANGES = [
    (7, 17),
    (85, 115),
    (550, 650),
    (950, 1050),
]

# Use seed 42 like the paper
DEFAULT_SEED = 42
RANDOM_SEEDS = list(range(42, 62))  # 20 different seeds for 20 questions per range


def generate_prompt(
    items: List[str],
    semantic_class: str,
    field_name: str | None = None,
    separator: str = "|",
    explicit_separator: bool = False,
    shuffle_tokens_flag: bool = False,
    xml_wrapped: bool = False,
    seed: int | None = None,
) -> tuple[str, str]:
    """Generate the prompt text for a counting question."""
    if shuffle_tokens_flag:
        processed_items = [shuffle_tokens(item, seed=seed) for item in items]
    else:
        processed_items = items

    if xml_wrapped:
        processed_items = [f"<item>{item}</item>" for item in processed_items]

    items_text = f" {separator} ".join(processed_items)

    if field_name is None:
        field_name = semantic_class

    if explicit_separator:
        prompt = f"{items_text} How many {field_name} separated by '{separator}' are above?"
    else:
        prompt = f"{items_text} How many {field_name} are above?"

    return items_text, prompt


def generate_questions(
    semantic_classes: List[str] = None,
    count_ranges: List = None,
    questions_per_range: int = 20,
    explicit_separator: bool = False,
    shuffle_tokens_flag: bool = False,
    xml_wrapped: bool = False,
    seed: int = DEFAULT_SEED,
    data_dir: str = None,
) -> List[Question]:
    """
    Generate WhatCounts questions.

    Args:
        semantic_classes: List of semantic class names to generate for.
        count_ranges: List of (min, max) count tuples.
        questions_per_range: Number of questions per class/range combination.
        explicit_separator: Whether to mention separator explicitly in prompt.
        shuffle_tokens_flag: Whether to shuffle tokens within items.
        xml_wrapped: Whether to wrap each item as <item>...</item> before counting.
        seed: Random seed for reproducibility.
        data_dir: Optional path to additional data files.

    Returns:
        List of Question objects.
    """
    if semantic_classes is None:
        semantic_classes = ["addresses", "chemicals", "cities", "names", "phone numbers", "symbols"]
    if count_ranges is None:
        count_ranges = COUNT_RANGES

    generators = get_all_generators()
    rng = random.Random(seed)

    questions = []

    for cls_name in semantic_classes:
        if cls_name not in generators:
            print(f"Warning: unknown semantic class '{cls_name}', skipping")
            continue
        gen = generators[cls_name]

        for count_range in count_ranges:
            min_count, max_count = count_range
            range_str = f"({min_count}, {max_count})"

            for q_idx in range(questions_per_range):
                # Use different seed for each question
                q_seed = seed + q_idx + (semantic_classes.index(cls_name) * 100) + (count_ranges.index(count_range) * 1000)

                # Sample a count within the range
                count = rng.randint(min_count, max_count)

                # Sample items
                items = gen.sample(count, seed=q_seed)

                # Generate prompt
                items_text, prompt = generate_prompt(
                    items, cls_name,
                    explicit_separator=explicit_separator,
                    shuffle_tokens_flag=shuffle_tokens_flag,
                    xml_wrapped=xml_wrapped,
                    seed=q_seed
                )

                question = Question(
                    semantic_class=cls_name,
                    items=items,
                    ground_truth=count,
                    items_text=items_text,
                    prompt=prompt,
                    count_range=range_str,
                    question_index=q_idx,
                )
                questions.append(question)

    return questions


def save_questions(questions: List[Question], output_path: str):
    """Save questions to a JSON file."""
    data = []
    for q in questions:
        data.append(asdict(q))

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(questions)} questions to {output_path}")


def load_questions(input_path: str) -> List[Question]:
    """Load questions from a JSON file."""
    with open(input_path) as f:
        data = json.load(f)

    questions = []
    for item in data:
        q = Question(**item)
        questions.append(q)
    return questions


def generate_all_variants(seed: int = DEFAULT_SEED, data_dir: str = None) -> Dict[str, List[Question]]:
    """Generate all question variants (original, explicit separator, shuffled)."""
    output = {}

    # Original counting task
    output["original"] = generate_questions(
        seed=seed, data_dir=data_dir
    )

    # Explicit separator variant
    output["explicit_separator"] = generate_questions(
        explicit_separator=True,
        seed=seed, data_dir=data_dir
    )

    # Token-shuffled variant
    output["shuffled"] = generate_questions(
        shuffle_tokens_flag=True,
        seed=seed, data_dir=data_dir
    )

    # Aggregation with explicit item boundaries.
    output["xml_wrapped"] = generate_questions(
        xml_wrapped=True,
        seed=seed, data_dir=data_dir
    )

    return output


if __name__ == "__main__":
    # Generate and save the main question set
    questions = generate_questions()
    save_questions(questions, "data/whatcounts_questions.json")
    print(f"Generated {len(questions)} questions total")
