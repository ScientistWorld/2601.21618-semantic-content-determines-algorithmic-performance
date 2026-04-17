"""Dataset generation for the WhatCounts benchmark."""
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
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
OFFICIAL_QUESTIONS_PATH = Path(__file__).with_name("official_questions.json")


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
    use_official: bool = True,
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
        use_official: Use the paper's released/generated question artifacts for
            the main benchmark when available. Synthetic generators are only a
            fallback or used for ablation variants not present in the artifact.

    Returns:
        List of Question objects.
    """
    if count_ranges is None:
        count_ranges = COUNT_RANGES

    official_path = Path(data_dir) / "official_questions.json" if data_dir else OFFICIAL_QUESTIONS_PATH
    if use_official and official_path.exists():
        official_questions = load_official_questions(
            input_path=str(official_path),
            semantic_classes=semantic_classes,
            count_ranges=count_ranges,
            questions_per_range=questions_per_range,
        )
        if not explicit_separator and not shuffle_tokens_flag and not xml_wrapped:
            return official_questions

        transformed = []
        for q in official_questions:
            variant_seed = seed + q.question_index
            items_text, prompt = generate_prompt(
                q.items,
                q.semantic_class,
                explicit_separator=explicit_separator,
                shuffle_tokens_flag=shuffle_tokens_flag,
                xml_wrapped=xml_wrapped,
                seed=variant_seed,
            )
            transformed.append(Question(
                semantic_class=q.semantic_class,
                items=q.items,
                ground_truth=q.ground_truth,
                items_text=items_text,
                prompt=prompt,
                count_range=q.count_range,
                question_index=q.question_index,
            ))
        return transformed

    if semantic_classes is None:
        semantic_classes = ["addresses", "chemicals", "cities", "names", "phones", "symbols"]

    generator_class_map = {
        "phones": "phone numbers",
        "phone numbers": "phone numbers",
    }

    generators = get_all_generators()
    rng = random.Random(seed)

    questions = []

    for cls_name in semantic_classes:
        generator_key = generator_class_map.get(cls_name, cls_name)
        if generator_key not in generators:
            print(f"Warning: unknown semantic class '{cls_name}', skipping")
            continue
        gen = generators[generator_key]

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


def load_official_questions(
    input_path: str = str(OFFICIAL_QUESTIONS_PATH),
    semantic_classes: List[str] = None,
    count_ranges: List = None,
    questions_per_range: int = 20,
) -> List[Question]:
    """Load the paper's released/generated main benchmark questions.

    The tracked JSON was extracted from the official WhatCounts repository's
    report artifacts. It preserves the generated item lists and targets while
    presenting prompts in the paper's Listing 1 form.
    """
    if semantic_classes is None:
        semantic_classes = ["addresses", "chemicals", "cities", "names", "phones", "symbols"]
    if count_ranges is None:
        count_ranges = COUNT_RANGES

    wanted_ranges = {f"({lo}, {hi})" for lo, hi in count_ranges}
    wanted_classes = set(semantic_classes)

    with open(input_path) as f:
        payload = json.load(f)

    selected = []
    for item in payload["questions"]:
        if item["semantic_class"] not in wanted_classes:
            continue
        if item["count_range"] not in wanted_ranges:
            continue
        if item["question_index"] >= questions_per_range:
            continue

        selected.append(Question(
            semantic_class=item["semantic_class"],
            items=item["items"],
            ground_truth=item["ground_truth"],
            items_text=item["items_text"],
            prompt=item["prompt"],
            count_range=item["count_range"],
            question_index=item["question_index"],
        ))

    expected = len(wanted_classes) * len(wanted_ranges) * questions_per_range
    if len(selected) != expected:
        raise ValueError(
            f"Official question set produced {len(selected)} questions; expected {expected}. "
            "Check semantic_classes, count_ranges, and questions_per_range <= 20."
        )
    return selected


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
