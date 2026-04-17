"""Semantic item generators for the WhatCounts benchmark.

The paper samples duplicate-free lists from six semantic classes. Three
classes are procedural here (addresses, names, phone numbers via Faker), and
three use local deterministic generators that provide enough unique items for
the 550-650 count range without relying on network access at runtime.
"""

from __future__ import annotations

import itertools
import random
import unicodedata
from abc import ABC, abstractmethod
from typing import Iterable, List

try:
    from faker import Faker
except ImportError:  # pragma: no cover - checked by setup.sh
    Faker = None


LOCALES = ["en_US", "en_GB", "es_ES", "fr_FR", "de_DE", "ja_JP", "zh_CN"]


def _clean_item(text: str) -> str:
    """Make generated items single-line and separator-safe."""
    return " ".join(str(text).replace("|", " ").split())


def _sample_without_replacement(items: Iterable[str], count: int, seed: int | None) -> List[str]:
    pool = list(dict.fromkeys(_clean_item(item) for item in items if _clean_item(item)))
    if count > len(pool):
        raise ValueError(f"Need {count} unique items, but generator only has {len(pool)}")
    return random.Random(seed).sample(pool, count)


class SemanticClassGenerator(ABC):
    """Base class for semantic class generators."""

    name: str = "unknown"

    @abstractmethod
    def sample(self, count: int, seed: int | None = None) -> List[str]:
        """Sample `count` unique items from this semantic class."""


class _FakerGenerator(SemanticClassGenerator):
    """Base class for Faker-backed duplicate-free generators."""

    def __init__(self) -> None:
        if Faker is None:
            raise ImportError("Faker is required. Install with: uv pip install --system faker")
        self.faker = Faker(LOCALES)
        self.faker.seed_instance(42)

    def _draw(self, rng: random.Random) -> str:
        raise NotImplementedError

    def sample(self, count: int, seed: int | None = None) -> List[str]:
        rng = random.Random(seed)
        if seed is not None:
            self.faker.seed_instance(seed)
        seen: set[str] = set()
        out: List[str] = []
        attempts = 0
        while len(out) < count:
            attempts += 1
            if attempts > count * 200:
                raise RuntimeError(f"Faker generator for {self.name} could not produce {count} unique items")
            item = _clean_item(self._draw(rng))
            if item and item not in seen:
                seen.add(item)
                out.append(item)
        return out


class AddressGenerator(_FakerGenerator):
    """Generates fake single-line addresses using mixed Faker locales."""

    name = "addresses"

    def _draw(self, rng: random.Random) -> str:
        template = rng.choice(("street", "street_city", "full"))
        if template == "street":
            return self.faker.street_address()
        if template == "street_city":
            return f"{self.faker.street_address()}, {self.faker.city()}"
        return f"{self.faker.street_address()}, {self.faker.city()} {self.faker.postcode()}"


class NameGenerator(_FakerGenerator):
    """Generates full person names using mixed Faker locales."""

    name = "names"

    def _draw(self, rng: random.Random) -> str:
        return self.faker.name()


class PhoneGenerator(_FakerGenerator):
    """Generates phone numbers using mixed Faker locales."""

    name = "phone numbers"

    def _draw(self, rng: random.Random) -> str:
        return self.faker.phone_number()


class ChemicalGenerator(SemanticClassGenerator):
    """Generates IUPAC-like chemical names.

    The paper used IUPAC names mined from ChemPile-mLIFT. That dataset is far
    larger than needed for this gym, so this generator creates a deterministic
    duplicate-free pool of plausible organic/inorganic names while preserving
    the paper's semantic class and long-token-count character.
    """

    name = "chemicals"

    BASE_NAMES = [
        "methane", "ethane", "propane", "butane", "pentane", "hexane",
        "heptane", "octane", "nonane", "decane", "benzene", "phenol",
        "pyridine", "thiophene", "furan", "naphthalene", "anthracene",
        "acetone", "ethanol", "propanol", "butanol", "acetic acid",
        "benzoic acid", "aniline", "toluene", "xylene", "chloroform",
        "formaldehyde", "acetaldehyde", "glycerol", "glucose",
    ]
    PREFIXES = [
        "methyl", "ethyl", "propyl", "butyl", "fluoro", "chloro", "bromo",
        "iodo", "hydroxy", "amino", "nitro", "cyano", "methoxy", "ethoxy",
    ]
    CHAINS = [
        "butane", "pentane", "hexane", "heptane", "octane", "nonane",
        "decane", "undecane", "dodecane", "cyclohexane", "benzene",
    ]
    SUFFIXES = [
        "ol", "one", "al", "amine", "amide", "nitrile", "thiol",
        "carboxylic acid", "sulfonic acid", "phosphate",
    ]
    SALTS = [
        "sodium", "potassium", "lithium", "calcium", "magnesium", "iron(III)",
        "copper(II)", "zinc", "ammonium", "barium",
    ]
    ANIONS = [
        "chloride", "bromide", "iodide", "fluoride", "nitrate", "sulfate",
        "phosphate", "carbonate", "acetate", "benzoate", "hydroxide",
    ]

    def __init__(self, chemicals_path: str | None = None) -> None:
        self.items = self._build_pool()
        if chemicals_path:
            with open(chemicals_path, encoding="utf-8") as handle:
                external = [_clean_item(line) for line in handle if _clean_item(line)]
            if external:
                self.items = list(dict.fromkeys(external))

    def _build_pool(self) -> List[str]:
        items: list[str] = list(self.BASE_NAMES)

        for locant, prefix, chain, suffix in itertools.product(range(1, 7), self.PREFIXES, self.CHAINS, self.SUFFIXES):
            items.append(f"{locant}-{prefix}{chain}-{suffix}")

        for first, second, chain in itertools.product(range(1, 5), range(2, 7), self.CHAINS):
            if first < second:
                items.append(f"{first},{second}-dimethyl{chain}")
                items.append(f"{first},{second}-dichloro{chain}")

        for cation, anion in itertools.product(self.SALTS, self.ANIONS):
            items.append(f"{cation} {anion}")

        return list(dict.fromkeys(_clean_item(item) for item in items))

    def sample(self, count: int, seed: int | None = None) -> List[str]:
        return _sample_without_replacement(self.items, count, seed)


class CityGenerator(SemanticClassGenerator):
    """Generates city names from a deterministic Faker-backed pool."""

    name = "cities"

    SEED_CITIES = [
        "New York", "Los Angeles", "Chicago", "Houston", "Phoenix", "London",
        "Paris", "Berlin", "Madrid", "Rome", "Tokyo", "Beijing", "Shanghai",
        "Seoul", "Bangkok", "Singapore", "Mumbai", "Dubai", "Cairo",
        "Sydney", "Toronto", "Mexico City", "Sao Paulo", "Buenos Aires",
        "Lagos", "Nairobi", "Johannesburg", "Moscow", "Istanbul",
    ]

    def __init__(self, cities_path: str | None = None) -> None:
        if cities_path:
            with open(cities_path, encoding="utf-8") as handle:
                self.items = [_clean_item(line) for line in handle if _clean_item(line)]
        else:
            if Faker is None:
                raise ImportError("Faker is required. Install with: uv pip install --system faker")
            faker = Faker(LOCALES)
            faker.seed_instance(42)
            pool = list(self.SEED_CITIES)
            attempts = 0
            while len(set(pool)) < 5000 and attempts < 50000:
                attempts += 1
                pool.append(faker.city())
            self.items = list(dict.fromkeys(_clean_item(city) for city in pool if _clean_item(city)))

    def sample(self, count: int, seed: int | None = None) -> List[str]:
        return _sample_without_replacement(self.items, count, seed)


class SymbolGenerator(SemanticClassGenerator):
    """Generates Unicode symbols and emoji-like glyphs."""

    name = "symbols"

    RANGES = [
        (0x2190, 0x21FF),  # arrows
        (0x2300, 0x23FF),  # technical symbols
        (0x2460, 0x24FF),  # enclosed alphanumerics
        (0x2500, 0x257F),  # box drawing
        (0x25A0, 0x25FF),  # geometric shapes
        (0x2600, 0x26FF),  # miscellaneous symbols
        (0x2700, 0x27BF),  # dingbats
        (0x1F300, 0x1F5FF),  # emoji symbols and pictographs
        (0x1F600, 0x1F64F),  # emoticons
    ]

    def __init__(self) -> None:
        symbols: list[str] = []
        for start, end in self.RANGES:
            for codepoint in range(start, end + 1):
                char = chr(codepoint)
                if unicodedata.category(char)[0] in {"S", "P", "N"}:
                    symbols.append(char)
        self.items = list(dict.fromkeys(symbols))

    def sample(self, count: int, seed: int | None = None) -> List[str]:
        return _sample_without_replacement(self.items, count, seed)


def get_all_generators() -> dict[str, SemanticClassGenerator]:
    """Return all six semantic class generators used by WhatCounts."""
    phone_generator = PhoneGenerator()
    return {
        "addresses": AddressGenerator(),
        "chemicals": ChemicalGenerator(),
        "cities": CityGenerator(),
        "names": NameGenerator(),
        "phones": phone_generator,
        "phone numbers": phone_generator,
        "symbols": SymbolGenerator(),
    }


def shuffle_tokens(item: str, seed: int | None = None) -> str:
    """Shuffle whitespace-delimited tokens within an item string."""
    tokens = item.split()
    random.Random(seed).shuffle(tokens)
    return " ".join(tokens)
