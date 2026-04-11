"""
Data generators for WhatCounts benchmark.
Generates lists of items from 6 semantic classes:
addresses, chemicals, cities, names, phone numbers, symbols.
"""
import random
from abc import ABC, abstractmethod
from typing import List

# Try to import Faker, install if missing
try:
    from faker import Faker
except ImportError:
    Faker = None


class SemanticClassGenerator(ABC):
    """Base class for semantic class generators."""

    name: str = "unknown"

    @abstractmethod
    def sample(self, count: int, seed: int = None) -> List[str]:
        """Sample `count` unique items from this semantic class."""
        raise NotImplementedError


class AddressGenerator(SemanticClassGenerator):
    """Generates fake addresses using Faker."""

    name = "addresses"

    def __init__(self):
        if Faker is None:
            raise ImportError("Faker is required. Install with: pip install faker")
        self.faker = Faker(["en_US", "en_GB", "es_ES", "fr_FR", "de_DE", "ja_JP", "zh_CN"])
        self.faker.seed_instance(42)

    def sample(self, count: int, seed: int = None) -> List[str]:
        if seed is not None:
            self.faker.seed_instance(seed)
        seen = set()
        result = []
        while len(result) < count:
            addr = self._generate()
            if addr not in seen:
                seen.add(addr)
                result.append(addr)
        return result

    def _generate(self) -> str:
        # Always produce single-line addresses to avoid multiline parsing issues
        # that confuse LLMs and the counting benchmark
        fmt = random.choice([
            lambda: self.faker.street_address(),
            lambda: self.faker.street_address() + ", " + self.faker.city(),
            lambda: self.faker.street_address() + " " + self.faker.city() + " " + self.faker.postcode(),
        ])
        return fmt()


class ChemicalGenerator(SemanticClassGenerator):
    """Generates chemical names from ChemPile/ChemLM dataset.

    Falls back to Faker chemical names if dataset not available.
    """

    name = "chemicals"

    CHEMICALS = [
        "methanol", "ethanol", "propanol", "butanol", "pentanol",
        "hexane", "heptane", "octane", "nonane", "decane",
        "benzene", "toluene", "xylene", "naphthalene", "anthracene",
        "acetone", "formaldehyde", "acetaldehyde", "glyceraldehyde", "pyruvaldehyde",
        "acetic acid", "propionic acid", "butyric acid", "lactic acid", "citric acid",
        "glucose", "fructose", "sucrose", "maltose", "lactose",
        "alanine", "glycine", "serine", "threonine", "cysteine",
        "aspirin", "ibuprofen", "caffeine", "nicotine", "morphine",
        "water", "hydrogen peroxide", "ammonia", "sulfuric acid", "hydrochloric acid",
        "sodium chloride", "potassium chloride", "calcium carbonate", "magnesium sulfate", "sodium bicarbonate",
        "methamphetamine", "ethanolamine", "diethyl ether", "tetrahydrocannabinol", "chloroform",
        "bromomethane", "chloroethane", "nitrobenzene", "aniline", "phenol",
        "cyclopropane", "cyclobutane", "cyclopentane", "cyclohexane", "cycloheptane",
        "acetylene", "ethylene", "propylene", "butylene", "isoprene",
        "dimethyl sulfide", "dimethyl disulfide", "trimethylamine", "ethyl acetate", "methyl acetate",
        "sodium hydroxide", "potassium hydroxide", "calcium hydroxide", "barium hydroxide", "aluminum hydroxide",
        "iron(III) chloride", "copper(II) sulfate", "zinc oxide", "titanium dioxide", "silicon dioxide",
        "nitric acid", "phosphoric acid", "carbonic acid", "boric acid", "silicylic acid",
        "carbamazepine", "warfarin", "diclofenac", "sulfa drugs", "penicillin",
    ]

    def __init__(self, chemicals_path: str = None):
        self.items = list(self.CHEMICALS)
        if chemicals_path:
            try:
                with open(chemicals_path, "r") as f:
                    lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        self.items = lines
            except (FileNotFoundError, IOError):
                pass

    def sample(self, count: int, seed: int = None) -> List[str]:
        if seed is not None:
            random.seed(seed)
        if count > len(self.items):
            # Repeat with shuffling
            items = self.items * ((count // len(self.items)) + 2)
            random.shuffle(items)
        else:
            items = random.sample(self.items, count)
        return items


class CityGenerator(SemanticClassGenerator):
    """Generates city names from GeoNames dataset or built-in list."""

    name = "cities"

    CITIES = [
        "New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
        "Philadelphia", "San Antonio", "San Diego", "Dallas", "San Jose",
        "Austin", "Jacksonville", "Fort Worth", "Columbus", "Charlotte",
        "San Francisco", "Indianapolis", "Seattle", "Denver", "Boston",
        "London", "Paris", "Berlin", "Madrid", "Rome",
        "Amsterdam", "Vienna", "Brussels", "Prague", "Stockholm",
        "Tokyo", "Beijing", "Shanghai", "Seoul", "Bangkok",
        "Singapore", "Hong Kong", "Mumbai", "Dubai", "Cairo",
        "Sydney", "Melbourne", "Auckland", "Toronto", "Vancouver",
        "Mexico City", "Sao Paulo", "Buenos Aires", "Lima", "Bogota",
        "Lagos", "Nairobi", "Johannesburg", "Casablanca", "Accra",
        "Moscow", "Istanbul", "Athens", "Warsaw", "Budapest",
        "Zurich", "Geneva", "Munich", "Frankfurt", "Barcelona",
        "Milan", "Lisbon", "Dublin", "Copenhagen", "Oslo",
        "Helsinki", "Reykjavik", "Riga", "Tallinn", "Vilnius",
        "Shanghai", "Chongqing", "Tianjin", "Guangzhou", "Shenzhen",
        "Osaka", "Kyoto", "Yokohama", "Nagoya", "Sapporo",
        "Taipei", "Kuala Lumpur", "Jakarta", "Manila", "Ho Chi Minh City",
        "Hanoi", "Phnom Penh", "Yangon", "Dhaka", "Karachi",
        "Lahore", "Delhi", "Mumbai", "Chennai", "Kolkata",
        "Kathmandu", "Colombo", "Male", "Dili", "Port Moresby",
    ]

    def __init__(self, cities_path: str = None):
        self.items = list(self.CITIES)
        if cities_path:
            try:
                with open(cities_path, "r") as f:
                    lines = [l.strip() for l in f if l.strip()]
                    if lines:
                        self.items = lines
            except (FileNotFoundError, IOError):
                pass

    def sample(self, count: int, seed: int = None) -> List[str]:
        if seed is not None:
            random.seed(seed)
        if count > len(self.items):
            items = self.items * ((count // len(self.items)) + 2)
            random.shuffle(items)
        else:
            items = random.sample(self.items, count)
        return items


class NameGenerator(SemanticClassGenerator):
    """Generates full names of people using Faker."""

    name = "names"

    def __init__(self):
        if Faker is None:
            raise ImportError("Faker is required. Install with: pip install faker")
        self.faker = Faker(["en_US", "en_GB", "es_ES", "fr_FR", "de_DE", "ja_JP", "zh_CN"])
        self.faker.seed_instance(42)

    def sample(self, count: int, seed: int = None) -> List[str]:
        if seed is not None:
            self.faker.seed_instance(seed)
        seen = set()
        result = []
        while len(result) < count:
            name = self.faker.name()
            if name not in seen:
                seen.add(name)
                result.append(name)
        return result


class PhoneGenerator(SemanticClassGenerator):
    """Generates phone numbers using Faker."""

    name = "phone numbers"

    def __init__(self):
        if Faker is None:
            raise ImportError("Faker is required. Install with: pip install faker")
        self.faker = Faker(["en_US", "en_GB", "es_ES", "fr_FR", "de_DE", "ja_JP", "zh_CN"])
        self.faker.seed_instance(42)

    def sample(self, count: int, seed: int = None) -> List[str]:
        if seed is not None:
            self.faker.seed_instance(seed)
        seen = set()
        result = []
        while len(result) < count:
            phone = self.faker.phone_number()
            if phone not in seen:
                seen.add(phone)
                result.append(phone)
        return result


class SymbolGenerator(SemanticClassGenerator):
    """Generates Unicode symbols/emojis."""

    name = "symbols"

    SYMBOLS = [
        "★", "☆", "◆", "◇", "○", "●", "◎", "◐", "◑", "◒", "◓",
        "♠", "♣", "♥", "♦", "✦", "✧", "✪", "✫", "✬", "✭",
        "✮", "✯", "✰", "✱", "✲", "✳", "✴", "✵", "✶", "✷",
        "✸", "✹", "✺", "✻", "✼", "✽", "✾", "✿", "❀", "❁",
        "❂", "❃", "❄", "❅", "❆", "❇", "❈", "❉", "❊", "❋",
        "▲", "△", "▴", "▵", "▼", "▽", "▾", "▿", "◀", "◁",
        "▶", "▷", "▸", "▹", "►", "▻", "◂", "◃", "◄", "◅",
        "⚀", "⚁", "⚂", "⚃", "⚄", "⚅", "⚆", "⚇", "⚈", "⚉",
        "☀", "☁", "☂", "☃", "☄", "☎", "☏", "☐", "☑", "☒",
        "☓", "☘", "☙", "☚", "☛", "☜", "☝", "☞", "☟", "☠",
        "☡", "☢", "☣", "☤", "☥", "☦", "☧", "☨", "☩", "☪",
        "☫", "☬", "☭", "☮", "☯", "☰", "☱", "☲", "☳", "☴",
        "☵", "☶", "☷", "☸", "☹", "☺", "☻", "☼", "☽", "☾",
        "☿", "♀", "♁", "♂", "♃", "♄", "♅", "♆", "♇", "♈",
        "♉", "♊", "♋", "♌", "♍", "♎", "♏", "♐", "♑", "♒",
        "♓", "♔", "♕", "♖", "♗", "♘", "♙", "♚", "♛", "♜",
        "♝", "♞", "♟", "♠", "♡", "♢", "♣", "♤", "♥", "♦",
        "➊", "➋", "➌", "➍", "➎", "➏", "➐", "➑", "➒", "➓",
        "←", "↑", "→", "↓", "↔", "↕", "↖", "↗", "↘", "↙",
        "⇐", "⇒", "⇑", "⇓", "⇔", "⇕", "⇖", "⇗", "⇘", "⇙",
    ]

    def __init__(self):
        pass

    def sample(self, count: int, seed: int = None) -> List[str]:
        if seed is not None:
            random.seed(seed)
        if count > len(self.SYMBOLS):
            items = self.SYMBOLS * ((count // len(self.SYMBOLS)) + 2)
            random.shuffle(items)
        else:
            items = random.sample(self.SYMBOLS, count)
        return items


def get_all_generators() -> dict:
    """Return all 6 semantic class generators."""
    return {
        "addresses": AddressGenerator(),
        "chemicals": ChemicalGenerator(),
        "cities": CityGenerator(),
        "names": NameGenerator(),
        "phone numbers": PhoneGenerator(),
        "symbols": SymbolGenerator(),
    }


def shuffle_tokens(item: str, seed: int = None) -> str:
    """Shuffle tokens within an item string (used for token-shuffle ablation)."""
    if seed is not None:
        random.seed(seed)
    tokens = item.split()
    random.shuffle(tokens)
    return " ".join(tokens)
