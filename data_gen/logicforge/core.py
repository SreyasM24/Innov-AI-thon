"""Shared building blocks: clues, wording, and structure hashing."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np

ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
MALE = ("Arjun", "Ravi", "Kiran", "Binu", "Dev", "Farhan", "Gaurav", "Imran", "Karthik",
        "Manoj", "Nikhil", "Rohan", "Suresh", "Varun", "Yusuf", "Tarun")
FEMALE = ("Asha", "Priya", "Anu", "Charu", "Divya", "Esha", "Fatima", "Hema", "Isha",
          "Kavya", "Leela", "Meera", "Neha", "Pooja", "Sana", "Zoya")


class Unsuitable(Exception):
    """The random draw cannot produce a valid puzzle; the caller should redraw."""


@dataclass(frozen=True)
class Clue:
    """One fact. `people` are indices, `values` are plain data such as counts."""
    kind: str
    people: tuple[int, ...]
    values: tuple = ()

    def render(self, templates: dict[str, tuple[str, ...]], names: list[str], style: int) -> str:
        options = templates[self.kind]
        return options[style % len(options)].format(*[names[p] for p in self.people], v=self.values)


@dataclass(frozen=True)
class Reference:
    """A phrase that points at one person and needs reasoning to resolve."""
    person: int
    phrase: str          # uses {0}, {1}... for names
    people: tuple[int, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class Question:
    """`text` uses {ref} for the person asked about and {0}... for other names."""
    text: str
    answer: str          # may itself hold a name placeholder such as {0}
    people: tuple[int, ...] = ()
    reason: str = ""


@lru_cache(maxsize=None)
def position_table(n: int) -> np.ndarray:
    """Every arrangement of n people; column p holds the 0-based place of person p."""
    return np.array(list(permutations(range(n))), dtype=np.int8)


def structure_hash(skills: tuple[str, ...], clues: list[Clue], tail: str, n: int) -> str:
    """Hash that ignores names and clue order, so renamed copies count as duplicates."""
    colour = [""] * n
    for _ in range(3):
        seen: list[list[str]] = [[] for _ in range(n)]
        for c in clues:
            for slot, p in enumerate(c.people):
                seen[p].append(f"{c.kind}{c.values}{slot}{[colour[q] for q in c.people]}")
        colour = [_digest(colour[p] + "|".join(sorted(seen[p]))) for p in range(n)]
    body = sorted(f"{c.kind}{c.values}{[colour[p] for p in c.people]}" for c in clues)
    return _digest(repr((sorted(skills), body, tail)))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
