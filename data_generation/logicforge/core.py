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
    pass


@dataclass(frozen=True)
class Clue:
    kind: str
    people: tuple[int, ...]
    values: tuple = ()

    def render(self, templates: dict[str, tuple[str, ...]], names: list[str], style: int) -> str:
        options = templates[self.kind]
        return options[style % len(options)].format(*[names[p] for p in self.people], v=self.values)


@dataclass(frozen=True)
class Reference:
    person: int
    phrase: str
    people: tuple[int, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class Question:
    text: str
    answer: str
    people: tuple[int, ...] = ()
    reason: str = ""


@lru_cache(maxsize=None)
def position_table(n: int) -> np.ndarray:
    return np.array(list(permutations(range(n))), dtype=np.int8)


def structure_hash(skills: tuple[str, ...], clues: list[Clue], tail: str, n: int) -> str:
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
