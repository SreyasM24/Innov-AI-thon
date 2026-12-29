from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

MEN = ("Aarav", "Aditya", "Arjun", "Dev", "Farhan", "Gaurav", "Harsh", "Imran", "Ishaan", "Kabir", "Karthik", "Manav",
       "Nikhil", "Omkar", "Pranav", "Rahul", "Ravi", "Rohan", "Siddharth", "Suresh", "Tarun", "Varun", "Vikram", "Yash")
WOMEN = ("Aditi", "Ananya", "Asha", "Bhavna", "Diya", "Fatima", "Gauri", "Harini", "Isha", "Kavya", "Lakshmi", "Leela",
         "Meera", "Neha", "Nisha", "Pooja", "Priya", "Riya", "Shreya", "Sneha", "Swati", "Tanvi", "Trisha", "Zoya")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
TWO_DP = "Answer with just the number, rounded to 2 decimal places if needed."
INTEGER = "Answer with just the integer."


class Redraw(Exception):
    pass


@dataclass(frozen=True)
class Puzzle:
    question: str
    answer: str
    answer_type: str
    solution: str
    variant: str


def names(rng: random.Random, n: int) -> list[str]:
    return rng.sample(MEN + WOMEN, n)


def num(x) -> str:
    x = Fraction(x)
    if x.denominator == 1:
        return str(x.numerator)
    sign, x = ("-" if x < 0 else ""), abs(x)
    cents = (x * 100 + Fraction(1, 2)).__floor__()
    whole, part = divmod(cents, 100)
    text = f"{whole}.{part:02d}".rstrip("0").rstrip(".")
    return "0" if text == "0" else sign + text


def exact(x) -> bool:
    return (Fraction(x) * 100).denominator == 1


def signed(x) -> str:
    return f"+{x}" if x >= 0 else str(x)


def plus(a, b) -> str:
    return f"{a} {'+' if b >= 0 else '-'} {abs(b)}"


def tries(draw, kind, limit: int = 3000):
    for _ in range(limit):
        try:
            return draw(kind)
        except Redraw:
            pass
    raise Redraw


def listing(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
