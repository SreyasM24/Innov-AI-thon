"""Build the training file and the four test files.

    python -m logicforge.build --out data --train 6000 --test 200 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

from .puzzle import SKILLS, make_puzzle

HELD_OUT = {frozenset(p) for p in (("order", "truth"), ("position", "arithmetic"), ("family", "direction"))}
SINGLES = [(s,) for s in SKILLS]
MIXES = [p for p in combinations(SKILLS, 2) if frozenset(p) not in HELD_OUT]
HIDDEN = [p for p in combinations(SKILLS, 2) if frozenset(p) in HELD_OUT]
SINGLE_SHARE = 0.4
TRAIN_STYLES, NEW_STYLE = (0, 1), (2,)     # the third wording is never seen in training


class Builder:
    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.used: set[str] = set()

    def draw(self, kinds, level):
        """One puzzle whose structure has not been used in any split."""
        while True:
            skills = self.rng.choice(kinds)
            skills = tuple(self.rng.sample(skills, len(skills)))
            p = make_puzzle(self.rng, skills, level)
            if p.key not in self.used:
                self.used.add(p.key)
                return p

    def record(self, split, i, p, styles=TRAIN_STYLES, **extra):
        return {"id": f"{split}-{i:05d}", "skills": sorted(p.skills), "level": p.level,
                **p.render(self.rng, styles), "structure": p.key, **extra}

    def familiar(self, i, total):
        return SINGLES if i < total * SINGLE_SHARE else MIXES


def build(train: int, test: int, seed: int) -> dict[str, list[dict]]:
    b = Builder(seed)
    out: dict[str, list[dict]] = {}
    # Tests are drawn first, so the training set can never contain their structures.
    seen = [b.draw(b.familiar(i, test), b.rng.randint(1, 3)) for i in range(test)]
    out["test_seen"] = [b.record("test_seen", i, p) for i, p in enumerate(seen)]
    out["test_changed"] = [b.record("test_changed", i, p, NEW_STYLE, pair=f"test_seen-{i:05d}")
                           for i, p in enumerate(seen)]
    out["test_harder"] = [b.record("test_harder", i, b.draw(b.familiar(i, test), 4)) for i in range(test)]
    out["test_unseen"] = [b.record("test_unseen", i, b.draw(HIDDEN, b.rng.randint(1, 3))) for i in range(test)]
    rows = [b.record("train", i, b.draw(b.familiar(i, train), b.rng.randint(1, 3))) for i in range(train)]
    b.rng.shuffle(rows)
    out["train"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--test", type=int, default=200, help="puzzles in each of the four test files")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in build(args.train, args.test, args.seed).items():
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        kinds = Counter("+".join(r["skills"]) for r in rows)
        print(f"{name}: {len(rows)} puzzles, {len(kinds)} kinds")


if __name__ == "__main__":
    main()
