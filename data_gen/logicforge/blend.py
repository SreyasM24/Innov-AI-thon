"""Build version M1: the team's E1 training file with 250 rows per family swapped for our own puzzles.

    python -m logicforge.blend --base e1_train.jsonl --tests seen.jsonl harder.jsonl unseen.jsonl --out kaggle/m1

Everything else stays identical to E1 (8,000 rows, same order), so a change in score comes from the swapped rows.
Truth-teller puzzles are left out, because the team's unseen test contains knights and knaves.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .build import HIDDEN, MIXES, NEW_STYLE, SINGLES, Builder
from .versions import ours, read

EXCLUDED_SKILL = "truth"
SWAP_PER_FAMILY = 250
SINGLE_SHARE = 0.4
FIELDS = ("id", "family", "difficulty", "answer_type", "question", "answer", "solution")


def allowed(kinds):
    return [k for k in kinds if EXCLUDED_SKILL not in k]


def blend(base: list[dict], tests: list[dict], per_mix: int = 50, seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Return (training rows, extra test of skill mixes that are never trained)."""
    builder, rng = Builder(seed), random.Random(seed)
    # Extra test first, so training can never contain the same structures.
    extra = [{**ours(builder, f"mix-test-{'-'.join(mix)}", i, [mix], rng.randint(1, 3), NEW_STYLE), "split": "mixes"}
             for mix in allowed(HIDDEN) for i in range(per_mix)]

    by_family: dict[str, list[int]] = {}
    for i, r in enumerate(base):
        by_family.setdefault(r["family"], []).append(i)
    slots = [i for f in sorted(by_family) for i in rng.sample(by_family[f], SWAP_PER_FAMILY)]
    rng.shuffle(slots)

    singles, mixes = allowed(SINGLES), allowed(MIXES)
    n_single = round(len(slots) * SINGLE_SHARE)
    rows = list(base)
    for n, slot in enumerate(slots):
        kind = singles[n % len(singles)] if n < n_single else mixes[n % len(mixes)]
        rows[slot] = {k: v for k, v in ours(builder, "m1", n, [kind], rng.randint(1, 3)).items() if k in FIELDS}

    seen_in_test = {r["question"] for r in tests + extra}
    if any(r["question"] in seen_in_test for r in rows):
        raise ValueError("a test question is in the training data")
    return rows, extra


def write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--tests", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("kaggle/m1"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows, extra = blend(read(args.base), [r for p in args.tests for r in read(p)], seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "m1_train.jsonl", rows)
    write(args.out / "test_mixes.jsonl", extra)
    print(len(rows), dict(Counter(r["family"] for r in rows)))
    print(len(extra), dict(Counter(r["family"] for r in extra)))


if __name__ == "__main__":
    main()
