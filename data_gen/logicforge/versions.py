"""Build the training files for versions 1 to 3 and one shared evaluation file.

    python -m logicforge.versions --kit path/to/starter_kit --out kaggle/data

Every version has the same number of puzzles, so only the mix of puzzles differs.
The official coding-decoding family is left out of all versions and used as an unseen test.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .build import HIDDEN, MIXES, NEW_STYLE, TRAIN_STYLES, Builder

HELD_OUT_FAMILY = "coding"
SIZE, OURS = 6000, 1500
SINGLE_WEIGHTS = {"truth": 4, "order": 4, "position": 1, "family": 1, "direction": 1, "arithmetic": 1}
HARDER = ("position", "family", "direction", "arithmetic")      # skills the official data also teaches


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def balanced(rows: list[dict], total: int, rng: random.Random) -> list[dict]:
    """Take turns between families; a shorter list is always a prefix of a longer one."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["family"] != HELD_OUT_FAMILY:
            groups.setdefault(r["family"], []).append(r)
    for g in groups.values():
        rng.shuffle(g)
    names = sorted(groups)
    return [groups[names[i % len(names)]][i // len(names)] for i in range(total)]


def ours(b: Builder, prefix: str, i: int, kinds: list, level: int, styles=TRAIN_STYLES) -> dict:
    r = b.record(prefix, i, b.draw(kinds, level), styles)
    return {"id": f"lf-{r['id']}", "family": "lf_" + "_".join(r["skills"]), "difficulty": level,
            "answer_type": r["answer_type"], "question": r["question"], "answer": r["answer"],
            "solution": r["solution_plain"], "solution_four_part": r["solution"]}


def build_versions(kit: Path, seed: int = 42) -> dict[str, list[dict]]:
    b, rng = Builder(seed), random.Random(seed)
    dev = read(kit / "data" / "dev.jsonl")
    by_family: dict[str, list[dict]] = {}
    for r in dev:
        by_family.setdefault(r["family"], []).append(r)

    # Evaluation first, so training can never contain the same structures.
    evaluation = []
    for name, rows in sorted(by_family.items()):
        unseen = name == HELD_OUT_FAMILY
        evaluation += [{**r, "split": "unseen" if unseen else "seen"} for r in rows[:40 if unseen else 30]]
    for skill in HARDER:
        evaluation += [{**ours(b, f"harder-{skill}", i, [(skill,)], 4, NEW_STYLE), "split": "harder"} for i in range(25)]
    for mix in HIDDEN:
        tag = "-".join(mix)
        evaluation += [{**ours(b, f"unseen-{tag}", i, [mix], rng.randint(1, 3), NEW_STYLE), "split": "unseen"}
                       for i in range(40)]
    rng.shuffle(evaluation)

    pool = balanced(read(kit / "data" / "train.jsonl"), SIZE, rng)
    singles = [(s,) for s, w in SINGLE_WEIGHTS.items() for _ in range(w)]
    single_rows = [ours(b, "single", i, [singles[i % len(singles)]], rng.randint(1, 3)) for i in range(OURS)]
    n_mix = OURS * 3 // 5
    mix_rows = [ours(b, "mix", i, [MIXES[i % len(MIXES)]], rng.randint(1, 3)) for i in range(n_mix)]

    out = {"v1_official": pool[:SIZE],
           "v2_variety": pool[:SIZE - OURS] + single_rows,
           "v3_mixes": pool[:SIZE - OURS] + single_rows[:OURS - n_mix] + mix_rows}
    for rows in out.values():
        rng.shuffle(rows)
    return {**out, "proxy_eval": evaluation}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("kaggle/data"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in build_versions(args.kit, args.seed).items():
        with open(args.out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(name, len(rows), dict(sorted(Counter(r.get("split") or r["family"] for r in rows).items())))


if __name__ == "__main__":
    main()
