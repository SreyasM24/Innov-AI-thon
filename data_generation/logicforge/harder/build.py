from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from . import coding, family, numbers, placement, series, walks
from .common import Redraw

MAKERS = {"arith": lambda r: r.choice(numbers.ARITH)(r), "blood": family.make, "calendar": lambda r: r.choice(numbers.CALENDAR)(r),
          "coding": coding.make, "direction": walks.make, "scheduling": placement.scheduling, "seating": placement.seating,
          "series": series.make}
OFFICIAL, OURS, CHECK = 550, 700, 25
LEVELS = {3: .6, 2: .3, 1: .1}
MAX_SOLUTION, MAX_TOTAL = 800, 1300


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def fresh(name, count, rng, seen, size, tag):
    rows = []
    while len(rows) < count:
        try:
            p = MAKERS[name](rng)
        except Redraw:
            continue
        solution = f"{p.solution}\nANSWER: {p.answer}"
        if p.question in seen or size(solution) > MAX_SOLUTION or size(p.question) + size(solution) > MAX_TOTAL:
            continue
        seen.add(p.question)
        rows.append({"id": f"{tag}-{name}-{hashlib.sha256(p.question.encode()).hexdigest()[:10]}", "family": name, "difficulty": 4,
                     "answer_type": p.answer_type, "question": p.question, "answer": p.answer, "solution": solution,
                     "variant": p.variant})
    return rows


def official(rows, blocked, rng):
    out = []
    for name in sorted(MAKERS):
        for level, share in LEVELS.items():
            pool = [r for r in rows if r["family"] == name and r["difficulty"] == level and r["question"] not in blocked]
            out += rng.sample(pool, round(OFFICIAL * share))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--used", type=Path, required=True, help="rows E1 already trained on, not used again")
    ap.add_argument("--tests", type=Path, nargs="+", required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=6)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    size = lambda s: len(tok.encode(s).ids)

    tests = {r["question"] for p in a.tests for r in read(p)}
    seen = set(tests)
    check = [r for n in MAKERS for r in fresh(n, CHECK, random.Random(f"{a.seed}-check-{n}"), seen, size, "check")]
    ours = [r for n in MAKERS for r in fresh(n, OURS, random.Random(f"{a.seed}-train-{n}"), seen, size, "h")]
    rng = random.Random(a.seed)
    rows = official(read(a.kit / "data" / "train.jsonl"), tests | {r["question"] for r in read(a.used)}, rng)
    keep = ("id", "family", "difficulty", "answer_type", "question", "answer", "solution")
    train = [{k: r[k] for k in keep} for r in rows + ours]
    rng.shuffle(train)
    if len({r["question"] for r in train}) != len(train) or tests & {r["question"] for r in train}:
        raise SystemExit("STOP: a repeated or test question is in the training file")
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "run6_train.jsonl", train)
    write(a.out / "test_check.jsonl", [{**{k: r[k] for k in keep}, "split": "harder"} for r in check])
    longest = sorted(train, key=lambda r: size(r["question"]) + size(r["solution"]))[-32:]
    write(a.out / "longest.jsonl", longest)
    print(len(train), Counter(r["family"] for r in train), "check", len(check))
    print("mean tokens", sum(size(r["question"]) + size(r["solution"]) for r in train) / len(train))
    for n in MAKERS:
        s = [size(r["solution"]) for r in ours if r["family"] == n]
        print(f"{n:11} solution tokens mean {sum(s) / len(s):.0f} max {max(s)}", dict(Counter(r["variant"] for r in ours if r["family"] == n)))
    print("sha256", hashlib.sha256((a.out / "run6_train.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
