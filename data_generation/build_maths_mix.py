import json, random, sys
from collections import Counter, defaultdict
import evaluate

EACH = 3000
MIN_MATH = 1500


def keep(r):
    text = r["text"].strip()
    if not r["stopped"] or text.upper().count("ANSWER:") != 1 or not text.splitlines()[-1].startswith("ANSWER:"):
        return False
    gold = evaluate.normalize_answer(r["answer"], "decimal")
    return gold != "" and evaluate.normalize_answer(evaluate.extract_answer(text), "decimal") == gold


def main(puzzles, out, answer_files):
    rows = sorted((json.loads(l) for p in answer_files for l in open(p, encoding="utf-8")), key=lambda r: r["id"])
    good = [r for r in rows if keep(r)]
    print(f"plain Qwen: {len(rows)} math questions, {len(good)} right and clean")
    assert len(good) >= MIN_MATH, "too few correct math answers: send this log"
    rng = random.Random(42)
    math = [{"id": r["id"], "family": "math", "question": r["question"], "answer": r["answer"],
             "solution": r["text"].strip()} for r in rng.sample(good, min(EACH, len(good)))]
    families = defaultdict(list)
    for l in open(puzzles, encoding="utf-8"):
        r = json.loads(l)
        families[r["family"]].append(r)
    review = [r for f in sorted(families) for r in rng.sample(families[f], len(math) // len(families))]
    mix = math + review
    rng.shuffle(mix)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in mix)
    print("training mix:", dict(Counter(r["family"] for r in mix)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
