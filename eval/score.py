"""Stand-in for the official scorer (rulebook Appendix A and Section 8).

python eval/score.py --gold data/dev.jsonl --out-dir out/
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

WEIGHTS = {"seen": 0.3, "harder": 0.3, "unseen": 0.4}
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SHORT_DAYS = {d[:n]: d for d in DAYS for n in (3, 4, 5)}
DIRECTIONS = {"n": "north", "s": "south", "e": "east", "w": "west",
              "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest"}
NUMBER = re.compile(r"(?:rs\.?|₹|\$)?\s*(-?\d[\d,]*(?:\.\d+)?)\s*(?:[a-z°%]+(?:/[a-z]+)?)?")


def extract(text):
    """Text after the last ANSWER: up to the end of that line, or None."""
    if "ANSWER:" not in text:
        return None
    return text.rsplit("ANSWER:", 1)[1].split("\n", 1)[0].strip(" *_`") or None


def normalise(answer):
    a = (answer or "").strip().lower().strip(" \t*_`\"'“”‘’.,;:!?")
    a = re.sub(r"^(the|an|a)\s+", "", a)
    if m := re.fullmatch(r"(\d{1,2}):(\d{2})", a):
        return f"{int(m[1]):02d}:{m[2]}"
    if m := NUMBER.fullmatch(a):
        return f"{float(m[1].replace(',', '')):.2f}"
    if a in SHORT_DAYS:
        return SHORT_DAYS[a]
    joined = re.sub(r"[\s-]", "", a)
    if joined in DIRECTIONS or joined in DIRECTIONS.values():
        return DIRECTIONS.get(joined, joined)
    return re.sub(r"\s+", " ", a)


def correct(prediction, gold):
    return bool(normalise(prediction)) and normalise(prediction) == normalise(gold)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_predictions(out_dir, ids):
    """Validate the three output files, then return {id: answer}."""
    out_dir = Path(out_dir)
    with open(out_dir / "predictions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    predictions = {r["id"]: r["answer"] for r in rows}
    if len(rows) != len(ids) or set(predictions) != set(ids):
        raise ValueError("predictions.csv must have exactly one row per puzzle")
    for g in read_jsonl(out_dir / "generations.jsonl"):
        if g["tokens"] > 1024:
            raise ValueError(f"{g['id']}: generation over 1,024 tokens")
    info = json.loads((out_dir / "run_info.json").read_text())
    if info["parameters"] > 2_000_000_000 or not info["sha256"]:
        raise ValueError("run_info.json: over 2B parameters or no weight hashes")
    return predictions


def score(gold, predictions):
    """Accuracy per split (averaged over families) and the weighted geometric mean."""
    families = defaultdict(lambda: defaultdict(list))
    for p in gold:
        families[p["split"]][p["family"]].append(correct(predictions[p["id"]], p["answer"]))
    by_family = {s: {f: sum(v) / len(v) for f, v in fs.items()} for s, fs in families.items()}
    splits = {s: sum(fs.values()) / len(fs) for s, fs in by_family.items()}
    objective = None
    if set(splits) == set(WEIGHTS):
        objective = 1.0
        for s, w in WEIGHTS.items():
            objective *= splits[s] ** w
    return {"objective": objective, "splits": splits, "families": by_family}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    gold = read_jsonl(args.gold)
    print(json.dumps(score(gold, read_predictions(args.out_dir, [p["id"] for p in gold])), indent=2))
