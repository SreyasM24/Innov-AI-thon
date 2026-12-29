#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
KIT=$(realpath "${KIT:-starter_kit}"); TOKENIZER=$(realpath "${TOKENIZER:-weights/base/tokenizer.json}")
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
python data_generation/pick_official.py "$KIT/data/train.jsonl" "$tmp/official_8000.jsonl"
python data_generation/make_puzzles.py --kit "$KIT" --used "$tmp/official_8000.jsonl" \
    --tests data_generation/excluded_questions.jsonl --tokenizer "$TOKENIZER" --out "$tmp/run6"
python - "$tmp/run6/run6_train.jsonl" data/run6_train.jsonl <<'PY'
import json, sys
new, old = ([json.loads(l) for l in open(p, encoding='utf-8')] for p in sys.argv[1:])
blood = [r['id'].startswith('h-blood-') for r in old]
assert len(new) == len(old) and blood == [r['id'].startswith('h-blood-') for r in new], 'different layout'
assert all(a == b for a, b, x in zip(new, old, blood) if not x), 'a row differs'
print(f'OK: {blood.count(False)} rows identical, {blood.count(True)} blood-relation rows newly drawn')
PY
