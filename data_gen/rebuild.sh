#!/bin/bash
# Rebuilds the training files in data/ and compares them with data/SHA256SUMS. Needs numpy and tokenizers.
#   KIT=path/to/starter_kit TOKENIZER=weights/base/tokenizer.json bash data_gen/rebuild.sh
# Not rebuilt: run6_train.jsonl, which is an input here (see README, "Data").
set -euo pipefail
cd "$(dirname "$0")/.."
KIT=$(realpath "${KIT:-starter_kit}"); TOKENIZER=$(realpath "${TOKENIZER:-weights/base/tokenizer.json}"); export KIT TOKENIZER
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

python data_gen/build_coding_steps.py                       # coding_fresh_test.jsonl, plus two files of an ablation
python - "$KIT/data/train.jsonl" "$tmp/official_8000.jsonl" <<'PY'
import json, random, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
random.Random(0).shuffle(rows)                              # as the starter kit's train_sft.py picks its 8,000 puzzles
open(sys.argv[2], 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows[:8000])
PY
PYTHONPATH=data_gen python -m logicforge.blend --base "$tmp/official_8000.jsonl" --tests eval/test_720.jsonl --out "$tmp/m1"
cp "$tmp/m1/m1_train.jsonl" data/m1_train.jsonl
python data_gen/build_retrain_data.py                       # retrain_e1.jsonl (E1) and retrain_m1.jsonl
python data_gen/build_combined.py                           # combined_train.jsonl (C1 and C2)
(cd data && sha256sum -c SHA256SUMS)
