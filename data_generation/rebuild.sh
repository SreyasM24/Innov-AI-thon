#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
KIT=$(realpath "${KIT:-starter_kit}"); TOKENIZER=$(realpath "${TOKENIZER:-weights/base/tokenizer.json}"); export KIT TOKENIZER
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

python data_generation/build_coding_steps.py
python data_generation/pick_official.py "$KIT/data/train.jsonl" "$tmp/official_8000.jsonl"
PYTHONPATH=data_generation python -m logicforge.blend --base "$tmp/official_8000.jsonl" --tests eval/test_720.jsonl --out "$tmp/m1"
cp "$tmp/m1/m1_train.jsonl" data/m1_train.jsonl
python data_generation/build_retrain_data.py
python data_generation/build_combined.py
PYTHONPATH=eval python data_generation/build_maths_mix.py data/combined_train.jsonl data/mix_train.jsonl data/qwen_answers_0.jsonl data/qwen_answers_1.jsonl
(cd data && sha256sum -c SHA256SUMS)
