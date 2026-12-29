#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python training/scripts/train_lora.py --model weights/base --train data/retrain_e1.jsonl --out runs/E1 \
    --lr 2e-4 --rank 16 --epochs 1 --max-len 1536 --micro-bs 4 --grad-accum 4
