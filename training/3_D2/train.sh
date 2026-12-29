#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python training/scripts/train_lora.py --model weights/base --train data/mix_train.jsonl --out runs/D2 --init-adapter runs/C2/adapter \
    --lr 1e-4 --rank 16 --epochs 1 --max-len 1536 --micro-bs 4 --grad-accum 4
