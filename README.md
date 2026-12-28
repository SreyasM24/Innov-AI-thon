# Two Specialists and a Generalist

Innov-AI-tion 2027, "Small Brain, Big Reasoning". Team: Priyangshu, Ali and Sreyas.

One Qwen3-1.7B, two small unmerged LoRA adapters and a vote. **1,755,440,128 parameters** (limit 2.0B).

## How it works
1. Both adapters answer every puzzle. If they agree, that answer is final.
2. On the other puzzles, the unchanged Qwen tries in rounds (at most 8, as time allows). Each adapter and each try has one vote. A lead of 2 votes ends the puzzle.
3. A try with no answer after 1,000 tokens gets the fixed text `ANSWER:`, and the same model completes it. Every generation stays within 1,024 new tokens.

The code never reads a puzzle. It passes it to the model and compares the models' own answers.

## Names

| In the report and logs | Folder in `weights/` | Name inside `solve.py` and its output |
|---|---|---|
| **C1** | `adapter_h1` | H1 |
| **C2** | `adapter_h2` | H2 |

`solve.py` and `solve_vote.py` are exactly the files of our timed run, so we kept their older names.

## Run it
Python 3.14, one GPU, no internet needed.

    pip install -r requirements.txt
    python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/

`solve.py` uses vLLM. If vLLM fails, `solve_vote.py` answers with Transformers in the time that is left. It writes only to the output folder: `predictions.csv`, `generations.jsonl` and `run_info.json`.

    weights/base          Qwen/Qwen3-1.7B, revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
    weights/adapter_h1    C1
    weights/adapter_h2    C2

**Download:** [TODO: weights link with a fixed version]. SHA-256 hashes: `weights_sha256.txt`. Check them with `cd weights && sha256sum -c ../weights_sha256.txt`.

## Results
Our own 720 labelled puzzles (`eval/test_720.jsonl`), scored with the official scorer:

| | Seen | Harder | Unseen | Combined |
|---|---|---|---|---|
| Final solver | 67.5 | 40.3 | 42.0 | **47.8** |

2,000 puzzles took 105.3 minutes on one Kaggle T4 (limit 120). The output of that run is in `results/`. Ablations and error analysis are in `report/technical_report.pdf`.

    python eval/score.py results/predictions.csv
    python eval/validate.py results/predictions.csv eval/inputs_2000.jsonl results/generations.jsonl

## Train it again
On one Kaggle T4 for each command, with `pip install -r requirements-train.txt`. The order matters: C2 continues from E1.

    # E1: only the starting point of C2 (1.28 GPU hours)
    python train/scripts/train_lora.py --model weights/base --train data/retrain_e1.jsonl --out runs/E1 --micro-bs 4 --grad-accum 4
    # C1 (1.63 GPU hours)
    python train/scripts/train_lora.py --model weights/base --train data/combined_train.jsonl --out runs/C1 --micro-bs 4 --grad-accum 4
    # C2 (1.67 GPU hours)
    python train/scripts/train_lora.py --model weights/base --train data/combined_train.jsonl --out runs/C2 --micro-bs 4 --grad-accum 4 --init-adapter runs/E1/adapter

Each result is in `runs/<name>/adapter`. Settings: LoRA rank 16, alpha 32, learning rate 2e-4 (cosine, 3% warm-up), 1 epoch, effective batch 16, fp16, seed 42.

`logs/` has the settings, loss and learning rate, GPU hours and weight hash of each run. We trained on Kaggle with the notebooks in `notebooks/`. E1 was trained with an earlier version of `train_lora.py`; its only differences are an unused option and no `--init-adapter`.

## Data

| File in `data/` | Puzzles | What it is |
|---|---|---|
| `combined_train.jsonl` | 11,250 | **Trains C1 and C2.** 3,850 official + 4,900 of our harder ones + 2,500 coding |
| `retrain_e1.jsonl` | 9,496 | **Trains E1.** 8,000 official puzzles, most coding solutions rewritten, more coding puzzles added |
| `run6_train.jsonl` | 10,000 | Input: 4,400 official + 5,600 of our harder ones (ids starting with `h-`) |
| `m1_train.jsonl`, `retrain_m1.jsonl` | 8,000 / 9,496 | Intermediate files. Only their coding puzzles are used |
| `coding_fresh_test.jsonl` | 60 | New coding puzzles, kept out of training |

Of the 2,500 coding puzzles, 1,300 are official and 1,200 are ours. In most of them the solution calculates every step instead of only stating the rule.

Rebuild these files from the official starter kit (needs numpy and tokenizers, no GPU):

    KIT=path/to/starter_kit TOKENIZER=weights/base/tokenizer.json bash data_gen/rebuild.sh

This gives exactly the same bytes, checked with `data/SHA256SUMS`. The one exception is `run6_train.jsonl`, which the script takes as an input: [TODO: add the generator of the `h-` puzzles to `data_gen/`].

The solvers in `data_gen/` only make and check training data. `solve.py` never uses them. No question of the 720-puzzle test appears word for word in the training files.

## Folders

| Folder | Contents |
|---|---|
| `solve.py`, `solve_vote.py` | Inference |
| `train/`, `notebooks/` | Training code and the Kaggle notebooks |
| `data_gen/`, `data/` | Data generation and all training data |
| `logs/` | Training logs of E1, C1 and C2 |
| `eval/`, `results/` | Our test, the official scorer and validator, output of the timed run |
| `tests/` | `python -m unittest discover tests` |

## Tools, models and licences
- **Base model:** Qwen3-1.7B by the Qwen team, Apache 2.0.
- **Data:** the official starter kit, and puzzles from our own generators.
- **Official starter-kit code, unchanged:** `train/starter_kit/train_sft.py`, `eval/evaluate.py`, `eval/validate.py`. `solve_vote.py` and `train_lora.py` build on the kit's scripts.
- **Libraries:** PyTorch, Transformers, PEFT, Accelerate, vLLM.
- **AI tools:** Claude Code, for code, analysis and drafting. [TODO: Ali and Sreyas add theirs, including any model used to make puzzles]
