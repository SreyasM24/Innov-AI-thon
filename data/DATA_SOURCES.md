# Data sources

| Source | Licence or origin | Used for |
|---|---|---|
| Official starter kit | Provided by the organisers | E1 and C2, and through C2's puzzles also D2 |
| Our own puzzles | Our generators in `data_generation/` | E1, C2 and D2 |
| GSM8K training set (Cobbe et al. 2021) | MIT | Questions for D2 |
| Plain Qwen3-1.7B's answers to GSM8K | Made by us with the base model (Apache 2.0) | Solutions for D2 |

## Files

| File | Rows | What it is |
|---|---|---|
| `retrain_e1.jsonl` | 9,496 | **Trains E1.** 8,000 official puzzles, most coding solutions rewritten, more coding puzzles added |
| `combined_train.jsonl` | 11,250 | **Trains C2.** 3,850 official + 4,900 of our harder ones + 2,500 coding |
| `mix_train.jsonl` | 5,506 | **Trains D2.** 2,754 GSM8K questions with plain Qwen's own correct solutions + 2,752 puzzles from `combined_train.jsonl` |
| `gsm8k_train.jsonl` | 7,473 | Input: the public GSM8K training set |
| `qwen_answers_0.jsonl`, `qwen_answers_1.jsonl` | 4,500 together | Plain Qwen's answers to 4,500 GSM8K questions. Only finished, correct ones go into `mix_train.jsonl` |
| `run6_train.jsonl` | 10,000 | Input: 4,400 official + 5,600 of our harder ones (ids starting with `h-`) |
| `m1_train.jsonl`, `retrain_m1.jsonl` | 8,000 / 9,496 | Intermediate files. Only their coding puzzles are used |
| `coding_fresh_test.jsonl` | 60 | New coding puzzles, kept out of training |

Of the 2,500 coding puzzles, 1,300 are official and 1,200 are ours. In most of them the solution calculates every step instead of only stating the rule.

No question of our 720-puzzle test appears word for word in the training files. `data_generation/excluded_questions.jsonl` has the 2,000 evaluation questions that were kept out of `run6_train.jsonl`.

## Rebuild the files

From the official starter kit (needs numpy and tokenizers, no GPU):

    KIT=path/to/starter_kit TOKENIZER=weights/base/tokenizer.json bash data_generation/rebuild.sh

This gives exactly the same bytes, checked with `SHA256SUMS`. It takes `run6_train.jsonl` as an input, which has its own check (about 10 minutes):

    KIT=path/to/starter_kit TOKENIZER=weights/base/tokenizer.json bash data_generation/rebuild_run6.sh

That check runs `make_puzzles.py` with its seed, 6. Of the 10,000 rows, 9,300 come out identical and in the same place. The other 700, the harder blood-relation puzzles, are newly drawn on every run, because that generator loops over a Python set of names, whose order changes between runs. To reproduce the training, use the files in this folder: they are the ones we trained on.

`rebuild.sh` starts from Qwen's saved maths answers. To make those again (one T4 per command, needs vLLM; small differences between GPUs are possible):

    PYTHONPATH=training/src python data_generation/make_math.py weights/base data/gsm8k_train.jsonl data/qwen_answers_0.jsonl 0 2
    PYTHONPATH=training/src python data_generation/make_math.py weights/base data/gsm8k_train.jsonl data/qwen_answers_1.jsonl 1 2
