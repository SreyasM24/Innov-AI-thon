# Two Specialists and a Generalist

Innov-AI-tion 2027, "Small Brain, Big Reasoning". Team: Priyangshu, Ali and Sreyas.

Our solver is one Qwen3-1.7B with two small unmerged LoRA adapters and a vote. It has **1,755,440,128 parameters** (limit 2.0B), scores **51.3** on our 720 test puzzles (untrained Qwen with the official solver: 28.8), and answers 2,000 puzzles in 106.3 minutes on one Kaggle T4 (limit 120).

## Architecture

![Flowchart of the solver and of how its adapters were trained](docs/architecture.svg)

1. **Two specialists answer first.** C2 and D2 each answer every puzzle once. If they agree, that answer is final.
2. **The generalist takes the rest.** The unchanged Qwen tries again in rounds, at most 8 and only while time allows. Each adapter and each try has one vote, and a lead of 2 votes ends the puzzle.
3. **There is always an answer.** If a try has no answer after 1,000 tokens, we append the fixed text `ANSWER:` and the same model completes it. Every generation stays within 1,024 new tokens.

The code never reads a puzzle. It passes the text to the model and compares the model's own answers.

## What is new

Fine-tuning a small model on puzzles makes it better at the types it saw and worse at the types it did not. On our test, C2 rose from 32.5% to 69.5% on seen types but fell from 43.0% to 13.5% on unseen ones. Our ideas all address that trade-off.

| Idea | Why it matters | Evidence on our puzzles |
|---|---|---|
| **Agreement is the router.** Two specialists decide by agreeing or disagreeing who should answer | No router model, no puzzle-type detection and no reading of the puzzle text | On seen and harder types, agreed answers are right 78% of the time; the vote on the other puzzles is right 29% of the time |
| **The untrained model is kept as the generalist** | The adapters stay unmerged, so the original Qwen is still there at no extra cost. Both adapters together add only 2% parameters | Adding Qwen's tries to C2 and D2 gives 51.3, against 41.5 for the best adapter alone |
| **The model repairs its own forgetting.** D2 learns from maths solutions that the unchanged Qwen wrote itself, mixed with old puzzles | Brings back general reasoning without a larger teacher model | Unseen types: 13.5% for C2, 32.5% for D2 |
| **Effort goes where the specialists disagree** | Several tries per puzzle fit into the 120 minutes | 60% of the 2,000 puzzles needed no extra try |

The building blocks are known: LoRA (Hu et al. 2021), voting over samples (self-consistency, Wang et al. 2022), stopping the vote early (Adaptive-Consistency, Aggarwal et al. 2023) and training on a model's own correct answers (STaR, Zelikman et al. 2022). Our contribution is how we combine them, with specialist agreement as the router.

## Run it

Python 3.14 and one GPU. The run itself needs no internet.

First download the weights into `weights/`: the link and hashes are in [WEIGHTS.md](WEIGHTS.md). Then run this script from the repo root. It installs the packages, checks the weights, solves the puzzles and validates the output:

```bash
set -e
INPUT=test_inputs.jsonl

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
(cd weights && sha256sum -c ../weights_sha256.txt)

python solve.py --input "$INPUT" --output-dir out/ --weights-dir weights/
python eval/validate.py out/predictions.csv "$INPUT" out/generations.jsonl
```

**Quick test** on 8 puzzles, to check the setup before a full run (took 240 seconds on a Kaggle T4, including loading the models):

```bash
head -n 8 eval/inputs_2000.jsonl > quick.jsonl
python solve.py --input quick.jsonl --output-dir quick_out/ --weights-dir weights/
```

`solve.py` uses vLLM. If vLLM fails, `solve_vote.py` answers with Transformers in the time that is left. The output folder gets `predictions.csv`, `generations.jsonl` and `run_info.json`; nothing is written anywhere else.

**Names:** the code, its output and the weights folder call C2 "H1" and D2 "H2".

**Same code as the timed run:** after that run we only removed comments and docstrings from `solve.py` and `solve_vote.py`. The timed originals are packed inside `results/final_run_51.3/timed_run.ipynb` (SHA-256 `c5a8f0b5...` and `b797f6c0...`).

## Results

720 labelled puzzles of our own (`eval/test_720.jsonl`), scored with the official scorer:

| | Seen | Harder | Unseen | Combined |
|---|---|---|---|---|
| Unchanged Qwen, official solver | 32.5 | 15.0 | 43.0 | 28.8 |
| C2 alone | 69.5 | 35.9 | 13.5 | 29.6 |
| D2 alone | 65.0 | 36.6 | 32.5 | 41.5 |
| **Final solver** | 70.0 | 43.4 | 46.0 | **51.3** |
| Final solver, repeat run | 71.0 | 42.8 | 47.0 | 51.7 |

The harder and unseen puzzles are our own guess at the hidden test, and we chose C2 + D2 on these same puzzles, so 51.3 is probably a little optimistic.

**Improvement:** harder puzzles went from 15.0% to 43.4%, 2.9 times better than the untrained model. **Still weak:** more than half of the harder and unseen puzzles are wrong. [ERROR_ANALYSIS.md](results/ERROR_ANALYSIS.md) explains why and what we would try next.

All tests, including the failed ones, are in [EXPERIMENTS.md](results/EXPERIMENTS.md), and the weak types in [ERROR_ANALYSIS.md](results/ERROR_ANALYSIS.md). To score and validate the submitted run again:

    python eval/score.py results/final_run_51.3/predictions.csv
    python eval/validate.py results/final_run_51.3/predictions.csv eval/inputs_2000.jsonl results/final_run_51.3/generations.jsonl

## Train it again

One Kaggle T4, Python 3.13, with Qwen3-1.7B in `weights/base`. The order matters: C2 continues from E1, and D2 from C2.

```bash
pip install -r training/requirements.txt
bash training/1_E1/train.sh
bash training/2_C2/train.sh
bash training/3_D2/train.sh
```

| Run | Role | GPU hours (T4) |
|---|---|---|
| E1 | Starting point of C2, not submitted | 1.28 |
| C2 | Submitted as `adapter_h1` | 1.79 |
| D2 | Submitted as `adapter_h2` | 0.69 |

Each result is in `runs/<name>/adapter`. Settings: LoRA rank 16, alpha 32, learning rate 2e-4 (D2: 1e-4) with cosine decay and 3% warm-up, 1 epoch, effective batch 16, fp16, seed 42.

`logs/` has the settings, loss and learning rate, GPU hours and weight hash of each run. The notebook next to each `train.sh` is the one we ran on Kaggle; the C2 and D2 notebooks also train C1 and D1, which we do not submit. E1 was trained with an earlier version of `train_lora.py`; its only differences are an unused option and no `--init-adapter`.

The training data is in `data/`. [DATA_SOURCES.md](data/DATA_SOURCES.md) explains every file and how to rebuild it.

## Folders

| Path | Contents |
|---|---|
| `solve.py`, `solve_vote.py` | Inference and its backup |
| `WEIGHTS.md`, `weights_sha256.txt` | Weights link, parameter count, hashes |
| `training/` | One folder per run, plus the shared code in `scripts/`, `src/` and `starter_kit/` |
| `data_generation/` | Puzzle generators and the scripts that build the training files. `make_puzzles.py` makes the harder puzzles |
| `data/` | All training data |
| `logs/` | Training logs of E1, C2 and D2 |
| `results/` | Output of the submitted run, experiments, error analysis |
| `eval/`, `tests/` | Our test, the official scorer and validator; unit tests (`python -m unittest discover tests`) |
| `docs/` | Technical report, flowchart, AI tools |

The solvers in `data_generation/` only make and check training data; `solve.py` never uses them.

## Tools, models and licences

- **Base model:** Qwen3-1.7B by the Qwen team, Apache 2.0.
- **Data:** the official starter kit, puzzles from our own generators, and GSM8K (Cobbe et al. 2021, MIT licence).
- **Models that made training data:** only the unchanged Qwen3-1.7B, which wrote the maths solutions for D2.
- **Official starter-kit code, unchanged:** `training/starter_kit/train_sft.py`, `eval/evaluate.py`, `eval/validate.py`. `solve_vote.py` and `train_lora.py` build on the kit's scripts.
- **Libraries:** PyTorch, Transformers, PEFT, Accelerate, vLLM.
- **AI tools:** all three team members used Claude Code and Claude (claude.ai) for planning, code, notebooks, analysis and drafting. See [AI_TOOLS.md](docs/AI_TOOLS.md).
