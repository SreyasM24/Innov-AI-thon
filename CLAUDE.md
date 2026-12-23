# Innov-AI-thon team guide

For Priyangshu, Ali, Sreyas, and each person's Claude. Claude Code reads this file automatically when it is started in this repo.

**Goal:** fine-tune Qwen3-1.7B to solve logic puzzles, including types it has never seen.
**Deadline: 25 Dec 2026, 11:59 PM on Unstop. We submit by 8 PM.**
Rules: `Problem_Statement_with_Rules.pdf`. Original design: `Ali_plan.pdf`. If they disagree with this file, the rules win, then this file.

## Start here

1. `git clone https://github.com/SreyasM24/Innov-AI-thon.git && cd Innov-AI-thon`
2. Start Claude Code in that folder and say: **"I am Ali. Read CLAUDE.md and start my first unfinished task."** (Use your own name.)

Claude: if you don't know who you are working with, ask before you edit anything.

## Who owns what

Only edit your own files. If you need a change in someone else's, message them.

| Person | Owns | Job |
|---|---|---|
| **Priyangshu** | `solve.py`, `eval/`, `tests/`, `CLAUDE.md` | Evaluation, voting vs refinement |
| **Ali** | `data_gen/`, `data/` | Puzzles, mistake analysis, video |
| **Sreyas** | `train/`, `logs/`, `requirements.txt`, `README.md` | Training, weights, submission |

Each person writes their part of the report in their own file: `report/priyangshu.md`, `report/ali.md`, `report/sreyas.md`. Sreyas joins them into the final report (4 pages at most).

## Nobody waits

A first version of every part already works, so all three of us start now.

| You need | Use this until the real one is ready |
|---|---|
| Better puzzles from Ali | The `data/` files already in the repo |
| A trained model from Sreyas | The untouched `Qwen/Qwen3-1.7B` |
| Official data or starter kit | Our own generator and scorer |

These must not change without telling everyone, because all our code depends on them:

- **Puzzle line:** `{"id", "family", "level", "split", "question", "solution", "answer"}`. `split` is `train`, `seen`, `harder` or `unseen`. `solution` ends with `ANSWER: <answer>`.
- **Prompt:** `SYSTEM` in `solve.py`. Training imports it. Changing it after training starts means training again.
- **Output files:** `predictions.csv`, `generations.jsonl`, `run_info.json`.

## Commands

Run everything from the repo root.

```bash
python3 -m unittest discover tests           # before every push; needs no GPU
python3 data_gen/generate.py                 # rebuild data/, same result every time
CUDA_VISIBLE_DEVICES=0 python -m train.train --data data/train_r1.jsonl --out weights/r1
python solve.py --input data/dev_unlabeled.jsonl --output-dir out/r1 --weights-dir weights/r1 --mode one
python3 eval/score.py --gold data/dev.jsonl --out-dir out/r1
```

- `--weights-dir` must be a local folder. For the untouched model: `hf download Qwen/Qwen3-1.7B --local-dir weights/base`
- `--mode` is `one`, `vote` or `refine`. `--samples` is the number of generations per puzzle.
- Quick training check: add `--max-steps 5`.
- Training needs an NVIDIA GPU. A laptop CPU can only do tiny checks.

## Experiments

| Run | Training data | Question |
|---|---|---|
| R0 | None | Where do we start? |
| R1 | `train_r1`: 8 official families | Does training help? |
| R2 | `train_r2`: same size, plus ranking, liars, coded directions | Does variety help unseen types? |
| Final | `train_final`: every type and level | What we submit |

On the best of R1 and R2, compare `one`, `vote` and `refine`. Give `vote` and `refine` the same `--samples`.

**Never train R1 or R2 on syllogisms, family + ranking mixes, or levels 4-5.** They are our test of unseen and harder puzzles. The final model trains on them, so its dev score is not a fair measure. Report R1 and R2 instead.

## Tasks

Tick a box in the same push as the work.

### Priyangshu
- [ ] Score R0 with thinking off and on (`--thinking`)
- [ ] Compare `vote` and `refine` on R0, then on the best trained model
- [ ] Count how often refinement fixes a wrong answer and how often it breaks a right one
- [ ] Time a full run on 2,000 puzzles; choose the final `--mode` and `--samples` defaults in `solve.py`
- [ ] Write `report/priyangshu.md`: results tables, voting vs refinement

### Ali
- [ ] Read 50 puzzles across all families; fix anything unclear or wrong
- [ ] Make seating read like the official example in the rules: no seat numbers, "immediate neighbour", "right end", everyone facing south
- [ ] Add more wordings per clue. In `r.say(...)` the last wording is used only in tests, so add new ones before it
- [ ] Tell everyone when the data is frozen: **24 Dec, 12 PM**
- [ ] Sort 50 wrong answers: misread clue, wrong logic, wrong arithmetic, ran out of space, wrong format
- [ ] Write `report/ali.md` (data, mistakes) and record the video, exactly 3:00

### Sreyas
- [ ] Get a GPU and run training with `--max-steps 5`
- [ ] Train R1 and R2 on the frozen data; push `logs/`, share weights privately
- [ ] Train the final model by **25 Dec, 12 PM**; put its SHA-256 hashes in the README
- [ ] Pin `requirements.txt` to the versions in Appendix B of the rules and test a clean install
- [ ] Write `README.md` and `report/sreyas.md`: setup, how to reproduce, hardware, GPU hours, AI tools and models used
- [ ] Submit on Unstop by **25 Dec, 8 PM**

## Git

Work on `main`, in small pushes. Separate files mean few conflicts.

```bash
git add <your files>          # never "git add ."
git commit -m "What changed"
git pull --rebase origin main
python3 -m unittest discover tests
git push origin main
```

If a rebase conflicts in a file you don't own, run `git rebase --abort` and message its owner. Never force-push.

**Never push** model weights, `.env`, or any API key. Keep weights private until the deadline: publishing them early disqualifies us.

## Rules for Claude

- Follow the ownership table, even if a fix elsewhere looks easy. Report it instead.
- Pull before you start. Run the tests before you say something works.
- Report real numbers only, including bad ones. Never invent or estimate a result.
- Commit or push only when your person asks.
- `solve.py` may not read the puzzle text except to pass it to the model. No solvers, lookup tables or hard-coded answers there.
- At most 1,024 new tokens per generation, 2B parameters in total and 120 minutes for the run. Breaking the time limit scores 0.
- Do not share code, data or weights with other teams.

## Check-ins

**24 Dec, 12 PM:** data frozen, R0 scored. **24 Dec, 10 PM:** R1 and R2 scored, pick the best. **25 Dec, 12 PM:** final model ready; nobody changes it after this.

Message format, so anyone can paste it into their Claude:

> **Done:** ... **Pushed:** yes/no **Next:** ... **Blocked by:** ...
