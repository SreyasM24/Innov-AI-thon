# Experiments

Unless a line says otherwise, scores are percentages on our own 720 labelled puzzles (`eval/test_720.jsonl`): 200 seen, 320 harder, 200 unseen, scored with the official scorer. The harder and unseen parts are our own guess at the hidden test.

## Timed runs of the full solver

2,000 puzzles on one T4, limit 120 minutes.

| Solver | Seen | Harder | Unseen | Combined |
|---|---|---|---|---|
| H1 + H2 + Qwen, run 1 | 59.5 | 39.7 | 43.5 | 46.5 |
| H1 + H2 + Qwen, run 2 | 58.5 | 38.8 | 41.5 | 45.1 |
| C1 + C2 + Qwen, run 1 | 67.5 | 40.3 | 42.0 | 47.8 |
| C1 + C2 + Qwen, run 2 | 65.5 | 40.3 | 44.0 | 48.3 |
| **C2 + D2 + Qwen, submitted** (106.3 minutes) | 70.0 | 43.4 | 46.0 | **51.3** |
| C2 + D2 + Qwen, repeat (105.3 minutes) | 71.0 | 42.8 | 47.0 | 51.7 |

The C2 in the last two rows was trained again with the same data and settings as the C2 in the C1 + C2 rows.

## One model alone

| Model | What we tried | Seen | Harder | Unseen | Combined |
|---|---|---|---|---|---|
| Qwen | Unchanged, official solver | 32.5 | 15.0 | 43.0 | 28.8 |
| Qwen + forced answer | Append `ANSWER:` when it runs out of tokens | 36.5 | 20.3 | 44.0 | 33.0 |
| First E1 | 8,000 official puzzles | 56.0 | 14.1 | 17.5 | 23.2 |
| M1 | E1's data, 2,000 rows swapped for skill mixes | 50.5 | 10.9 | 19.0 | 21.6 |
| H1 | Official + harder puzzles | 52.0 | 38.1 | 14.5 | 28.4 |
| H2 | The same, starting from the first E1 | 60.5 | 36.2 | 14.0 | 28.9 |
| H2+ | H2 trained further | 56.0 | 30.0 | 11.0 | 24.2 |
| R1-A | New adapter, 10,000 puzzles with a few extra types | 48.5 | 29.4 | 32.0 | 35.3 |
| R1-B | New adapter, 12,000 puzzles with more extra types | 48.0 | 30.9 | 35.5 | 37.3 |
| C1 | H1's puzzles, new coding solutions | 58.0 | 35.9 | 15.5 | 29.6 |
| **C2** | The same, starting from the new E1 | 69.5 | 35.9 | 13.5 | 29.6 |
| D1 | C1 + maths and review | 56.0 | 33.1 | 21.5 | 32.6 |
| **D2** | C2 + maths and review | 65.0 | 36.6 | 32.5 | 41.5 |

D1, H2+, R1-A and R1-B were scored on answers saved in their training runs, the others as in the report. D2 scored 40.3 in its training run and 41.5 in the final run.

## What did not work

- **Training on official puzzles only.** Seen types improved by over 20 points, unseen types lost over 25, and the total fell below the untrained model.
- **Weaker E1.** Scaling the first E1 to 50% or 75% strength gave 22.0 and 23.6, against 29.4 for plain Qwen (920-puzzle version of the test).
- **Skill mixes (M1).** 21.6, below E1.
- **Training H2 further (H2+).** All three parts got worse.
- **Extra puzzle types in one adapter (R1-A, R1-B).** Better on unseen types, but worse on seen and harder ones than C2. In replays, no pair with them beat C2 + D2.
- **Thinking mode.** On 400 seen puzzles: 32.8% with it, 34.0% without. 47% of its answers hit the token limit.
- **Repeating Qwen's middle layers.** On 720 new puzzles it fixed 68 and broke 68.
- **Eight answers from each adapter.** The best of six voting rules reached 51.7 with H1 and H2, but needs about 7 to 8 hours on one T4.

## Which combination?

We replayed the vote with saved answers of 11 adapters and other saved Qwen answers. Scores are averages over random orders of Qwen's tries, with at most 6 tries.

| Replay | Combined |
|---|---|
| Qwen only | 36.8 |
| D2 + Qwen | 42.7 |
| C1 + C2 + Qwen | 48.2 |
| **C2 + D2 + Qwen**, best of all 55 pairs | 51.0 |
| Best of all 165 trios: both trainings of C2, and D2 | 51.7 |
| C2 + D2 + Qwen, adapter answers count double | 52.1 |

We kept C2 + D2. Choosing the best setup on half of the puzzles and testing it on the other half gained only 0.14 points over C2 + D2. Double votes changed our two real timed runs by -0.5 and 0.0 points.

## Is agreement a good router?

Replay with saved answers of C2, D2 and Qwen: average of 30 random orders, at most 6 Qwen tries. An agreed answer is overruled only if all of Qwen's checks give the same other answer.

| Rule | Seen | Harder | Unseen | Combined | Qwen tokens |
|---|---|---|---|---|---|
| **Agreement is final (ours)** | 68.4 | 42.3 | 46.1 | 50.5 | 1.00x |
| Overruled by 2 checks | 59.5 | 40.1 | 48.9 | 48.8 | 1.24x |
| Overruled by 3 checks | 63.7 | 41.8 | 48.3 | 50.3 | 1.26x |

Checking agreed answers helps unseen types but hurts seen ones more, and costs about 25% more tokens. So we keep agreement as final.
