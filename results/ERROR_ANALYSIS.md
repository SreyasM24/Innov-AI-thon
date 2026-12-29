# Error analysis

The submitted run (`final_run_51.3/`) on our 720 labelled puzzles: 371 right, 349 wrong.

| Outcome | Puzzles | Share |
|---|---|---|
| Right | 371 | 52% |
| Never right: no solver ever wrote the right answer | 152 | 21% |
| Outvoted: the right answer was there but lost the vote | 122 | 17% |
| C2 and D2 agreed on a wrong answer | 75 | 10% |

One "never right" puzzle is a special case: C2 and D2 both answered 96.5 to a question that asks for a whole number.

## What improved, and what is still weak

Against the unchanged Qwen with the official solver, harder puzzles went from 15.0% to 43.4% (2.9 times), seen puzzles from 32.5% to 70.0%, and unseen ones only from 43.0% to 46.0%. More than half of the harder and unseen puzzles are still wrong:

| Split | Wrong | Never right | Outvoted | Agreed, wrong |
|---|---|---|---|---|
| Harder | 181 of 320 | 85 | 59 | 37 |
| Unseen | 108 of 200 | 52 | 39 | 17 |

What we would try next (not tested):

- **Never right:** train on more puzzle types and longer chains of steps.
- **Outvoted:** weight each vote by how reliable the solver is. Simply doubling the adapters' votes did not help (see [EXPERIMENTS.md](EXPERIMENTS.md)).

For the third group we found no fix yet. In replays, checking agreed answers with 2 or 3 Qwen tries did not raise the total (48.8 and 50.3 against 50.5).

## Per type

Number of right answers for C2, D2 and the final vote, then the kind of mistake.

| Split | Type | Puzzles | C2 | D2 | Final | Never right | Outvoted | Agreed, wrong |
|---|---|---|---|---|---|---|---|---|
| Seen | Arithmetic | 25 | 21 | 19 | **20** | 1 | 2 | 2 |
| Seen | Blood relations | 25 | 20 | 18 | **18** | 2 | 2 | 3 |
| Seen | Clocks and calendars | 25 | 17 | 13 | **14** | 3 | 4 | 4 |
| Seen | Coding | 25 | 21 | 23 | **22** | 0 | 1 | 2 |
| Seen | Direction | 25 | 19 | 19 | **19** | 1 | 1 | 4 |
| Seen | Scheduling | 25 | 12 | 11 | **13** | 2 | 7 | 3 |
| Seen | Seating | 25 | 10 | 9 | **16** | 5 | 2 | 2 |
| Seen | Series | 25 | 19 | 18 | **18** | 1 | 5 | 1 |
| Harder | Arithmetic | 40 | 10 | 11 | **18** | 15 | 6 | 1 |
| Harder | Blood relations | 40 | 13 | 14 | **10** | 8 | 16 | 6 |
| Harder | Clocks and calendars | 40 | 3 | 3 | **12** | 13 | 12 | 3 |
| Harder | Coding | 40 | 16 | 14 | **12** | 18 | 6 | 4 |
| Harder | Direction | 40 | 27 | 28 | **28** | 3 | 3 | 6 |
| Harder | Scheduling | 40 | 7 | 5 | **12** | 14 | 7 | 7 |
| Harder | Seating | 40 | 8 | 13 | **17** | 12 | 5 | 6 |
| Harder | Series | 40 | 31 | 29 | **30** | 2 | 4 | 4 |
| Unseen | Inequalities | 40 | 7 | 10 | **25** | 6 | 3 | 6 |
| Unseen | Knights and knaves | 40 | 9 | 14 | **19** | 3 | 10 | 8 |
| Unseen | Machine | 40 | 3 | 12 | **9** | 13 | 16 | 2 |
| Unseen | New operators | 40 | 1 | 1 | **8** | 25 | 6 | 1 |
| Unseen | Pipes | 40 | 7 | 28 | **31** | 5 | 4 | 0 |

## Weak types and why

- **New operators (8 of 40).** The adapters solve 1 each. A typical slip is translating only some of the symbols. In `u-operators-f915bbf08a5d`, `7 - 8 ÷ 9 × 3 + 2 ÷ 8` should become `7 × 8 + 9 ÷ 3 - 2 + 8 = 65`. C2 left the last `÷` unchanged and got 58.75.
- **Harder blood relations (10 of 40).** C2 solves 13 alone and D2 14. In 16 puzzles a solver had the right answer but was outvoted.
- **Harder coding (12 of 40).** C2 solves 16 alone. C2 and D2 disagreed on 24 of the 40, and the vote got none of those right. In `h-coding-fabb452948ad`, C2 found a rule for one of the two example words and used it without checking the other.
- **Machine (9 of 40).** D2 alone solves 12, but 16 right answers were outvoted.
- **Harder scheduling and clocks (12 of 40 each).** Most failures were never solved by anyone or were outvoted.

## Risks of the voting rule

- **Agreement can be wrong.** C2 and D2 agreed on 263 seen and harder puzzles and were right on 205 (78%). On unseen types they agreed on 30 and were right on only 13, and those puzzles never reach the generalist. Knights and knaves suffers most.
- **Long answers are usually wrong.** 422 of 1,930 Qwen tries used all 1,000 tokens. Of these, 15% were right, against 26% of the shorter ones.
