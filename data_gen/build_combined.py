"""Builds data/combined_train.jsonl, the training file of C1 and C2: run 6's puzzles, with its coding puzzles replaced.

    python data_gen/build_combined.py
"""
import json, random
from build_coding_steps import HOME, KIT, ROOT

load = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
coding = {x['question']: x for n in ('e1', 'm1') for x in load(f'{HOME}retrain_{n}.jsonl') if x['family'] == 'coding'}
hard = [x for x in coding.values() if x['difficulty'] == 4]
easy = [x for x in coding.values() if x['difficulty'] != 4]
rng = random.Random(0)
rows = [x for x in load(HOME + 'run6_train.jsonl') if x['family'] != 'coding'] + hard + rng.sample(easy, 2500 - len(hard))
rng.shuffle(rows)
banned = {x['question'] for p in (ROOT + 'eval/test_720.jsonl', HOME + 'coding_fresh_test.jsonl', KIT + 'dev.jsonl') for x in load(p)}
assert not banned & {x['question'] for x in rows}, 'a test puzzle is in the training data'
assert len({x['question'] for x in rows}) == len(rows), 'a puzzle is there twice'
open(HOME + 'combined_train.jsonl', 'w', encoding='utf-8').writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in rows)
print(len(rows), 'puzzles in combined_train.jsonl')
