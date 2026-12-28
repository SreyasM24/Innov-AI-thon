"""Scores a predictions.csv on our 720 labelled puzzles with the official scorer. Other ids in the file are ignored.

    python eval/score.py results/predictions.csv
"""
import json, os, sys
import evaluate

labels = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_720.jsonl'), encoding='utf-8')]
answers = evaluate.load_predictions(sys.argv[1])
total, splits, families = evaluate.score({r['id']: answers[r['id']] for r in labels}, labels)
print(f'combined {total:.4f}')
for split, accuracy in splits.items():
    print(f'  {split} {accuracy:.4f}  ' + ', '.join(f'{f} {right}/{n}' for f, (right, n) in sorted(families[split].items())))
