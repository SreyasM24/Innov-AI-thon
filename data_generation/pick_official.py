import json, random, sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
random.Random(0).shuffle(rows)
open(sys.argv[2], 'w', encoding='utf-8').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows[:8000])
