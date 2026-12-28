"""Training data for the retrained E1 and M1: their old data, with coding solutions that really calculate each step.

    python data_gen/build_retrain_data.py        # writes retrain_e1.jsonl and retrain_m1.jsonl

The first test (build_coding_steps.py) got more puzzles right but often ran out of tokens while searching. Shorter here:
"opposite letters, then shift" means code + letter is constant, so differences and sums replace the opposite-letter
tries; and the ratio of the two ranges tells which multiplier to try first. Only the solutions change, not the rules.
"""
import hashlib, json, random, re, sys
from collections import Counter
import build_coding_steps as b
from build_coding_steps import HOME, KIT, ORDERS, ORDER_NAME, ORDER_STEP, let, num, pattern, spell, value, wrap

E1_DATA = '5d932ced7ea653b780f251356b5ee747fbeac586b9bd2fa224b3feb31e3cba3a'      # sha256 in E1's train_metrics.json
M1_DATA = HOME + 'm1_train.jsonl'
MAX_TOKENS = 700
numbers_of = lambda w: [num(c) for c in w]


def mod_text(expr, x):
    return f'{expr}={x}' + (f'+26={x + 26}' if x < 1 else f'-26={x - 26}' if x > 26 else '')


def test_order(L, label, code, ns, m, mod):
    """Looks for a pattern in code - m x letter, then in code + m x letter. Returns (sign, pattern) or None."""
    for sign, name in ((1, 'code - letter'), (-1, 'code + letter')):
        t = f'{m}x' if m > 1 else ''
        raw = [c - sign * m * n for c, n in zip(code, ns)]
        say = [mod_text(f'{c}{"-" if sign > 0 else "+"}{t}{n}', x) if mod else f'{c}{"-" if sign > 0 else "+"}{t}{n}={x}' for c, n, x in zip(code, ns, raw)]
        d = [wrap(x) if mod else x for x in raw]
        line = f'{label}, {name.replace("letter", t + "letter")}: ' + ', '.join(say[:3])
        if not pattern(d[:3], mod)[0]:
            L.append(line + ': no pattern.'); continue
        p, why = pattern(d, mod)
        L.append(line + ', ' + ', '.join(say[3:]) + '.')
        L.append(f'{", ".join(map(str, d))}: ' + (re.sub(r' \(after.*?\)', ' (after 26 comes 1)', why) + '.' if p else 'no pattern.'))
        if p: return sign, p
    return None


def finish(L, order, sign, p, m, query, decode, mod):
    """States the rule and applies it to the query, forwards or backwards."""
    at = lambda i: wrap(value(p, i, 26)) if mod else value(p, i, 0)
    t = f'{m} x ' if m > 1 else ''
    kind, a, step = p
    series = {'all': f'{at(0)}', 'turn': f'{at(0)} and {at(1)} in turn', 'grow': f'{at(0)}, {at(1)}, {at(2)}, ...'}[kind]
    L.append('Rule: ' + (ORDER_STEP[order] + ', then ' if order else '') + (f'code = {t}letter + k' if sign > 0 else f'code = k - {t}letter') + f', with k = {series}.')
    if not decode:
        w = ORDERS[order](query)
        L.append(f'{query}' + (f', {ORDER_NAME[order]}' if order else '') + f' = {spell(w)}')
        out, say = [], []
        for i, n in enumerate(numbers_of(w)):
            x = sign * m * n + at(i)
            mn = f'{m}x{n}' if m > 1 else str(n)
            e = (mn + f'{at(i):+d}') if sign > 0 else f'{at(i)}-{mn}'
            out.append(wrap(x) if mod else x); say.append(mod_text(e, x) + f' {let(wrap(x))}' if mod else f'{e}={x}')
        ans = ''.join(map(let, out)) if mod else '-'.join(map(str, out))
        L.append(', '.join(say) + f'. This gives {ans}.')
        return ans
    code = numbers_of(query) if mod else query
    if mod: L.append(f'Go backwards from {query} = {spell(query)}')
    out, say = [], []
    for i, c in enumerate(code):
        x = sign * (c - at(i)); e = f'{c}{-at(i):+d}' if sign > 0 else f'{at(i)}-{c}' if at(i) >= 0 else f'{at(i)}-{c}'
        if x % m or (not mod and not 1 <= x // m <= 26): return None
        n = wrap(x) if mod else x // m
        out.append(n); say.append((mod_text(e, x) if mod else f'{e}={x}' + (f', {x}/{m}={n}' if m > 1 else '')) + f' {let(n)}')
    got = ''.join(map(let, out))
    L.append((', ' if mod else '; ').join(say) + f'. This gives {got}.')
    if order: L.append(f'{ORDER_STEP[order].capitalize()}: {" ".join(got)} -> {" ".join(ORDERS[order](got))}')
    return ORDERS[order](got)


def solve_letters(pairs, query, decode, mod):
    w, code = pairs[0]
    if any(len(a) != len(c) for a, c in pairs): return None
    c = numbers_of(code) if mod else code
    if mod:
        L, ms = ['Letters become letters. I test 3 orders: same, reversed, neighbours swapped.', f'{w} = {spell(w)}', f'{code} = {spell(code)}'], [1]
    else:
        ns = numbers_of(w); a, z = max(c) - min(c), max(ns) - min(ns)
        if not z: return None
        guess = min(3, max(1, round(a / z)))
        ms = sorted((1, 2, 3), key=lambda m: (abs(m - guess), m))
        L = ['Letters become numbers. I find the multiplier, then the order.', f'{w} = {spell(w)}', 'Code: ' + ', '.join(map(str, c)),
             f'The codes span {max(c)}-{min(c)}={a}, the letters {max(ns)}-{min(ns)}={z}: about {guess} times.']
    for m in ms:
        for order in (0, 1, 2):
            ns = numbers_of(ORDERS[order](w))
            label = (f'{m} times, ' if m > 1 else '') + ('same order' if not order else ORDER_NAME[order])
            hit = test_order(L, label.capitalize(), c, ns, m, 26 if mod else 0)
            if not hit: continue
            sign, p = hit
            for w2, c2 in pairs[1:]:   # the rule must also fit the other examples; if not, the puzzle is left out
                x = [sign * m * n + value(p, i, 0) for i, n in enumerate(numbers_of(ORDERS[order](w2)))]
                if ([wrap(v) for v in x] != numbers_of(c2)) if mod else (x != c2): return None
            ans = finish(L, order, sign, p, m, query, decode, mod)
            return (L, ans) if ans else None
    return None


def solve(q):
    kind, pairs, query = b.read(q)
    if kind == 'shift': return kind, solve_letters(pairs, query, bool(re.search(r'(?i)decode|which word', q)), True)
    if kind == 'list': return kind, solve_letters(pairs, query, not isinstance(query, str), False)
    if kind == 'sum': return kind, b.solve_sum(pairs, query)
    return kind, None                      # phrase codes: the official solutions already work


def main():
    load = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    size, stats = b.count_tokens(), Counter()
    official = load(KIT + 'train.jsonl')
    dev = {x['question'] for x in load(KIT + 'dev.jsonl')}

    def rewrite(x):
        kind, res = solve(x['question'])
        good = res and res[1] == x['answer'] and size('\n'.join(res[0])) <= MAX_TOKENS
        stats[kind, 'rewritten' if good else 'phrase kept' if kind == 'phrase' else 'not solved' if not res else 'other answer' if res[1] != x['answer'] else 'too long'] += 1
        return {**x, 'solution': '\n'.join(res[0]) + '\nANSWER: ' + x['answer']} if good else None

    shuffled = list(official); random.Random(0).shuffle(shuffled)          # as train_sft.py chooses its 8,000 puzzles
    candidates = [shuffled[:8000]] + [load(p) for p in sys.argv[1:]]
    text = lambda rows: ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
    e1 = next((c for c in candidates if hashlib.sha256(text(c)).hexdigest() == E1_DATA), None)
    assert e1, "E1's training data was not found"
    m1 = load(M1_DATA)
    used = {x['question'] for x in e1 + m1}
    spare = [y for x in official if x['family'] == 'coding' and x['question'] not in used | dev and b.read(x['question'])[0] != 'phrase' and (y := rewrite(x))]
    words = sorted({w for x in official if x['family'] == 'coding' for w in re.findall(r'(?:For|Now|Apply it to) ([A-Z]{4,7})\b', x['solution'])})
    r, made, seen = random.Random(11), [], set()
    fresh = {x['question'] for x in load(HOME + 'coding_fresh_test.jsonl')}
    while len(made) < 1200:
        x = b.harder(r, words)
        if x['question'] not in seen | fresh and (y := rewrite(x)):
            seen.add(x['question']); made.append({'id': f'coding-made-{len(made):04d}', **y})
    r.shuffle(spare)
    for k, (name, rows) in enumerate((('e1', e1), ('m1', m1))):
        out = []
        for x in rows:                      # phrase codes and unsolved puzzles keep, or lose, their old solution
            if x['family'] != 'coding' or b.read(x['question'])[0] == 'phrase': out.append(x)
            elif y := rewrite(x): out.append(y)
        out += spare[k * 900:(k + 1) * 900] + made[k * 600:(k + 1) * 600]
        random.Random(k).shuffle(out)
        open(f'{HOME}retrain_{name}.jsonl', 'w', encoding='utf-8').writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in out)
        print(name, len(rows), '->', len(out), 'puzzles, coding', sum(x['family'] == 'coding' for x in out))
    for s, n in sorted(stats.items(), key=str): print(' ', *s, n)


if __name__ == '__main__':
    assert solve('SINGER is written as TJOHFS. Which word is written as CPPL in that code?')[1][1] == 'BOOK'
    main()
