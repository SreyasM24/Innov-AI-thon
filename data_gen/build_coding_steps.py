"""Rewrites coding-decoding solutions so that every step is really calculated, and adds harder two-step puzzles.

    python data_gen/build_coding_steps.py        # writes coding_new.jsonl, coding_old.jsonl and coding_fresh_test.jsonl

E1 and M1 copied the look of the official solutions ("the same steps give X, as given") without doing the check.
Here each letter's number is written out, shifts are calculated from those numbers, wrong ideas are tried and rejected
for a stated reason, and the second example is worked through. The solver below only sees the question; a puzzle is
kept only if the solver's answer equals the official one. coding_old.jsonl has the same puzzles with official-style
solutions, so the two training runs differ only in how the solutions are written.
"""
import json, os, random, re
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
HOME = ROOT + 'data/'
KIT = os.environ.get('KIT', ROOT + 'starter_kit') + '/data/'      # the official starter kit
AZ = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
num = lambda c: AZ.index(c) + 1
let = lambda n: AZ[(n - 1) % 26]
wrap = lambda n: (n - 1) % 26 + 1                    # letter number 1..26
ORDERS = {0: lambda w: w, 1: lambda w: w[::-1], 2: lambda w: ''.join(w[i ^ 1] if (i ^ 1) < len(w) else w[i] for i in range(len(w)))}
ORDER_NAME = {1: 'reversed', 2: 'neighbours swapped'}
ORDER_STEP = {1: 'reverse the word', 2: 'swap each pair of neighbouring letters'}  # both undo themselves
VIEWS = [('same order', 0, 0), ('reversed', 1, 0), ('opposite letters (27-n)', 0, 1), ('reversed and opposite', 1, 1),
         ('neighbours swapped', 2, 0), ('neighbours swapped and opposite', 2, 1)]
MAX_TOKENS = 900           # the answer must fit in 1,024 new tokens, with room to spare


def spell(word):
    return ' '.join(f'{c}{num(c)}' for c in word)


def view(word, rev, opp):
    """[(letter, number)] of the word after the optional reversing and opposite-letter steps."""
    return [(c, 27 - num(c) if opp else num(c)) for c in ORDERS[rev](word)]


def pattern(d, mod):
    """(kind, start, second value or step) that fits the whole list, or (None, reason)."""
    same = lambda a, b: (a - b) % mod == 0 if mod else a == b
    step = lambda i: (d[i + 1] - d[i]) % mod if mod else d[i + 1] - d[i]
    if all(same(x, d[0]) for x in d):
        return ('all', d[0], 0), f'all are {d[0]}'
    if all(same(d[i], d[i % 2]) for i in range(len(d))):
        return ('turn', d[0], d[1]), f'they take turns: {d[0]}, {d[1]}'
    if all(step(i) == step(0) for i in range(len(d) - 1)):
        return ('grow', d[0], step(0)), f'each is {step(0)} more than the one before' + (f' (after {mod - 1} comes 0)' if mod else '')
    i = next((i for i in range(2, len(d)) if not same(d[i], d[i % 2])), 2)
    j = next((j for j in range(1, len(d) - 1) if step(j) != step(0)), 1)
    return None, f'{d[i % 2]} and {d[i]} differ, steps {step(0)} and {step(j)} differ'


def value(p, i, mod):
    kind, a, b = p
    v = a if kind == 'all' else (a, b)[i % 2] if kind == 'turn' else a + b * i
    return v % mod if mod else v


def name_rule(p, what):
    kind, a, b = p
    return {'all': f'{what} {a} every time', 'turn': f'{what} {a} and {b} in turn', 'grow': f'{what} {a}, then {b} more each time'}[kind]


def prepare(word, rev, opp):
    out = f'{word} = {spell(word)}'
    if rev: out += f'\n{ORDER_NAME[rev].capitalize()}: {spell(ORDERS[rev](word))}'
    if opp: out += '\nOpposite (27-n): ' + ' '.join(f'{c}{n}' for c, n in view(word, rev, opp))
    return out


def up(a, s):  # adding a shift, with the wrap written out
    return f'{a}+{s}={a + s}' + (f'-26={a + s - 26}' if a + s > 26 else '')


def down(a, s):
    return f'{a}-{s}={a - s}' + (f'+26={a - s + 26}' if a - s < 1 else '')


def gap(b, a):
    return f'{b}-{a}={b - a}' + (f'+26={b - a + 26}' if b < a else '')


def solve_shift(pairs, query, decode):
    (w, code), rest = pairs[0], pairs[1:]
    if any(len(a) != len(b) for a, b in pairs): return None
    L = ['Number the letters (A=1, ..., Z=26).', f'{w} = {spell(w)}', f'{code} = {spell(code)}']
    target = [num(c) for c in code]
    for name, rev, opp in VIEWS:
        v = view(w, rev, opp)
        shown = '' if not (rev or opp) else ' ' + ' '.join(f'{c}{n}' for c, n in v)
        d = [(t - n) % 26 for t, (_, n) in zip(target, v)]
        line = f'Try {name}: ' + ', '.join(gap(t, n) for t, (_, n) in zip(target[:3], v)) + '. '
        p, why = pattern(d[:3], 26)
        if not p:
            L.append(line + 'no pattern.'); continue
        L.append(f'Try {name}:{shown}\nShifts: ' + ', '.join(gap(t, n) for t, (_, n) in zip(target, v)) + '.')
        p, why = pattern(d, 26)
        L.append(f'All shifts: {", ".join(map(str, d))}: {why}' + ('.' if p else ', so no.'))
        if not p: continue
        good = True
        for w2, c2 in rest:
            v2 = view(w2, rev, opp)
            got = [wrap(n + value(p, i, 26)) for i, (_, n) in enumerate(v2)]
            made = ''.join(map(let, got))
            L.append('Check ' + prepare(w2, rev, opp) + '\nAdd the shifts: '
                     + ', '.join(f'{up(n, value(p, i, 26))} {let(g)}' for i, ((_, n), g) in enumerate(zip(v2, got)))
                     + f'. This makes {made}; the puzzle says {c2}: ' + ('same.' if made == c2 else 'different, so no.'))
            if made != c2: good = False; break
        if not good: continue
        steps = ([ORDER_STEP[rev]] if rev else []) + (['take opposite letters'] if opp else []) + [name_rule(p, 'add')]
        L.append('Rule: ' + ', then '.join(steps) + '.')
        if not decode:
            v2 = view(query, rev, opp)
            got = [wrap(n + value(p, i, 26)) for i, (_, n) in enumerate(v2)]
            ans = ''.join(map(let, got))
            L.append('Now ' + prepare(query, rev, opp) + '\nAdd the shifts: '
                     + ', '.join(f'{up(n, value(p, i, 26))} {let(g)}' for i, ((_, n), g) in enumerate(zip(v2, got))) + f'. This makes {ans}.')
        else:
            got = [wrap(num(c) - value(p, i, 26)) for i, c in enumerate(query)]
            L.append(f'Go backwards from {query} = {spell(query)}\nTake the shifts away: '
                     + ', '.join(f'{down(num(c), value(p, i, 26))} {let(g)}' for i, (c, g) in enumerate(zip(query, got))) + '.')
            if opp:
                L.append('Opposite (27-n): ' + ', '.join(f'27-{n}={27 - n} {let(27 - n)}' for n in got)); got = [27 - n for n in got]
            ans = ''.join(map(let, got))
            if rev: L.append(f'{ORDER_STEP[rev].capitalize()} in {ans}: {ORDERS[rev](ans)}'); ans = ORDERS[rev](ans)
            L.append(f'The word is {ans}.')
        return L, ans
    return None


def solve_list(pairs, query, decode):
    """Each letter becomes times x number + add, where the added part may be fixed, take turns or grow."""
    w, code = pairs[0]
    if any(len(a) != len(b) for a, b in pairs): return None
    L = ['Number the letters (A=1, ..., Z=26).', f'{w} = {spell(w)}', 'Code: ' + ', '.join(map(str, code))]
    for m in (1, 2, 3):
        t = lambda n: f'{m}x{n}' if m > 1 else f'{n}'
        for name, rev, opp in VIEWS:
            v = view(w, rev, opp)
            d = [c - m * n for c, (_, n) in zip(code, v)]
            shown = '' if not (rev or opp) else ' ' + ' '.join(f'{c}{n}' for c, n in v)
            label = f'Try {"" if m == 1 else f"{m} times, "}{name}'
            line = f'{label}: ' + ', '.join(f'{c}-{t(n)}={c - m * n}' for c, (_, n) in zip(code[:3], v)) + '. '
            p, why = pattern(d[:3], 0)
            if not p:
                L.append(line + 'no pattern.'); continue
            L.append(f'{label}:{shown}\nLeft over: ' + ', '.join(f'{c}-{t(n)}={c - m * n}' for c, (_, n) in zip(code, v)) + '.')
            p, why = pattern(d, 0)
            L.append(f'All left over: {", ".join(map(str, d))}: {why}' + ('.' if p else ', so no.'))
            if not p: continue
            plus = lambda n, a: f'{t(n)}{a:+d}={m * n + a}' if a else f'{t(n)}={m * n}'
            good = True
            for w2, c2 in pairs[1:]:
                v2 = view(w2, rev, opp)
                got = [m * n + value(p, i, 0) for i, (_, n) in enumerate(v2)]
                L.append('Check ' + prepare(w2, rev, opp) + '\n' + ', '.join(plus(n, value(p, i, 0)) for i, (_, n) in enumerate(v2))
                         + f'. This makes {"-".join(map(str, got))}; the puzzle says {"-".join(map(str, c2))}: ' + ('same.' if got == c2 else 'different, so no.'))
                if got != c2: good = False; break
            if not good: continue
            steps = ([ORDER_STEP[rev]] if rev else []) + (['take opposite letters'] if opp else []) + ([f'multiply by {m}'] if m > 1 else []) + [name_rule(p, 'add')]
            L.append('Rule: ' + ', then '.join(steps) + '.')
            if not decode:
                v2 = view(query, rev, opp)
                ans = '-'.join(str(m * n + value(p, i, 0)) for i, (_, n) in enumerate(v2))
                L.append('Now ' + prepare(query, rev, opp) + '\n' + ', '.join(plus(n, value(p, i, 0)) for i, (_, n) in enumerate(v2)) + f'. This makes {ans}.')
            else:
                got, parts = [], []
                for i, c in enumerate(query):
                    a = value(p, i, 0); n = c - a
                    if n % m or not 1 <= n // m <= 26: return None
                    s = f'{c}{-a:+d}={n}' if a else f'{c}'
                    if m > 1: s += f', {n}/{m}={n // m}'
                    n //= m
                    if opp: s += f', 27-{n}={27 - n}'; n = 27 - n
                    got.append(let(n)); parts.append(f'{s} {let(n)}')
                ans = ''.join(got)
                L.append('Go backwards for each number: ' + '; '.join(parts) + '.')
                if rev: L.append(f'{ORDER_STEP[rev].capitalize()} in {ans}: {ORDERS[rev](ans)}'); ans = ORDERS[rev](ans)
                L.append(f'The word is {ans}.')
            return L, ans
    return None


def running(word):
    total, out = 0, []
    for c in word:
        total += num(c); out.append(f'{c}{num(c)}' if total == num(c) else f'{c}{num(c)}={total}')
    return f'{word}: ' + ' +'.join(out), total


def solve_sum(pairs, query):
    """Code = times x letter sum + something fixed or depending on the number of letters."""
    L = ['Add up the letter numbers (A=1, ..., Z=26).']
    S, N, C = [], [], [c for _, c in pairs]
    for w, c in pairs:
        text, total = running(w); S.append(total); N.append(len(w))
        L.append(f'{text}. Sum {total}, {len(w)} letters, code {c}.')
    R = [27 * n - s for n, s in zip(N, S)]
    for m in (1, 2, 3):
        for back, base in ((0, S), (1, R)):
            if back and m == 1:
                L.append('Counting from the end (Z=1), the sum is 27 x letters - sum: ' + ', '.join(f'27x{n}-{s}={27 * n}-{s}={r}' for n, s, r in zip(N, S, R)) + '.')
            d = [c - m * s for c, s in zip(C, base)]
            line = f'Try {"" if m == 1 else f"{m} times the "}{"sum from the end" if back else "sum"}: ' + ', '.join(f'{c}-{s if m == 1 else f"{m}x{s}"}={x}' for c, s, x in zip(C, base, d)) + '. '
            per = add = None
            if len(set(d)) == 1: per, add = 0, d[0]; why = f'Always {add}.'
            else:
                q = d[0] // N[0]
                if all(x == q * n for x, n in zip(d, N)) and abs(q) <= 3: per, add = q, 0; why = f'Always {q} x the number of letters.'
                elif len(d) > 2:
                    for k in (1, -1):
                        e = [x - k * n for x, n in zip(d, N)]
                        if len(set(e)) == 1: per, add = k, e[0]; why = f'With the letters {"taken away" if k > 0 else "added back"}: ' + ', '.join(f'{x}{-k * n:+d}={y}' for x, n, y in zip(d, N, e)) + f'. Always {add}.'; break
            if per is None:
                L.append(line + 'Not equal and not a fixed multiple of the letters, so no.'); continue
            L.append(line + why)
            rule = (f'{m} x ' if m > 1 else '') + ('sum from the end' if back else 'sum') + (f' {"+" if per > 0 else "-"} {abs(per)} x letters' if per else '') + (f' {"+" if add > 0 else "-"} {abs(add)}' if add else '')
            L.append(f'Rule: code = {rule}.')
            text, s = running(query); n = len(query)
            L.append(f'Now {text}. Sum {s}, {n} letters.')
            x = s
            if back: L.append(f'From the end: 27x{n}-{s}={27 * n}-{s}={27 * n - s}.'); x = 27 * n - s
            if m > 1: L.append(f'{m}x{x}={m * x}.'); x *= m
            if per: L.append(f'{x}{per * n:+d}={x + per * n}.'); x += per * n
            if add: L.append(f'{x}{add:+d}={x + add}.'); x += add
            return L, str(x)
    return None


def solve_phrase(q):
    """Which code word belongs to a word: keep the codes shared by its statements, drop those seen elsewhere."""
    st = [(a.split(), b.split()) for a, b in re.findall(r"'([a-z ]+)' (?:is|means|=)[a-z ]*'([a-z ]+)'", q)]
    m = re.search(r"code for '([a-z]+)'", q)
    if not m or len(st) < 2: return None
    word = m.group(1)
    inside, outside = [c for w, c in st if word in w], [c for w, c in st if word not in w]
    if not inside: return None
    L = [f"Statements with '{word}':"] + [f'{" ".join(w)} -> {", ".join(c)}' for w, c in st if word in w]
    left = [c for c in inside[0] if all(c in x for x in inside)]
    L.append(f'Codes in {"all of them" if len(inside) > 1 else "it"}: {", ".join(left)}.')
    if len(left) > 1:
        for w, c in st:
            gone = [x for x in left if x in c]
            if word not in w and gone:
                L.append(f"{' '.join(w)} -> {', '.join(c)} has no '{word}', so drop {', '.join(gone)}."); left = [x for x in left if x not in gone]
    return (L + [f"Only {left[0]} is left."], left[0]) if len(left) == 1 else None


def read(q):
    """(kind, pairs, query) from the question text alone."""
    if re.search(r"'[a-z ]+' (?:is|means|=)", q): return 'phrase', None, None
    q = re.sub(r'e\.g\. [\d-]+|\([^)]*\)|Letters are counted[^.]*\.', ' ', q)
    items = re.findall(r'\b[A-Z]{3,}\b|\b\d+(?:-\d+)+\b|\b\d+\b', q)
    if len(items) % 2 == 0: return None, None, None
    pairs, query = list(zip(items[:-1:2], items[1:-1:2])), items[-1]
    if any(not a.isalpha() for a, _ in pairs): return None, None, None
    nums = lambda s: [int(x) for x in s.split('-')]
    if all(b.isalpha() for _, b in pairs): return 'shift', pairs, query
    if all('-' in b for _, b in pairs): return 'list', [(a, nums(b)) for a, b in pairs], query if query.isalpha() else nums(query)
    if all(b.isdigit() for _, b in pairs): return 'sum', [(a, int(b)) for a, b in pairs], query
    return None, None, None


def solve(q):
    kind, pairs, query = read(q)
    if kind == 'phrase': r = solve_phrase(q)
    elif kind == 'shift': r = solve_shift(pairs, query, bool(re.search(r'(?i)decode|which word', q)))
    elif kind == 'list': r = solve_list(pairs, query, not isinstance(query, str))
    elif kind == 'sum': r = solve_sum(pairs, query)
    else: r = None
    return kind, r


INTRO = ['In one cipher, {0} turns into {1} and {2} turns into {3}.', 'A teacher codes {0} as {1}. By the same rule, {2} is coded as {3}.',
         '{0} is written as {1} and {2} is written as {3} in a private language.', 'Look at this code: {0} = {1} and {2} = {3}.',
         'Two friends share a secret rule. With it, {0} gives {1}, while {2} gives {3}.', 'The same steps change {0} to {1} and {2} to {3}.']
ASK = ['What is the code for {}?', 'How would {} be coded?', 'Using the same rule, how is {} written?']
ASK_BACK = ['Which word has the code {}?', 'Decode {}.']
ALPHA = ' Letters are counted in alphabetical order with wrap-around (after Z comes A, and before A comes Z).'


def harder(r, words):
    """A two-step puzzle: reversing and/or opposite letters, then a shift that is fixed, takes turns or grows."""
    numbers = r.random() < 0.3
    mod = 0 if numbers else 26
    a, b, q = r.sample(words, 3)
    while True:
        rev, opp, kind = r.choice([0, 0, 1, 2]), r.random() < .5, r.choice(['all', 'turn', 'grow', 'grow'])
        if rev + opp + (kind != 'all') >= 2 or (kind != 'all' and r.random() < .3): break
    m = r.choice([1, 2, 2, 3]) if numbers else 1
    start = r.randint(1, 9) if numbers else r.randint(1, 25)
    second = {'all': 0, 'turn': r.choice([x for x in range(1, 10 if numbers else 26) if x != start]), 'grow': r.randint(1, 5)}[kind]
    p = (kind, start, second)
    def enc(w):
        x = [m * n + value(p, i, mod) for i, (_, n) in enumerate(view(w, rev, opp))]
        return '-'.join(map(str, x)) if numbers else ''.join(let(wrap(n)) for n in x)
    back = r.random() < .3
    q_text = r.choice(INTRO).format(a, enc(a), b, enc(b)) + ('' if numbers else ALPHA) + ' ' + r.choice(ASK_BACK if back else ASK).format(enc(q) if back else q)
    q_text += ' Answer with just the word in capital letters.' if back else ' Answer with the numbers separated by hyphens and no spaces, e.g. 3-1-20.' if numbers else ' Answer with just the term, no spaces.'
    ans = q if back else enc(q)
    # The same puzzle explained the way the official solutions do it: the rule and the check are stated, not calculated.
    va, vq = view(a, rev, opp), view(q, rev, opp)
    pre = ([ORDER_STEP[rev]] if rev else []) + (['replace each letter by its opposite letter'] if opp else [])
    say = {'all': f'by +{start} each time', 'turn': f'alternately by +{start} and +{second}', 'grow': f'by +{start}, then {second} more each time'}[kind]
    rule = ', and then '.join(pre + [(f'each letter becomes {m} x its value, moved ' if numbers else 'the letters are shifted ') + say])
    plus = [f'+{value(p, i, mod)}' for i in range(20)]
    old = [f'Work out the rule from {a} -> {enc(a)}.', f'Compare: ' + ', '.join(f'{c} ({s})' for (c, _), s in zip(va, plus)) + '.',
           f'Check with {b}: the same steps give {enc(b)}, as given.', f'Rule: {rule}.',
           (f'Undo the steps for {enc(q)}, giving {q}.' if back else f'Apply it to {q}: ' + ', '.join(f'{c}{s}' for (c, _), s in zip(vq, plus)) + f', giving {ans}.')]
    return {'family': 'coding', 'difficulty': 4, 'answer_type': 'word' if back else 'sequence', 'question': q_text, 'answer': ans, 'solution': '\n'.join(old) + '\nANSWER: ' + ans}


TOKENIZER = os.environ.get('TOKENIZER', ROOT + 'weights/base/tokenizer.json')  # Qwen3's tokenizer


def count_tokens():
    from tokenizers import Tokenizer  # required: a rough length estimate would select different puzzles
    t = Tokenizer.from_file(TOKENIZER)
    return lambda s: len(t.encode(s).ids)


def main():
    size = count_tokens()
    load = lambda p: [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
    train = [x for x in load(KIT + 'train.jsonl') if x['family'] == 'coding']
    dev = [x for x in load(KIT + 'dev.jsonl') if x['family'] == 'coding']
    taken = {x['question'] for x in dev}
    r = random.Random(7); r.shuffle(train)
    stats, pool = Counter(), {k: [] for k in ('shift', 'list', 'sum', 'phrase')}
    for x in train:
        kind, res = solve(x['question'])
        state = 'unread' if not kind else 'unsolved' if not res else 'WRONG' if res[1] != x['answer'] else 'long' if size('\n'.join(res[0])) > MAX_TOKENS else 'ok'
        stats[kind, state] += 1
        if state == 'ok' and x['question'] not in taken:
            pool[kind].append((x, {**x, 'solution': '\n'.join(res[0]) + '\nANSWER: ' + x['answer']}))
    for k, n in sorted(stats.items(), key=str): print('official', *k, n)
    words = sorted({w for x in train for w in re.findall(r'(?:For|Now|Apply it to) ([A-Z]{4,7})\b', x['solution'])})
    made, used = [], set()
    while len(made) < 1160 and stats['skipped'] < 50000:
        x = harder(r, words); kind, res = solve(x['question'])
        if x['question'] in used or not res or res[1] != x['answer'] or size('\n'.join(res[0])) > MAX_TOKENS: stats['skipped'] += 1; continue
        used.add(x['question']); x = {'id': f'coding-step-{len(made):04d}', **x}
        made.append((x, {**x, 'solution': '\n'.join(res[0]) + '\nANSWER: ' + x['answer']}))
    print('harder made', len(made), 'skipped', stats['skipped'], '| words', len(words))
    chosen = made[60:] + pool['shift'][:900] + pool['list'][:450] + pool['sum'][:450] + pool['phrase'][:200]
    r.shuffle(chosen)
    write = lambda p, rows: open(HOME + p, 'w', encoding='utf-8').writelines(json.dumps(x, ensure_ascii=False) + '\n' for x in rows)
    write('coding_old.jsonl', [a for a, _ in chosen]); write('coding_new.jsonl', [b for _, b in chosen]); write('coding_fresh_test.jsonl', [a for a, _ in made[:60]])
    print(len(chosen), 'training puzzles, 60 fresh harder test puzzles')


if __name__ == '__main__':
    assert solve('SINGER is written as TJOHFS. Which word is written as CPPL in that code?')[1][1] == 'BOOK'
    assert solve('MASALA = 47 and NIGHT = 58. What number is STORM coded as?')[1][1] == '85'
    main()
