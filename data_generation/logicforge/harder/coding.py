from __future__ import annotations

from .common import Puzzle, Redraw, signed

WORDS = ("ANIMAL BASKET BRIDGE CAMERA CASTLE CIRCLE COFFEE DOCTOR DRAGON ENGINE FLOWER FOREST GARDEN GUITAR HAMMER HONEY "
         "HOTEL ISLAND JACKET JUNGLE KITTEN LADDER MANGO METAL MIRROR MONKEY MOTHER NATURE NUMBER OCEAN ORANGE PAPER "
         "PEPPER PHONE PILOT PLANET POCKET PRINCE QUEEN RABBIT RADIO ROCKET SALAD SCHOOL SHADOW SILVER SPIDER SPRING "
         "STONE STREET SUGAR SUMMER TABLE TEMPLE TIGER TRAVEL VALLEY VIOLET WATER WINDOW WINTER ZEBRA").split()
WRAP = "Letters are counted in alphabetical order with wrap-around (after Z comes A)."
ORDERS = {
    "as written": (lambda w: w, lambda c: c),
    "reversed": (lambda w: w[::-1], lambda c: c[::-1]),
    "first letter moved to the end": (lambda w: w[1:] + w[:1], lambda c: c[-1:] + c[:-1]),
    "last letter moved to the front": (lambda w: w[-1:] + w[:-1], lambda c: c[1:] + c[:1]),
    "neighbours swapped in pairs": (lambda w: pairs(w), lambda c: pairs(c)),
}


def pairs(w):
    return "".join(w[i:i + 2][::-1] for i in range(0, len(w), 2))


def pos(c):
    return ord(c) - 64


def letter(n):
    return chr((n - 1) % 26 + 65)


def step_rule(v):
    d = [(b - a) % 26 for a, b in zip(v, v[1:])]
    if len(set(d)) == 1:
        s = d[0] if d[0] <= 13 else d[0] - 26
        words = f"always {v[0]}" if s == 0 else f"start {v[0]}, then {signed(s)} each place"
        return words, lambda i: (v[0] + s * i) % 26
    if len(v) >= 4 and len(set(v[::2])) == 1 and len(set(v[1::2])) == 1:
        return f"{v[0]} and {v[1]} take turns", lambda i: v[i % 2]
    return None


def values(word, code, opposite):
    return [((pos(c) + pos(w)) if opposite else (pos(c) - pos(w))) % 26 for w, c in zip(word, code)]


def spell(w):
    return " ".join(f"{c}{pos(c)}" for c in w)


def encode(word, order, opposite, shift):
    w = ORDERS[order][0](word)
    return "".join(letter((-pos(c) if opposite else pos(c)) + shift(i)) for i, c in enumerate(w))


def candidates(word, code):
    for opposite in (False, True):
        for order, (go, _) in ORDERS.items():
            v = values(go(word), code, opposite)
            yield order, opposite, v, step_rule(v)


def find_rule(examples):
    (w1, c1), (w2, c2) = examples
    lines, said = [f"{c1}: {spell(c1)}."], None
    for order, opposite, v, rule in candidates(w1, c1):
        if opposite != said:
            said = opposite
            lines.append("Code + word (opposite letters), minus 26 when above 25:" if opposite else
                         "Code - word, plus 26 when negative:")
        row = f"- {order}, {spell(ORDERS[order][0](w1))}: {', '.join(map(str, v))}"
        if rule and encode(w2, order, opposite, rule[1]) == c2:
            lines.append(f"{row}. Yes: {rule[0]}.")
            lines.append(f"Check: {w2} gives {c2}, as given.")
            return lines, order, opposite, rule[1]
        lines.append(f"{row}. No.")
    raise Redraw


def make(rng) -> Puzzle:
    order = rng.choices(list(ORDERS), (2, 4, 3, 3, 2))[0]
    opposite = rng.random() < 0.35
    kind, a, b = rng.choice(("same", "steps", "steps", "turns")), rng.randint(1, 25), rng.randint(1, 25)
    s = rng.choice((1, 2, 3, 4, -1, -2, -3))
    shift = {"same": lambda i: a, "steps": lambda i: (a + s * i) % 26, "turns": lambda i: a if i % 2 == 0 else b}[kind]
    if order == "as written" and not opposite and kind == "same" or kind == "turns" and a == b:
        raise Redraw
    w1, w2, w3 = rng.sample(WORDS, 3)
    code = {w: encode(w, order, opposite, shift) for w in (w1, w2, w3)}
    lines, o, opp, sh = find_rule([(w1, code[w1]), (w2, code[w2])])
    for o2, p2, _, r2 in candidates(w1, code[w1]):
        if r2 and encode(w2, o2, p2, r2[1]) == code[w2] and encode(w3, o2, p2, r2[1]) != code[w3]:
            raise Redraw
    vals = [sh(i) for i in range(len(w3))]
    give = rng.choice(("Using one fixed method, a club writes {a} as {b} and {c} as {d}.",
                       "In a private code {a} becomes {b}, and {c} becomes {d}.",
                       "A machine changes {a} into {b}. The same machine changes {c} into {d}."))
    q = give.format(a=w1, b=code[w1], c=w2, d=code[w2])
    if rng.random() < 0.6:
        lines.append(f"{w3}, {o}: {spell(ORDERS[o][0](w3))}.")
        sign = "-" if opp else "+"
        steps = [f"{v} {sign} {pos(c)} = {v - pos(c) if opp else v + pos(c)} {letter((-pos(c) if opp else pos(c)) + v)}"
                 for v, c in zip(vals, ORDERS[o][0](w3))]
        lines.append(f"Add or take 26 to stay in 1 to 26: {'; '.join(steps)}.")
        lines.append(f"Code: {code[w3]}.")
        ask, ans = rng.choice(("How is {w} written in this code?", "What is the code for {w}?")).format(w=w3), code[w3]
        q = f"{q} {ask} {WRAP} Answer with just the term, no spaces."
    else:
        lines.append(f"Go back from {code[w3]}: {spell(code[w3])}.")
        inner = ORDERS[o][0](w3)
        steps = [(f"{v} - {pos(c)} = {v - pos(c)}" if opp else f"{pos(c)} - {v} = {pos(c) - v}") + f" {p}"
                 for v, c, p in zip(vals, code[w3], inner)]
        lines.append(f"Add or take 26 to stay in 1 to 26: {'; '.join(steps)}.")
        lines.append(f"This gives {inner}. Undo '{o}': {w3}.")
        ask, ans = rng.choice(("Which word has the code {c}?", "Decode {c}.")).format(c=code[w3]), w3
        q = f"{q} {ask} {WRAP} Answer with just the word in capital letters."
    return Puzzle(q, ans, "word", "\n".join(lines), ("opposite " if opp else "") + o)
