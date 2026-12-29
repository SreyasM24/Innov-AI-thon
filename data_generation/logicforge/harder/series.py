from __future__ import annotations

from .common import INTEGER, Puzzle, Redraw, plus, signed, tries

ASK = ("What comes next in the series {s}, ...?", "Find the next term of the sequence: {s}, ?",
       "Complete the series: {s}, ?", "A student writes the numbers {s}. Which number should be written next?",
       "Study the list {s}, ? and give the missing last number.")


def diffs(t):
    return [b - a for a, b in zip(t, t[1:])]


def simple_rule(t):
    d = diffs(t)
    if len(set(d)) == 1:
        return t[-1] + d[0], f"{signed(d[0])} each time"
    if all(t) and all(b % a == 0 for a, b in zip(t, t[1:])) and len({b // a for a, b in zip(t, t[1:])}) == 1:
        return t[-1] * (t[1] // t[0]), f"x {t[1] // t[0]} each time"
    return None


def pattern(d):
    if r := simple_rule(d):
        return r
    for p, word in ((2, "squares"), (3, "cubes")):
        root = round(abs(d[0]) ** (1 / p))
        if d[0] > 0 and all(v == (root + i) ** p for i, v in enumerate(d)):
            return (root + len(d)) ** p, f"{word} of {root}, {root + 1}, {root + 2}, ..."
    if len(d) >= 4 and len(set(d[::2])) == 1 and len(set(d[1::2])) == 1:
        return d[-2], f"{signed(d[0])} and {signed(d[1])} take turns"
    return None


def show(d):
    return ", ".join(signed(v) for v in d)


def solve(t):
    out, d = [], diffs(t)
    d2 = diffs(d)
    out.append(f"Differences: {show(d)}.")
    if r := pattern(d):
        return t[-1] + r[0], out + [f"Pattern: {r[1]}. Next difference {signed(r[0])}.",
                                    f"Next term: {plus(t[-1], r[0])} = {t[-1] + r[0]}."], "first"
    out[-1] += " No simple pattern."
    out.append(f"Second differences: {show(d2)}.")
    if len(d2) >= 3 and (r := pattern(d2)):
        nd = d[-1] + r[0]
        return t[-1] + nd, out + [f"Pattern: {r[1]}. Next second difference {signed(r[0])}.",
                                  f"Next difference: {plus(d[-1], r[0])} = {nd}.",
                                  f"Next term: {plus(t[-1], nd)} = {t[-1] + nd}."], "second"
    out[-1] += " No simple pattern."
    odd, even = t[::2], t[1::2]
    mine, place = (odd, "odd") if len(t) % 2 == 0 else (even, "even")
    if len(odd) >= 3 and len(even) >= 3:
        a, b = pattern(odd) or by_diff(odd), pattern(even) or by_diff(even)
        if a and b:
            r = a if place == "odd" else b
            return r[0], out + ["Split the places.", f"Odd places: {', '.join(map(str, odd))}: {a[1]}.",
                                f"Even places: {', '.join(map(str, even))}: {b[1]}.",
                                f"The next term is in an {place} place: after {mine[-1]} comes {r[0]}."], "split"
    out.append("Odd and even places do not work alone.")
    extra = [c - a - b for a, b, c in zip(t, t[1:], t[2:])]
    if len(set(extra)) == 1:
        k, s = extra[0], t[-1] + t[-2]
        tail = f" {signed(k)}" if k else ""
        return s + k, out + [f"Compare with the two terms before: {t[0]} + {t[1]} = {t[0] + t[1]} and the term is {t[2]}; "
                             f"{t[1]} + {t[2]} = {t[1] + t[2]} and the term is {t[3]}.",
                             f"Rule: add the last two terms{', then ' + signed(k) if k else ''}.",
                             f"Next term: {t[-2]} + {t[-1]}{tail} = {s + k}."], "fibonacci"
    out.append("Adding the two terms before does not work.")
    for k in (2, 3):
        add = [t[i + 1] - t[i] for i in range(1, len(t) - 1, 2)]
        if all(t[i + 1] == t[i] * k for i in range(0, len(t) - 1, 2)) and len(set(add)) == 1:
            c, times = add[0], len(t) % 2 == 1
            n = t[-1] * k if times else t[-1] + c
            return n, out + [f"Two steps take turns: {t[0]} x {k} = {t[1]}, {plus(t[1], c)} = {t[2]}, {t[2]} x {k} = {t[3]}, "
                             f"{plus(t[3], c)} = {t[4]}.",
                             f"Next term: {f'{t[-1]} x {k}' if times else plus(t[-1], c)} = {n}."], "turns"
    raise Redraw


def by_diff(t):
    d = diffs(t)
    if len(d) >= 3 and len(set(diffs(d))) == 1:
        nd = d[-1] + d[-1] - d[-2]
        return t[-1] + nd, f"differences {show(d)}, next {signed(nd)}"
    return None


def strand(rng, n):
    kind = rng.choice(("arith", "arith", "geom", "square", "grow"))
    if kind == "arith":
        a, d = rng.randint(1, 60), rng.choice([x for x in range(-12, 16) if abs(x) > 1])
        return [a + d * i for i in range(n)]
    if kind == "geom":
        a, r = rng.randint(1, 7), rng.choice((2, 2, 3))
        return [a * r ** i for i in range(n)]
    if kind == "square":
        a, c = rng.randint(1, 7), rng.choice((0, 0, 1, -1, 2))
        return [(a + i) ** 2 + c for i in range(n)]
    a, d, s, t = rng.randint(1, 30), rng.randint(1, 8), rng.choice((1, 2, 3, 4)), []
    for i in range(n):
        t.append(a)
        a, d = a + d, d + s
    return t


def build(rng, kind, n):
    if kind == "split":
        a, b = strand(rng, n), strand(rng, n)
        return [(a if i % 2 == 0 else b)[i // 2] for i in range(n + 1)]
    if kind in ("second", "third"):
        a, d, s = rng.randint(1, 40), rng.randint(1, 15), rng.randint(1, 9)
        grow = rng.choice(("same", "double", "turns", "squares")) if kind == "second" else "cubic"
        k, t = rng.randint(1, 5), [a]
        for i in range(n):
            d_next = {"same": s, "double": s * 2 ** i, "turns": s if i % 2 else s + k, "squares": (i + 1) ** 2,
                      "cubic": s + k * i}[grow]
            t.append(t[-1] + d)
            d += d_next
        return t
    if kind == "first":
        t, k, g = [rng.randint(1, 50)], rng.randint(1, 5), rng.choice(("square", "cube", "double", "turn", "triple"))
        x, y = rng.randint(3, 15), rng.randint(-9, 12)
        for i in range(n):
            t.append(t[-1] + {"square": (k + i) ** 2, "cube": (k % 3 + 1 + i) ** 3, "double": k * 2 ** i,
                              "triple": k * 3 ** i, "turn": y if i % 2 else x}[g])
        return t
    if kind == "fibonacci":
        t, c = [rng.randint(1, 14), rng.randint(1, 16)], rng.choice((0, 0, 1, 2, 3, 4, 5, -1, -2, -3))
        while len(t) <= n:
            t.append(t[-1] + t[-2] + c)
        return t
    if kind == "turns":
        t, k, c = [rng.randint(1, 9)], rng.choice((2, 2, 3)), rng.choice([x for x in range(-6, 10) if x])
        for i in range(n):
            t.append(t[-1] + c if i % 2 else t[-1] * k)
        return t
    t, k, c, s = [rng.randint(1, 9)], rng.choice((2, 2, 3)), rng.randint(-5, 7), rng.choice((0, 0, 1, -1, 2))
    for i in range(n):
        t.append(t[-1] * k + c + s * i)
    return t


KINDS = ("split", "split", "split", "second", "second", "third", "first", "fibonacci", "fibonacci", "times", "turns", "turns")


def make(rng) -> Puzzle:
    return tries(lambda kind: draw(rng, kind), rng.choice(KINDS))


def draw(rng, kind) -> Puzzle:
    n = {"split": rng.randint(8, 11), "third": rng.randint(7, 8), "times": 6}.get(kind, rng.randint(6, 9))
    t = build(rng, kind, n)
    if len(t) != n + 1 or max(map(abs, t)) > 5000 or len(set(t)) < len(t) - 2:
        raise Redraw
    nxt, lines, check = solve(t[:-1])
    if nxt != t[-1] or kind in ("split", "fibonacci", "turns") and check != kind:
        raise Redraw
    q = rng.choice(ASK).format(s=", ".join(map(str, t[:-1]))) + " " + INTEGER
    return Puzzle(q, str(nxt), "integer", "\n".join(lines), check)
