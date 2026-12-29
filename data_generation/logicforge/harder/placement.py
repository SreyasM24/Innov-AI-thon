from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .common import DAYS, INTEGER, Puzzle, Redraw, listing, names, tries

MAX_TRACE = 2600


@dataclass(frozen=True)
class Clue:
    text: str
    about: tuple
    test: Callable


@dataclass
class Grid:
    n: int
    groups: list
    clues: list
    slot: Callable = str
    label: Callable = str
    done: dict = field(default_factory=dict)

    def group(self, v):
        return next(g for g in self.groups if v in g)

    def options(self, v, done):
        taken = {done[w] for w in self.group(v) if w in done}
        free, blocked = [], {}
        for s in range(1, self.n + 1):
            if s in taken:
                continue
            bad = next((k for k, c in enumerate(self.clues, 1) if v in c.about and not self.possible(c, v, s, done)), None)
            if bad is None:
                free.append(s)
            else:
                blocked[s] = bad
        return free, sorted(taken), blocked

    def possible(self, clue, v, s, done):
        rest = [w for w in clue.about if w != v and w not in done]
        if len(rest) > 1:
            return True
        now = {**done, v: s}
        if not rest:
            return clue.test(now)
        w = rest[0]
        used = {now[u] for u in self.group(w) if u in now}
        return any(clue.test({**now, w: t}) for t in range(1, self.n + 1) if t not in used)

    def explain(self, v, free, taken, blocked):
        parts = []
        if taken:
            parts.append(f"{' '.join(map(self.slot, taken))} taken")
        by = {}
        for s, k in blocked.items():
            by.setdefault(k, []).append(self.slot(s))
        parts += [f"{' '.join(ss)} {'break' if len(ss) > 1 else 'breaks'} clue {k}" for k, ss in sorted(by.items())]
        return f"{self.label(v)}: {'; '.join(parts)}" if parts else self.label(v)

    def settle(self, done, trace):
        while True:
            left = [v for g in self.groups for v in g if v not in done]
            if not left:
                return True
            seen = {v: self.options(v, done) for v in left}
            stuck = [v for v in left if not seen[v][0]]
            if stuck:
                trace.append(f"{self.explain(stuck[0], *seen[stuck[0]])}; no place left.")
                return False
            single = [v for v in left if len(seen[v][0]) == 1]
            if not single:
                return self.only_place(left, seen, done, trace) and self.settle(done, trace) \
                    if self.has_only_place(left, seen, done) else None
            v = min(single, key=lambda v: len(set(seen[v][2].values())))
            done[v] = seen[v][0][0]
            trace.append(f"{self.explain(v, *seen[v])}. So {self.slot(done[v])}.")

    def find_only(self, left, seen, done):
        for g in self.groups:
            for s in range(1, self.n + 1):
                if s in {done[w] for w in g if w in done}:
                    continue
                who = [v for v in g if v in left and s in seen[v][0]]
                if len(who) == 1:
                    return who[0], s
        return None

    def has_only_place(self, left, seen, done):
        return self.find_only(left, seen, done) is not None

    def only_place(self, left, seen, done, trace):
        v, s = self.find_only(left, seen, done)
        others = [self.label(w) for w in self.group(v) if w in left and w != v]
        trace.append(f"{self.slot(s)} is not possible for {listing(others)}. So {self.label(v)} is {self.slot(s)}.")
        done[v] = s
        return True

    def solve(self, done, trace, depth=0):
        ok = self.settle(done, trace)
        if ok is not None:
            return done if ok else None
        if depth == 2:
            raise Redraw
        left = [v for g in self.groups for v in g if v not in done]
        v = min(left, key=lambda v: len(self.options(v, done)[0]))
        free, taken, blocked = self.options(v, done)
        if len(free) > 3:
            raise Redraw
        trace.append(f"{self.explain(v, free, taken, blocked)}. Left: {' or '.join(map(self.slot, free))}.")
        for s in free:
            trace.append(f"Try {self.label(v)} {self.slot(s)}.")
            if found := self.solve({**done, v: s}, trace, depth + 1):
                return found
            trace.append(f"So {self.label(v)} is not {self.slot(s)}.")
        return None

    def count(self, done, limit=2):
        left = [v for g in self.groups for v in g if v not in done]
        if not left:
            return 1
        best = None
        for v in left:
            free = self.options(v, done)[0]
            if not free:
                return 0
            if best is None or len(free) < len(best[1]):
                best = v, free
                if len(free) == 1:
                    break
        total = 0
        for s in best[1]:
            total += self.count({**done, best[0]: s}, limit - total)
            if total >= limit:
                break
        return total


def pick_clues(rng, pool, grid, fixed, target):
    rng.shuffle(pool)
    grid.clues = []
    for c in pool:
        grid.clues.append(c)
        if len(grid.clues) >= target and grid.count(dict(fixed)) == 1:
            break
        if len(grid.clues) > target + 9:
            raise Redraw
    else:
        raise Redraw
    for c in list(grid.clues):
        rest = [d for d in grid.clues if d is not c]
        if len(rest) >= target - 1:
            grid.clues, old = rest, grid.clues
            if grid.count(dict(fixed)) != 1:
                grid.clues = old
    rng.shuffle(grid.clues)


STEP = {1: "immediately to {p}'s {side}", 2: "second to the {side} of {p}", 3: "third to the {side} of {p}"}


def seating_clues(rng, who, at, n, ring, left):
    gap = (lambda a, b: (a - b) % n) if ring else (lambda a, b: a - b)
    norm = (lambda k: k % n) if ring else (lambda k: k)
    near = lambda a, b: gap(a, b) in (1, norm(-1))
    out = []
    for a in who:
        for b in who:
            if a == b:
                continue
            for k in (1, 2, 3):
                for side, sgn in (("left", left), ("right", -left)):
                    if gap(at[a], at[b]) == norm(sgn * k):
                        t = lambda p, a=a, b=b, m=norm(sgn * k): gap(p[a], p[b]) == m
                        out.append((3, Clue(f"{a} sits {STEP[k].format(p=b, side=side)}.", (a, b), t)))
            if a < b:
                if near(at[a], at[b]):
                    out.append((2, Clue(f"{a} and {b} are neighbours.", (a, b), lambda p, a=a, b=b: near(p[a], p[b]))))
                else:
                    out.append((1, Clue(f"{a} and {b} do not sit next to each other.", (a, b),
                                        lambda p, a=a, b=b: not near(p[a], p[b]))))
                if ring and n % 2 == 0 and gap(at[a], at[b]) == n // 2:
                    out.append((3, Clue(f"{a} and {b} sit exactly opposite each other.", (a, b),
                                        lambda p, a=a, b=b: gap(p[a], p[b]) == n // 2)))
                if not ring and abs(at[a] - at[b]) in (3, 4):
                    k = abs(at[a] - at[b])
                    out.append((2, Clue(f"Exactly {('two', 'three')[k - 3]} people sit between {a} and {b}.", (a, b),
                                        lambda p, a=a, b=b, k=k: abs(p[a] - p[b]) == k)))
            if not ring and (at[a] - at[b]) * left > 0:
                out.append((1, Clue(f"{a} sits somewhere to the left of {b}.", (a, b),
                                    lambda p, a=a, b=b: (p[a] - p[b]) * left > 0)))
        if not ring:
            if at[a] in (1, n):
                out.append((2, Clue(f"{a} sits at one end.", (a,), lambda p, a=a: p[a] in (1, n))))
            else:
                out.append((1, Clue(f"{a} is not at an end.", (a,), lambda p, a=a: 1 < p[a] < n)))
    return [c for w, c in out if rng.random() < w / 3]


def seating(rng) -> Puzzle:
    return tries(lambda size: draw_seating(rng, *size), (rng.choice((6, 7, 7, 8, 8, 8)), rng.random() < 0.5))


def draw_seating(rng, n, ring) -> Puzzle:
    who = names(rng, n)
    order = who[:]
    rng.shuffle(order)
    count = {6: "Six", 7: "Seven", 8: "Eight"}[n]
    if ring:
        out = rng.random() < 0.25
        left = -1 if out else 1
        intro = (f"{count} people, {listing(who)}, sit at equal distances around a round table, all facing "
                 f"{'away from' if out else ''} the centre.").replace("  ", " ").replace("facing the", "facing the")
        method = (f"Number the seats 1 to {n} clockwise. They face {'outwards' if out else 'the centre'}, so left is "
                  f"{'minus' if out else 'plus'} 1 and right is {'plus' if out else 'minus'} 1.")
    else:
        left = -1
        intro = (f"{count} people, {listing(who)}, sit in one straight row, all facing {rng.choice(('north', 'south'))}.")
        method = f"Number the seats 1 to {n} from their left end. Left is minus 1 and right is plus 1."
    intro += (" Left and right are from the point of view of the people sitting. 'Second to the left of X' means two seats "
              "away on X's left, with one person in between.")
    at = {p: i + 1 for i, p in enumerate(order)}
    grid = Grid(n, [who], [])
    if ring:
        base = who[0]
        at = {p: (s - at[base]) % n + 1 for p, s in at.items()}
        pick_clues(rng, seating_clues(rng, who, at, n, ring, left), grid, {base: 1}, rng.randint(5, 7))
        hub = max(who, key=lambda p: sum(p in c.about for c in grid.clues))
        at = {p: (s - at[hub]) % n + 1 for p, s in at.items()}
        done, trace = {hub: 1}, [method, f"Put {hub} in seat 1."]
    else:
        pick_clues(rng, seating_clues(rng, who, at, n, ring, left), grid, {}, rng.randint(5, 7))
        done, trace = {}, [method]
    found = grid.solve(done, trace)
    if found != at or sum(map(len, trace)) > MAX_TRACE:
        raise Redraw
    seat = {s: p for p, s in at.items()}
    trace.append("Seats: " + ", ".join(f"{s} {seat[s]}" for s in range(1, n + 1)) + ".")
    x, k, (side, sgn) = rng.choice(who), rng.choice((1, 2, 3)), rng.choice((("left", left), ("right", -left)))
    if ring and rng.random() < 0.25:
        y = rng.choice([p for p in who if p != x])
        between = ((at[y] - at[x]) * sgn) % n - 1
        ask = f"Going from {x} towards {x}'s {side}, how many people sit between {x} and {y}? {INTEGER}"
        trace.append(f"{x} is in seat {at[x]} and {y} in seat {at[y]}. Going {signed_word(sgn)}, {between} people are between.")
        answer, kind = str(between), "integer"
    else:
        t = at[x] + sgn * k
        t = (t - 1) % n + 1 if ring else t
        if t not in seat:
            raise Redraw
        where = {1: "immediately to the {s} of", 2: "second to the {s} of", 3: "third to the {s} of"}[k].format(s=side)
        ask, answer, kind = f"Who sits {where} {x}? Answer with just the name.", seat[t], "name"
        trace.append(f"{x} is in seat {at[x]}; {k} to the {side} is seat {t}: {answer}.")
    clues = "\n".join(f"{i}. {c.text}" for i, c in enumerate(grid.clues, 1))
    return Puzzle(f"{intro}\n\n{clues}\n\n{ask}", answer, kind, "\n".join(trace), f"{'ring' if ring else 'row'} {n}")


def signed_word(s):
    return "up in seat number" if s > 0 else "down in seat number"


THEMES = (
    ("performance", "performs once at a festival", "{} performs", {
        "act": (("dance", "magic", "song", "comedy", "poetry", "drama"), "the {} act", "does the {} act"),
        "hall": (("Red", "Blue", "Green", "White", "Gold", "Silver"), "the show in the {} hall", "performs in the {} hall")}),
    ("lecture", "gives one guest lecture", "{} lectures", {
        "subject": (("Physics", "History", "Biology", "Economics", "Law", "Music"), "the {} lecture", "teaches {}"),
        "building": (("North", "South", "East", "West", "Central", "Garden"), "the lecture in the {} building",
                     "lectures in the {} building")}),
    ("delivery", "makes one delivery", "{} delivers", {
        "item": (("books", "chairs", "lamps", "phones", "shoes", "toys"), "the delivery of {}", "delivers {}"),
        "town": (("Agra", "Goa", "Jaipur", "Patna", "Surat", "Vizag"), "the delivery to {}", "delivers to {}")}),
)


def scheduling(rng) -> Puzzle:
    return tries(lambda size: draw_scheduling(rng, *size), rng.choice(((5, 1), (5, 2), (5, 2), (6, 1), (6, 1), (6, 2), (6, 2))))


def draw_scheduling(rng, n, extra) -> Puzzle:
    theme = rng.choice(THEMES)
    who = names(rng, n)
    kinds = rng.sample(list(theme[3]), extra)
    lists = {k: rng.sample(theme[3][k][0], n) for k in kinds}
    groups = [who] + [[(k, v) for v in lists[k]] for k in kinds]
    at = {}
    for g in groups:
        slots = list(range(1, n + 1))
        rng.shuffle(slots)
        at.update(zip(g, slots))
    noun = lambda v: v if isinstance(v, str) else theme[3][v[0]][1].format(v[1])
    cap = lambda s: s[0].upper() + s[1:]
    items, pool = list(at), []
    day = lambda s: DAYS[s - 1]
    for v in items:
        s = at[v]
        if rng.random() < 0.12:
            pool.append(Clue(f"{cap(noun(v))} is on {day(s)}.", (v,), lambda p, v=v, s=s: p[v] == s))
        wrong = rng.choice([t for t in range(1, n + 1) if t != s])
        if rng.random() < 0.5:
            pool.append(Clue(f"{cap(noun(v))} is not on {day(wrong)}.", (v,), lambda p, v=v, t=wrong: p[v] != t))
        for w in items:
            if v == w:
                continue
            d, a, b, r = at[w] - s, noun(v), noun(w), rng.random()
            same = next(g for g in groups if v in g) is next(g for g in groups if w in g)
            if d == 1 and r < 0.5:
                pool.append(Clue(f"{cap(a)} is on the day just before {b}.", (v, w), lambda p, v=v, w=w: p[w] - p[v] == 1))
            elif d > 0 and r < 0.25:
                pool.append(Clue(f"{cap(a)} is on an earlier day than {b}.", (v, w), lambda p, v=v, w=w: p[v] < p[w]))
            elif d in (2, 3) and r < 0.6:
                pool.append(Clue(f"There {('is exactly one day', 'are exactly two days')[d - 2]} between {a} and {b}.",
                                 (v, w), lambda p, v=v, w=w, d=d: abs(p[v] - p[w]) == d))
            elif abs(d) == 1 and v < w if type(v) is type(w) else False:
                pool.append(Clue(f"{cap(a)} and {b} are on days next to each other.", (v, w),
                                 lambda p, v=v, w=w: abs(p[v] - p[w]) == 1))
            elif not same and isinstance(v, str) and r < 0.6:
                verb = theme[3][w[0]][2].format(w[1])
                if d == 0:
                    pool.append(Clue(f"{v} {verb}.", (v, w), lambda p, v=v, w=w: p[v] == p[w]))
                elif r < 0.2:
                    pool.append(Clue(f"{v} is not the person who {verb}.", (v, w), lambda p, v=v, w=w: p[v] != p[w]))
    grid = Grid(n, groups, [], slot=lambda s: DAYS[s - 1][:3], label=lambda v: v if isinstance(v, str) else v[1])
    pick_clues(rng, pool, grid, {}, rng.randint(6, 9) if n * extra < 12 else rng.randint(12, 17))
    trace = ["Use Mon to " + DAYS[n - 1][:3] + ". Two things in the same list cannot share a day."]
    found = grid.solve({}, trace)
    if found != at or sum(map(len, trace)) > MAX_TRACE:
        raise Redraw
    v = rng.choice(items)
    if rng.random() < 0.35:
        ask, answer, kind = f"On which day is {noun(v)}? Answer with just the day of the week.", day(at[v]), "word"
        trace.append(f"{cap(noun(v))} is on {day(at[v])}.")
    elif isinstance(v, str) or rng.random() < 0.4:
        s = at[v]
        answer = next(p for p in who if at[p] == s)
        ask, kind = f"Who is on {day(s)}? Answer with just the name.", "name"
        trace.append(f"{day(s)} belongs to {answer}.")
    else:
        answer = next(p for p in who if at[p] == at[v])
        ask, kind = f"Who {theme[3][v[0]][2].format(v[1])}? Answer with just the name.", "name"
        trace.append(f"{cap(noun(v))} and {answer} are both on {day(at[v])}.")
    parts = [f"{listing(who)} each {theme[1].replace(theme[1].split()[0], theme[1].split()[0].rstrip('s'), 1)}, on "
             f"different days from Monday to {DAYS[n - 1]}."]
    for k in kinds:
        parts.append(f"Each has a different {k}: {listing(sorted(lists[k]))}.")
    parts.append("In the clues a person's name means the day of that person. 'Earlier' means on any earlier day.")
    clues = "\n".join(f"{i}. {c.text}" for i, c in enumerate(grid.clues, 1))
    return Puzzle(f"{' '.join(parts)}\nClues:\n{clues}\n{ask}", answer, kind, "\n".join(trace), f"{n} days, {len(kinds) + 1} lists")
