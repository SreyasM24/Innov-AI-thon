"""Generate puzzles with code-checked answers: python data_gen/generate.py

Writes data/: train_r1 (8 official families), train_r2 (same size, plus extra types),
train_final (every type and level), dev (labelled) and dev_unlabeled (solve.py input).
"""
import argparse
import datetime as dt
import itertools
import json
import math
import random
import string
from collections import Counter
from fractions import Fraction
from functools import cache
from multiprocessing import Pool
from pathlib import Path

NAMES = ("Aarav Anu Arjun Asha Binu Charu Deepa Divya Esha Farhan Gaurav Gita Harsh Ishaan Jaya Kabir "
         "Kavya Kiran Leela Manoj Meera Mohan Nikhil Nisha Omar Pooja Priya Rahul Ravi Rohan Sana Sunil "
         "Tara Uma Varun Vikram Yash Zoya").split()
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
GROUPS = "artists bakers climbers dancers engineers farmers gardeners hikers judges knitters lawyers musicians nurses painters runners singers teachers writers".split()
ABC = string.ascii_uppercase


class Rng(random.Random):
    """say() picks a wording; the last one is reserved for test puzzles."""
    test = False

    def say(self, *options):
        return self.choice(options if self.test or len(options) == 1 else options[:-1])


def ordinal(n):
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


# ---------- ordering puzzles: seating, scheduling, ranking, family + ranking ----------

def order_clues(r, kind, pos):
    """All true clues, as (text, people, test). Only "day" wording is limited to 7 people."""
    n, people = len(pos), list(pos)
    clues = []
    for a in people:
        p = pos[a]
        for q in range(n):
            if q == p:
                continue
            clues.append(({"seat": r.say(f"{a} is not in seat {q + 1}", f"Seat {q + 1} is not occupied by {a}"),
                           "day": r.say(f"{a} does not present on {DAYS[q % 7]}", f"{DAYS[q % 7]} is not {a}'s day"),
                           "rank": f"{a} is not the {ordinal(q + 1)} oldest"}[kind], (a,), lambda x, q=q: x != q))
        at = {"seat": r.say(f"{a} sits in seat {p + 1}", f"Seat {p + 1} is taken by {a}"),
              "day": r.say(f"{a} presents on {DAYS[p % 7]}", f"{DAYS[p % 7]} is given to {a}"),
              "rank": r.say(f"{a} is the {ordinal(p + 1)} oldest", f"Counting from the oldest, {a} is number {p + 1}")}[kind]
        clues.append((at, (a,), lambda x, p=p: x == p))
    for a, b in itertools.permutations(people, 2):
        gap = pos[b] - pos[a]
        if gap > 0:
            clues.append(({"seat": r.say(f"{a} sits somewhere to the left of {b}", f"{b} is seated to the right of {a}"),
                           "day": r.say(f"{a} presents before {b}", f"{b} presents on a later day than {a}"),
                           "rank": r.say(f"{a} is older than {b}", f"{b} is younger than {a}", f"{b} was born after {a}")}[kind],
                          (a, b), lambda x, y: x < y))
        if gap == 1:
            clues.append(({"seat": r.say(f"{a} sits immediately to the left of {b}", f"{b} is just to the right of {a}"),
                           "day": r.say(f"{b} presents the day after {a}", f"{a} presents exactly one day before {b}"),
                           "rank": f"{b} is the next oldest after {a}"}[kind], (a, b), lambda x, y: y - x == 1))
        if gap > 1:
            k = gap - 1
            things = {"seat": "person sits" if k == 1 else "people sit", "day": "day falls" if k == 1 else "days fall",
                      "rank": "person comes" if k == 1 else "people come"}[kind]
            tail = " in age" if kind == "rank" else ""
            clues.append((r.say(f"Exactly {k} {things} between {a} and {b}{tail}", f"Between {a} and {b}{tail}, exactly {k} {things}"),
                          (a, b), lambda x, y, g=gap: abs(x - y) == g))
    return clues


def order_trace(clues, people, label):
    """Place people one at a time, trying cases when needed. Returns (steps, solution)."""
    n, steps = len(people), []

    def options(placed, who):
        out = []
        for p in range(n):
            if p in placed.values():
                continue
            trial = {**placed, who: p}
            if all(test(*(trial[v] for v in vs)) for _, vs, test in clues if who in vs and all(v in trial for v in vs)):
                out.append(p)
        return out

    def go(placed):
        if len(placed) == n:
            return placed
        opts = {w: options(placed, w) for w in people if w not in placed}
        who = min(opts, key=lambda w: len(opts[w]))
        if not opts[who]:
            steps.append(f"No place is left for {who}, so this case fails.")
            return None
        for p in opts[who]:
            only = len(opts[who]) == 1
            used = [str(i + 1) for i, (_, vs, _) in enumerate(clues) if who in vs and all(v in placed or v == who for v in vs)]
            why = f" (clue {', '.join(used)})" if used else ""
            steps.append(f"{who} must be {label(p)}{why}." if only else f"Try {who} {label(p)}.")
            if found := go({**placed, who: p}):
                return found
        return None

    return steps, go({})


@cache
def arrangements(n):
    return list(itertools.permutations(range(n)))


def ordering(r, level, kind, family=False):
    n = level + 3
    people = r.sample(NAMES, n)
    order = r.sample(people, n)
    pos = {a: order.index(a) for a in people}
    pool = order_clues(r, kind, pos)
    at = {a: i for i, a in enumerate(people)}
    left = arrangements(n)
    clues, exact = [], 0
    if family:
        child = r.choice(order[1:])
        parent = r.choice(order[:pos[child]])
        word = r.choice(["father", "mother"])
        clues.append((f"{parent} is {child}'s {word}", (parent, child), lambda x, y: x < y))
        left = [s for s in left if s[at[parent]] < s[at[child]]]
    r.shuffle(pool)
    for clue in pool:
        _, vs, test = clue
        is_exact = len(vs) == 1 and " not " not in clue[0]
        if len(left) == 1:
            break
        if is_exact and exact == max(1, 2 - level // 3):
            continue
        where = [at[v] for v in vs]
        if len(where) == 1:
            i = where[0]
            kept = [s for s in left if test(s[i])]
        else:
            i, j = where
            kept = [s for s in left if test(s[i], s[j])]
        if len(kept) < len(left) * 0.8:
            clues.append(clue)
            left, exact = kept, exact + is_exact
    if len(left) != 1:
        return None
    if family:
        uses = [i for i, (_, vs, _) in enumerate(clues) if i and parent in vs and child not in vs]
        if not uses:
            return None
        for i in uses:
            clues[i] = (clues[i][0].replace(parent, f"{child}'s {word}"), *clues[i][1:])
    r.shuffle(clues)
    label = {"seat": lambda p: f"in seat {p + 1}", "day": lambda p: f"on {DAYS[p % 7]}", "rank": lambda p: f"{ordinal(p + 1)} oldest"}[kind]
    steps, found = order_trace(clues, people, label)
    assert found == pos
    if len(steps) > 45:
        return None
    k = r.randrange(n)
    listed = ", ".join(people[:-1]) + f" and {people[-1]}"
    if kind == "seat":
        intro = r.say(f"{n} friends, {listed}, sit in a row of {n} seats numbered 1 to {n} from left to right.",
                      f"A bench has {n} seats, numbered 1 to {n} from left to right. It is filled by {listed}.")
        ask = r.say(f"Who sits in seat {k + 1}?", f"Who is {ordinal(k + 1)} from the left end?", f"Name the person {ordinal(n - k)} from the right end.")
    elif kind == "day":
        intro = r.say(f"{listed} each give one talk on a different day from {DAYS[0]} to {DAYS[n - 1]}.",
                      f"From {DAYS[0]} to {DAYS[n - 1]} there is one talk a day, given by {listed}, one talk each.")
        ask = r.say(f"Who presents on {DAYS[k]}?", f"Whose talk is on {DAYS[k]}?")
    else:
        intro = r.say(f"{listed} all have different ages.", f"No two of {listed} are the same age.")
        ask = r.say(f"Who is the {ordinal(k + 1)} oldest?", f"If they line up from oldest to youngest, who is number {k + 1}?")
    answer, suffix = order[k], "Answer with just the name."
    if kind == "day" and r.random() < 0.4:
        answer, suffix = DAYS[k], "Answer with just the day."
        ask = r.say(f"On which day does {order[k]} present?", f"What day is {order[k]}'s talk?")
    numbered = " ".join(f"{i + 1}. {c[0]}." for i, c in enumerate(clues))
    facts = f"{n} people, {n} places. " + "; ".join(f"({i + 1}) {c[0]}" for i, c in enumerate(clues)) + "."
    return f"{intro} {numbered} {ask} {suffix}", facts, steps, "Order: " + ", ".join(order) + ". Every clue holds.", answer


def seating(r, level):
    return ordering(r, level, "seat")


def scheduling(r, level):
    return ordering(r, min(level, 4), "day")


def ranking(r, level):
    return ordering(r, level, "rank")


def mix_family_ranking(r, level):
    return ordering(r, level, "rank", family=True)


# ---------- blood relations ----------

WORDS = {"parent": ("father", "mother"), "child": ("son", "daughter"), "sibling": ("brother", "sister"),
         "spouse": ("husband", "wife"), "grandparent": ("grandfather", "grandmother"),
         "grandchild": ("grandson", "granddaughter"), "uncle": ("uncle", "aunt"), "nibling": ("nephew", "niece"),
         "cousin": ("cousin", "cousin"), "child-in-law": ("son-in-law", "daughter-in-law"),
         "sibling-in-law": ("brother-in-law", "sister-in-law"), "parent-in-law": ("father-in-law", "mother-in-law")}
INVERSE = {"parent": "child", "child": "parent", "sibling": "sibling", "spouse": "spouse"}
# STEP[what X is to Y][what Z is to X] = what Z is to Y; ambiguous combinations are left out.
STEP = {"self": {"parent": "parent", "child": "child", "sibling": "sibling", "spouse": "spouse"},
        "parent": {"parent": "grandparent", "child": "sibling", "sibling": "uncle", "spouse": "parent"},
        "child": {"child": "grandchild", "sibling": "child", "spouse": "child-in-law"},
        "sibling": {"parent": "parent", "child": "nibling", "sibling": "sibling", "spouse": "sibling-in-law"},
        "spouse": {"parent": "parent-in-law", "sibling": "sibling-in-law"},
        "grandparent": {"spouse": "grandparent"}, "uncle": {"parent": "grandparent", "child": "cousin", "spouse": "uncle"},
        "nibling": {"sibling": "nibling"}, "cousin": {"sibling": "cousin"}, "grandchild": {"sibling": "grandchild"},
        "parent-in-law": {"spouse": "parent-in-law"}, "child-in-law": {}, "sibling-in-law": {}}


def blood_relations(r, level):
    people = r.sample(NAMES, level + 2)
    sex = [r.randrange(2)]
    cats, rels = ["self"], []
    for _ in range(level + 1):
        moves = dict(STEP[cats[-1]])
        if rels and rels[-1] == "spouse":
            moves.pop("spouse", None)
            if cats[-1] == "uncle":
                moves.pop("parent", None)
        if cats.count("parent") == 2:
            moves = {k: v for k, v in moves.items() if v != "parent"}
        if not moves:
            return None
        rel = r.choice(list(moves))
        cat = moves[rel]
        if rel == "spouse":
            s = 1 - sex[-1]
        elif cat == "parent" and "parent" in cats:
            s = 1 - sex[cats.index("parent")]
        else:
            s = r.randrange(2)
        rels.append(rel), cats.append(cat), sex.append(s)
    facts = []
    for i, rel in enumerate(rels):
        x, z = people[i], people[i + 1]
        # The last person's own statement must reveal their gender.
        if i < len(rels) - 1 and r.random() < 0.4:
            facts.append(f"{x} is the {WORDS[INVERSE[rel]][sex[i]]} of {z}")
        else:
            facts.append(r.say(f"{z} is the {WORDS[rel][sex[i + 1]]} of {x}", f"{x}'s {WORDS[rel][sex[i + 1]]} is {z}"))
    y, z = people[0], people[-1]
    steps = [f"{people[i]} is {y}'s {WORDS[cats[i]][sex[i]]}." if shown(facts, people[i])
             else f"{people[i]} is {y}'s {cats[i] if cats[i] != 'uncle' else 'uncle or aunt'}." for i in range(1, len(people))]
    answer = WORDS[cats[-1]][sex[-1]]
    r.shuffle(facts)
    ask = r.say(f"How is {z} related to {y}?", f"What is {z} to {y}?")
    text = ". ".join(facts)
    return (f"{text}. {ask} Answer with just the relation, such as brother or niece.", text + ".", steps,
            f"{z} is {'male' if sex[-1] == 0 else 'female'}, so {z} is {y}'s {answer}.", answer)


def shown(facts, person):
    """True if some clue states this person's gender."""
    return any(f.startswith(f"{person} is the ") or f.endswith(f" is {person}") for f in facts)


# ---------- directions, and directions + coding ----------

COMPASS = ["North", "East", "South", "West"]
MOVE = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def bearing(x, y):
    return "-".join(p for p in ("North" if y > 0 else "South" if y < 0 else "", "East" if x > 0 else "West" if x < 0 else "") if p)


def direction(r, level, coded=False):
    who = r.choice(NAMES)
    symbols = dict(zip(COMPASS, r.sample("@#$%&*", 4)))
    face = r.randrange(4)
    x = y = 0
    told, steps = [], []
    for i in range(level + 2):
        d = r.choice([5, 6, 8, 9, 10, 12, 15, 16, 20])
        if i == 0 or coded:
            face = face if i == 0 else (face + r.choice([1, 3])) % 4
            told.append(f"{symbols[COMPASS[face]]} {d}" if coded else r.say(f"walks {d} m {COMPASS[face].lower()}", f"goes {COMPASS[face].lower()} for {d} m"))
        else:
            turn = r.choice([1, 3])
            face = (face + turn) % 4
            side = "right" if turn == 1 else "left"
            told.append(r.say(f"turns {side} and walks {d} m", f"takes a {side} turn and goes {d} m"))
        x, y = x + MOVE[face][0] * d, y + MOVE[face][1] * d
        steps.append(f"{COMPASS[face]} {d}: now at ({x}, {y}).")
    if (x, y) == (0, 0):
        return None
    distance = math.isqrt(x * x + y * y)
    asks = ["bearing"] + (["distance"] if distance ** 2 == x * x + y * y else []) + ([] if coded else ["facing"])
    ask = r.choice(asks)
    if coded:
        key = ", ".join(f"{s} means {c.lower()}" for c, s in symbols.items())
        text = f"In a code, {key}. '{r.choice(list(symbols.values()))} 5' would mean walking 5 m that way. {who} follows these moves in order: {', '.join(told)}."
    else:
        text = f"{who} {', then '.join(told)}."
    question, answer, check = {
        "bearing": (r.say(f"In which direction is {who} from the starting point?", f"Which way is {who} from where the walk began?") + " Answer with just the direction.",
                    bearing(x, y), f"({x}, {y}) is {bearing(x, y)} of the start."),
        "distance": (r.say(f"How far is {who} from the starting point in a straight line?", f"What is the shortest distance from {who} back to the start?") + " Answer with just the number of metres.",
                     str(distance), f"{abs(x)}² + {abs(y)}² = {distance}²."),
        "facing": (r.say(f"Which direction is {who} facing now?", f"At the end, which way does {who} face?") + " Answer with just the direction.",
                   COMPASS[face], f"The last move was {COMPASS[face]}."),
    }[ask]
    return f"{text} {question}", "Start at (0, 0). East is +x, north is +y.", steps, check, answer


def mix_code_direction(r, level):
    return direction(r, level, coded=True)


# ---------- coding-decoding ----------

CODE_WORDS = ("MANGO TIGER CHAIR PLANT RIVER STONE CLOUD BREAD LIGHT HOUSE TRAIN MUSIC PAPER WATER GREEN HORSE "
              "LEMON OCEAN PIANO QUEEN ROBOT SUGAR TABLE UNCLE VOICE WHEAT ZEBRA BRICK CANDLE GARDEN MARKET SILVER").split() + [w.upper() for w in NAMES + DAYS + GROUPS]


def shift(word, amounts):
    return "".join(ABC[(ABC.index(c) + k) % 26] for c, k in zip(word, amounts))


def code_rules():
    for k in range(-5, 6):
        if k:
            yield 1, f"every letter moves {k:+d}", lambda w, k=k: shift(w, [k] * len(w))
            yield 3, f"the word is reversed, then every letter moves {k:+d}", lambda w, k=k: shift(w[::-1], [k] * len(w))
    for k in range(4):
        rule = "A becomes Z, B becomes Y, and so on" + (f", then every letter moves +{k}" if k else "")
        yield 2, rule, lambda w, k=k: "".join(ABC[(25 - ABC.index(c) + k) % 26] for c in w)
    for k in range(1, 5):
        yield 4, f"the letters move +{k}, +{k + 1}, +{k + 2} and so on", lambda w, k=k: shift(w, range(k, k + len(w)))
        for j in range(1, 5):
            yield 5, f"the letters move +{k} and -{j} in turn", lambda w, k=k, j=j: shift(w, [k if i % 2 == 0 else -j for i in range(len(w))])


RULES = list(code_rules())


def coding(r, level):
    _, rule, fn = r.choice([x for x in RULES if x[0] == level])
    shown_word, target = r.sample(CODE_WORDS, 2)
    code = fn(shown_word)
    if {f(target) for _, _, f in RULES if f(shown_word) == code} != {fn(target)}:
        return None
    text = r.say(f"In a certain code, {shown_word} is written as {code}.", f"A code turns {shown_word} into {code}.")
    if r.random() < 0.3:
        question, answer = f"Which word is written as {fn(target)} in this code?", target
        steps = [f"Undo the rule on {fn(target)}.", f"This gives {target}."]
    else:
        question, answer = r.say(f"How is {target} written in this code?", f"What is the code for {target}?"), fn(target)
        source = target[::-1] if "reversed" in rule else target
        steps = ([f"Reverse {target}: {source}."] if source != target else []) + [", ".join(f"{a}→{b}" for a, b in zip(source, answer)) + "."]
    base = shown_word[::-1] if "reversed" in rule else shown_word
    facts = f"{shown_word} → {code}. Compare: " + ", ".join(f"{a}→{b}" for a, b in zip(base, code)) + f". Rule: {rule}."
    return f"{text} {question} Answer with just the letters.", facts, steps, f"{target} becomes {fn(target)} under the rule.", answer


# ---------- number series ----------

def series_guesses(t):
    """The next term under each simple rule that fits the whole list."""
    d = [b - a for a, b in zip(t, t[1:])]
    dd = [b - a for a, b in zip(d, d[1:])]
    if len(set(dd)) == 1:
        yield t[-1] + d[-1] + dd[-1]
    if t[1] != t[0]:
        a = Fraction(t[2] - t[1], t[1] - t[0])
        b = t[1] - a * t[0]
        if all(y == a * x + b for x, y in zip(t, t[1:])):
            yield a * t[-1] + b
    if all(t[i] == t[i - 1] + t[i - 2] for i in range(2, len(t))):
        yield t[-1] + t[-2]
    odd, even = t[::2], t[1::2]
    if len({b - a for a, b in zip(odd, odd[1:])}) == len({b - a for a, b in zip(even, even[1:])}) == 1:
        s = odd if len(t) % 2 == 0 else even
        yield s[-1] + s[1] - s[0]


def series(r, level):
    a, d = r.randint(2, 20), r.randint(2, 9)
    if level == 1:
        a, d = r.randint(2, 99), r.choice([-1, 1]) * r.randint(2, 15)
        t = [a + i * d for i in range(6)]
        steps = [f"Each term is {abs(d)} {'more' if d > 0 else 'less'} than the last."]
    elif level == 2:
        a, k = r.randint(2, 99), r.choice([2, 3, 4, 5])
        t = [a * k ** i for i in range(6)]
        steps = [f"Each term is {k} times the last."]
    elif level == 3:
        e = r.randint(1, 5)
        t = [a + i * d + e * i * (i - 1) // 2 for i in range(7)]
        steps = ["Differences: " + ", ".join(str(y - x) for x, y in zip(t[:-1], t[1:-1])) + f". They grow by {e}.", f"Next difference: {t[-1] - t[-2]}."]
    elif level == 4:
        k, c = r.choice([2, 3]), r.choice([-3, -2, -1, 1, 2, 3, 4])
        t = [a]
        for _ in range(5):
            t.append(t[-1] * k + c)
        steps = [f"Each term is the last × {k} {'+' if c > 0 else '-'} {abs(c)}."]
    else:
        b, e = r.randint(2, 30), r.choice([-4, -3, 2, 3, 5, 7])
        t = [(a + i // 2 * d) if i % 2 == 0 else (b + i // 2 * e) for i in range(9)]
        steps = [f"Odd places go up by {d}. Even places change by {e}.", "The next term is in an odd place."]
    given, answer = t[:-1], t[-1]
    if set(series_guesses(given)) != {answer}:
        return None
    listed = ", ".join(map(str, given))
    ask = r.say(f"What comes next in the series {listed}, ?", f"Find the next number: {listed}, ...", f"{listed}. Which number continues this pattern?")
    return f"{ask} Answer with just the number.", f"Terms: {listed}.", steps, f"The rule fits every term, so the next is {answer}.", str(answer)


# ---------- clocks and calendars ----------

def clock_calendar(r, level):
    kind = r.choice({1: ["days", "clock"], 2: ["clock", "angle"], 3: ["angle", "dates"], 4: ["dates", "drift"], 5: ["years", "drift"]}[level])
    if kind == "days":
        i, n = r.randrange(7), r.randint(8, 99)
        answer = DAYS[(i + n) % 7]
        return (r.say(f"Today is {DAYS[i]}. What day will it be after {n} days?", f"If today is {DAYS[i]}, which day comes {n} days from now?") + " Answer with just the day.",
                f"Today is {DAYS[i]}. Move {n} days.", [f"{n} = 7 × {n // 7} + {n % 7}.", f"{DAYS[i]} plus {n % 7} is {answer}."], "Full weeks do not change the day.", answer)
    if kind == "clock":
        start, n = r.randrange(1440), r.randint(45, 300 * level)
        end = (start + n) % 1440
        s, e = f"{start // 60:02d}:{start % 60:02d}", f"{end // 60:02d}:{end % 60:02d}"
        return (r.say(f"A train leaves at {s} and travels for {n} minutes. When does it arrive?", f"A film starts at {s} and lasts {n} minutes. When does it end?") + " Answer in 24-hour HH:MM format.",
                f"Start {s}, add {n} minutes.", [f"{n} minutes = {n // 60} h {n % 60} min.", f"{s} is {start} minutes after midnight. {start} + {n} = {start + n}."]
                + ([f"Past midnight: {start + n} - {(start + n) // 1440 * 1440} = {end}."] if start + n >= 1440 else []), f"{end} minutes is {e}.", e)
    if kind == "angle":
        h, m = r.randint(1, 12), r.randrange(0, 60, 5 if level == 2 else 1)
        hour, minute = h % 12 * 30 + m / 2, m * 6
        gap = abs(hour - minute)
        answer = f"{min(gap, 360 - gap):g}"
        return (r.say(f"What is the smaller angle between the hands of a clock at {h}:{m:02d}?", f"At {h}:{m:02d}, how many degrees is the smaller angle between the hour and minute hands?") + " Answer with just the number of degrees.",
                f"Time {h}:{m:02d}.", [f"Hour hand: {h % 12} × 30 + {m} ÷ 2 = {hour:g}.", f"Minute hand: {m} × 6 = {minute}.", f"Difference: {gap:g}."],
                f"The smaller of {gap:g} and {360 - gap:g} is {answer}.", answer)
    if kind == "drift":
        fast, hours = r.choice([2, 3, 4, 5, 6]), r.randint(5, 30)
        start = r.randrange(0, 24)
        shown_time = (start * 60 + hours * 60 + fast * hours) % 1440
        answer = f"{shown_time // 60:02d}:{shown_time % 60:02d}"
        return (r.say(f"A clock gains {fast} minutes every hour. It is set correctly at {start:02d}:00. What time does it show after {hours} real hours?",
                      f"A watch runs {fast} minutes fast per hour. It was right at {start:02d}:00. {hours} true hours later, what does it read?") + " Answer in 24-hour HH:MM format.",
                f"Set at {start:02d}:00, {hours} hours pass, gains {fast} min per hour.", [f"True time: {(start + hours) % 24:02d}:00.", f"Gain: {fast} × {hours} = {fast * hours} minutes."],
                f"{(start + hours) % 24:02d}:00 plus {fast * hours} minutes is {answer}.", answer)
    a = dt.date(r.randint(1995, 2030), r.randint(1, 12), r.randint(1, 28))
    if kind == "dates":
        b = a + dt.timedelta(days=r.randint(30, 330))
    else:
        b = a.replace(year=a.year + r.randint(2, 9))
    n = (b - a).days

    def show(d):
        return f"{d.day} {d:%B} {d.year}"

    if kind == "dates":
        steps, cur = [], a
        while (cur.year, cur.month) != (b.year, b.month):
            nxt = (cur.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
            steps.append(f"{show(cur)} to {show(nxt)}: {(nxt - cur).days} days.")
            cur = nxt
        steps.append(f"{show(cur)} to {show(b)}: {(b - cur).days} days.")
    else:
        years = b.year - a.year
        steps = [f"{years} years with {n - 365 * years} leap days: 365 × {years} + {n - 365 * years} = {n} days."]
    answer = DAYS[b.weekday()]
    steps += [f"Total {n} days. {n} = 7 × {n // 7} + {n % 7}.", f"{DAYS[a.weekday()]} plus {n % 7} is {answer}."]
    return (r.say(f"{show(a)} was a {DAYS[a.weekday()]}. What day of the week is {show(b)}?", f"If {show(a)} fell on a {DAYS[a.weekday()]}, on which day does {show(b)} fall?") + " Answer with just the day.",
            f"{show(a)} is a {DAYS[a.weekday()]}.", steps, "Only the remainder after full weeks matters.", answer)


# ---------- arithmetic ----------

def arithmetic(r, level):
    a, b = r.sample(NAMES, 2)
    kind = r.choice({1: ["shop", "speed"], 2: ["average", "percent"], 3: ["ages", "work"], 4: ["trains", "ages"], 5: ["mixture", "work3"]}[level])
    if kind == "shop":
        p, q, n, m = r.randint(5, 40), r.randint(5, 40), r.randint(2, 9), r.randint(2, 9)
        ans = p * n + q * m
        text = r.say(f"{a} buys {n} pens at Rs {p} each and {m} books at Rs {q} each. How much does {a} pay in total?", f"Pens cost Rs {p} and books cost Rs {q}. What is the bill for {n} pens and {m} books?")
        steps = [f"Pens: {n} × {p} = {n * p}.", f"Books: {m} × {q} = {m * q}."]
        check = f"{n * p} + {m * q} = {ans}."
    elif kind == "speed":
        v, h = r.randrange(30, 100, 5), r.randint(2, 9)
        ans = v
        text = r.say(f"A bus covers {v * h} km in {h} hours. What is its average speed in km/h?", f"In {h} hours a car travels {v * h} km. Find its average speed in km/h.")
        steps, check = [f"Speed = {v * h} ÷ {h} = {v}."], f"{v} × {h} = {v * h}."
    elif kind == "average":
        n, avg = r.randint(4, 9), r.randint(20, 60)
        new = avg + r.choice([-3, -2, 2, 3, 4])
        ans = new * (n + 1) - avg * n
        if ans <= 0:
            return None
        text = r.say(f"The average of {n} numbers is {avg}. One more number is added and the average becomes {new}. What is the added number?", f"{n} numbers have a mean of {avg}. After including another number the mean is {new}. Find that number.")
        steps = [f"Old total: {n} × {avg} = {n * avg}.", f"New total: {n + 1} × {new} = {(n + 1) * new}."]
        check = f"{(n + 1) * new} - {n * avg} = {ans}."
    elif kind == "percent":
        cost, up, off = r.randrange(200, 2000, 100), r.choice([20, 25, 40, 50]), r.choice([10, 20])
        marked = cost * (100 + up) // 100
        ans = Fraction(marked * (100 - off), 100)
        text = r.say(f"A shopkeeper buys a bag for Rs {cost}, marks it up by {up}% and then gives a {off}% discount. What is the selling price in rupees?", f"A bag costing Rs {cost} is marked {up}% above cost and sold at {off}% off the marked price. Find the selling price in rupees.")
        steps = [f"Marked price: {cost} × {100 + up}/100 = {marked}.", f"Discount: {off}% of {marked} = {float(marked - ans):g}."]
        check = f"{marked} - {float(marked - ans):g} = {float(ans):g}."
    elif kind == "ages":
        k, y, t = r.choice([2, 3, 4]), r.randint(5, 20), r.randint(3, 12)
        total = k * y + y + 2 * t
        ans = y
        text = r.say(f"{a} is {k} times as old as {b}. In {t} years the sum of their ages will be {total}. How old is {b} now?", f"{t} years from now, {a} and {b} will have ages adding to {total}. Today {a} is {k} times as old as {b}. Find {b}'s present age.")
        steps = [f"Sum now: {total} - 2 × {t} = {total - 2 * t}.", f"{b} is 1 part and {a} is {k} parts: {k + 1} parts = {total - 2 * t}.", f"1 part = {y}."]
        check = f"{y} + {k * y} = {total - 2 * t}."
    elif kind == "work":
        x, y = r.choice([(3, 6), (4, 12), (6, 12), (10, 15), (12, 24), (20, 30), (6, 30), (5, 20), (12, 36), (15, 30), (30, 60), (8, 24), (9, 18), (21, 28), (24, 40), (18, 36)])
        ans = Fraction(x * y, x + y)
        text = r.say(f"{a} can finish a job in {x} days and {b} in {y} days. How many days do they need together?", f"Alone, {a} needs {x} days for a task and {b} needs {y}. Working together, how many days does it take?")
        steps, check = [f"Rate per day: 1/{x} + 1/{y} = {Fraction(1, x) + Fraction(1, y)}."], f"1 ÷ ({1 / ans}) = {float(ans):g}."
    elif kind == "trains":
        u, v, t = r.randrange(30, 90, 10), r.randrange(30, 90, 10), r.randint(2, 6)
        ans = t
        text = r.say(f"Two trains start {(u + v) * t} km apart and move towards each other at {u} km/h and {v} km/h. After how many hours do they meet?", f"Trains at {u} km/h and {v} km/h approach each other from {(u + v) * t} km apart. How many hours pass before they meet?")
        steps, check = [f"Closing speed: {u} + {v} = {u + v} km/h.", f"Time: {(u + v) * t} ÷ {u + v} = {t}."], f"{u * t} + {v * t} = {(u + v) * t}."
    elif kind == "mixture":
        n, p, q = r.randrange(20, 201, 5), r.randrange(5, 40, 5), r.choice([40, 50, 60, 75])
        if n * p % 100:
            return None
        ans = Fraction(n * (q - p), 100 - q)
        text = r.say(f"{n} litres of a mixture contain {p}% milk. How many litres of pure milk must be added to make it {q}% milk?", f"A {n}-litre mixture is {p}% milk. Find the litres of pure milk to add so that milk becomes {q}%.")
        water = n * (100 - p) // 100
        steps = [f"Water: {100 - p}% of {n} = {water} litres, and it stays the same.", f"Water must be {100 - q}% of the new total: total = {water} × 100/{100 - q} = {float(n + ans):.2f}."]
        check = f"{float(n + ans):.2f} - {n} = {float(ans):.2f}."
    else:
        together, x, y = r.choice([(4, 12, 12), (5, 15, 15), (4, 10, 20), (6, 15, 20), (5, 12, 20), (2, 6, 8), (3, 10, 12), (6, 18, 24), (4, 9, 18), (8, 24, 30)])
        rate = Fraction(1, together) - Fraction(1, x) - Fraction(1, y)
        ans = 1 / rate
        text = r.say(f"Three pipes fill a tank together in {together} hours. The first alone takes {x} hours and the second alone takes {y} hours. How many hours does the third take alone?", f"A tank fills in {together} hours with three pipes open. Two of them need {x} and {y} hours alone. Find the hours the third needs alone.")
        steps, check = [f"Third rate: 1/{together} - 1/{x} - 1/{y} = {rate}."], f"1 ÷ ({rate}) = {float(ans):g}."
    exact = Fraction(ans)
    answer = str(exact.numerator) if exact.denominator == 1 else f"{float(exact):.2f}"
    return f"{text} Answer with just the number, rounded to 2 decimal places if needed.", "Known: " + text, steps, check, answer


# ---------- truth-tellers and liars ----------

def truth(r, level):
    n = level + 2
    people = r.sample(NAMES, n)
    said = []
    for p in people:
        q = r.choice(people)
        yes = r.random() < 0.5
        name = "I" if q == p else q
        said.append((p, q, yes, f"{name} {'came' if yes else 'did not come'} first"))
    lies = {w: [p for p, q, yes, _ in said if (q == w) != yes] for w in people}
    k = r.randint(1, max(1, n // 2))
    fits = [w for w in people if len(lies[w]) == k]
    if len(fits) != 1:
        return None
    quotes = " ".join(r.say(f'{p} says, "{s}."', f'"{s}," claims {p}.') for p, _, _, s in said)
    rule = f"Exactly {k} of them {'is' if k == 1 else 'are'} lying."
    steps = [f"If {w} won: {', '.join(lies[w]) or 'nobody'} would lie ({len(lies[w])})." for w in people]
    text = f"{', '.join(people[:-1])} and {people[-1]} ran a race. {quotes} {rule} Who came first? Answer with just the name."
    facts = " ".join(f"{p}: {'I' if q == p else q} {'first' if yes else 'not first'}." for p, q, yes, _ in said) + f" Liars: {k}."
    return text, facts, steps, f"Only {fits[0]} gives exactly {k}.", fits[0]


# ---------- syllogisms ----------



def statement(form, a, b):
    return {"all": f"All {a} are {b}", "no": f"No {a} are {b}", "some": f"Some {a} are {b}", "some_not": f"Some {a} are not {b}"}[form]


def follows(premises, goal, n):
    """(follows?, member types allowed, forced witnesses), or None if the premises conflict."""
    regions = [set(c) for k in range(1, n + 1) for c in itertools.combinations(range(n), k)]

    def breaks(reg, form, a, b):
        return a in reg and (b not in reg if form == "all" else b in reg)

    allowed = [g for g in regions if not any(breaks(g, *p) for p in premises if p[0] in ("all", "no"))]
    exist = [(lambda g, i=i: i in g) for i in range(n)]
    exist += [(lambda g, p=p: p[1] in g and (p[2] in g) == (p[0] == "some")) for p in premises if p[0].startswith("some")]
    witnesses = [[g for g in allowed if e(g)] for e in exist]
    if not all(witnesses):
        return None
    form, a, b = goal
    if form in ("all", "no"):
        return not any(breaks(g, form, a, b) for g in allowed), allowed, witnesses
    hit = [w for w in witnesses if all(a in g and (b in g) == (form == "some") for g in w)]
    return bool(hit), allowed, hit


def syllogism(r, level):
    n = min(3 + level // 3, 4)
    groups = r.sample(GROUPS, n)
    links = [(i, i + 1) if r.random() < 0.7 else (i + 1, i) for i in range(n - 1)]
    premises = [(r.choice(["all", "all", "no", "some", "some_not"]), a, b) for a, b in links]
    a, b = r.choice([(0, n - 1), (n - 1, 0)])
    goal = (r.choice(["all", "no", "some", "some_not"]), a, b)
    result = follows(premises, goal, n)
    # Most random conclusions do not follow, so drop some to balance yes and no.
    if result is None or (not result[0] and r.random() < 0.93):
        return None
    ok, allowed, forced = result

    def kind(g):
        return " + ".join(groups[i] for i in sorted(g))

    said = [statement(f, groups[x], groups[y]) for f, x, y in premises]
    r.shuffle(said)
    claim = statement(goal[0], groups[a], groups[b])
    steps = [f"The All and No statements leave these kinds of people: {'; '.join(kind(g) for g in allowed)}."]
    if goal[0] in ("all", "no"):
        bad = [g for g in allowed if a in g and (b not in g if goal[0] == "all" else b in g)]
        steps.append("None of them breaks the conclusion." if ok else f"'{kind(bad[0])}' is possible and breaks the conclusion.")
    elif ok:
        steps.append(f"Someone must exist among: {'; '.join(kind(g) for g in forced[0])}. All of these fit the conclusion.")
    else:
        steps.append("Nothing forces a person who fits the conclusion to exist.")
    answer = "Yes" if ok else "No"
    text = f"{'. '.join(said)}. Every group has at least one member. " + r.say(f"Does it definitely follow that: {claim}?", f"Must this be true: {claim}?")
    return f"{text} Answer Yes or No.", ". ".join(said) + ".", steps, f"So '{claim}' {'must' if ok else 'need not'} be true.", answer


OFFICIAL = {"seating": seating, "blood_relations": blood_relations, "scheduling": scheduling, "direction": direction,
            "coding": coding, "series": series, "clock_calendar": clock_calendar, "arithmetic": arithmetic}
EXTRA = {"ranking": ranking, "truth": truth, "mix_code_direction": mix_code_direction}
HELD_OUT = {"syllogism": syllogism, "mix_family_ranking": mix_family_ranking}


def make(r, families, levels, count, split, seen):
    """count puzzles spread evenly over the families; never repeats a puzzle in `seen`."""
    r.test = split != "train"
    rows, names = [], list(families)
    for i in range(count):
        family = names[i % len(names)]
        level = levels[i // len(names) % len(levels)]
        for _ in range(5000):
            made = families[family](r, level)
            # Steps and answer identify a puzzle even when it is worded differently.
            if made and (*made[2], made[4]) not in seen:
                break
        else:
            raise RuntimeError(f"cannot make enough new {family} puzzles at level {level}")
        question, facts, steps, check, answer = made
        seen.add((*steps, answer))
        rows.append({"id": f"{split}_{i:05d}", "family": family, "level": level, "split": split, "question": question,
                     "solution": f"Facts: {facts}\nSteps:\n" + "\n".join(steps) + f"\nCheck: {check}\nANSWER: {answer}", "answer": answer})
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(path, len(rows), dict(Counter(row["family"] for row in rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--train-size", type=int, default=6000)
    ap.add_argument("--dev-size", type=int, default=200, help="puzzles per split")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    seen = set()
    dev = make(Rng(args.seed), OFFICIAL, [1, 2, 3], args.dev_size, "seen", seen)
    dev += make(Rng(args.seed + 1), OFFICIAL, [4, 5], args.dev_size, "harder", seen)
    dev += make(Rng(args.seed + 2), HELD_OUT, [1, 2, 3], args.dev_size, "unseen", seen)
    write(out / "dev.jsonl", dev)
    write(out / "dev_unlabeled.jsonl", [{k: p[k] for k in ("id", "family", "question")} for p in dev])
    jobs = [("train_r1", OFFICIAL, [1, 2, 3]), ("train_r2", OFFICIAL | EXTRA, [1, 2, 3]),
            ("train_final", OFFICIAL | EXTRA | HELD_OUT, [1, 2, 3, 4, 5])]
    with Pool(len(jobs)) as pool:
        made = [pool.apply_async(make, (Rng(args.seed + 10 + i), families, levels, args.train_size, "train", seen))
                for i, (_, families, levels) in enumerate(jobs)]
        for (name, _, _), result in zip(jobs, made):
            rows = result.get()
            random.Random(args.seed).shuffle(rows)
            write(out / f"{name}.jsonl", rows)
