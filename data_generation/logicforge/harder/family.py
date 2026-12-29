from __future__ import annotations

from .common import MEN, WOMEN, Puzzle, Redraw

WORDS = {"parent": ("father", "mother"), "child": ("son", "daughter"), "sibling": ("brother", "sister"),
         "spouse": ("husband", "wife"), "grandparent": ("grandfather", "grandmother"),
         "grandchild": ("grandson", "granddaughter"), "uncle": ("uncle", "aunt"), "nephew": ("nephew", "niece"),
         "cousin": ("cousin", "cousin"), "parent-in-law": ("father-in-law", "mother-in-law"),
         "child-in-law": ("son-in-law", "daughter-in-law"), "sibling-in-law": ("brother-in-law", "sister-in-law")}
CHOICES = ("father, mother, son, daughter, brother, sister, grandfather, grandmother, grandson, granddaughter, uncle, "
           "aunt, nephew, niece, husband, wife, cousin, father-in-law, mother-in-law, son-in-law, daughter-in-law, "
           "brother-in-law, sister-in-law")
RULES = ("Assume every marriage is between a man and a woman, nobody has married more than once, there are no step- or "
         "half-relations, and there are no family links other than those implied by the statements.")


class Family:
    def __init__(self, rng):
        self.rng, self.men, self.women = rng, rng.sample(MEN, 14), rng.sample(WOMEN, 14)
        self.sex, self.parents, self.spouse = {}, {}, {}
        top = self.couple()
        middle = [self.child(top) for _ in range(rng.choice((2, 3, 3)))]
        for i, p in enumerate(middle):
            if i < 2 or rng.random() < 0.5:
                self.marry(p)
                for _ in range(rng.choice((1, 2, 2))):
                    self.child((p, self.spouse[p]))
        if rng.random() < 0.5:
            side = self.spouse[middle[0]]
            self.parents[side] = self.couple()
            if rng.random() < 0.6:
                self.child(self.parents[side])

    def person(self, sex):
        p = (self.men if sex == 0 else self.women).pop()
        self.sex[p] = sex
        return p

    def couple(self):
        a, b = self.person(0), self.person(1)
        self.spouse[a], self.spouse[b] = b, a
        return a, b

    def marry(self, p):
        q = self.person(1 - self.sex[p])
        self.spouse[p], self.spouse[q] = q, p

    def child(self, parents):
        c = self.person(self.rng.randrange(2))
        self.parents[c] = tuple(parents)
        return c

    def up(self, p):
        return set(self.parents.get(p, ()))

    def kin(self, x, y):
        up, sp = self.up, self.spouse.get
        siblings = lambda a, b: a != b and bool(up(a)) and up(a) == up(b)
        if x == y:
            return None
        if x in up(y):
            return "parent"
        if y in up(x):
            return "child"
        if siblings(x, y):
            return "sibling"
        if sp(x) == y:
            return "spouse"
        if any(x in up(p) for p in up(y)):
            return "grandparent"
        if any(y in up(p) for p in up(x)):
            return "grandchild"
        if any(siblings(z, p) for p in up(y) for z in (x, sp(x))):
            return "uncle"
        if any(siblings(z, p) for p in up(x) for z in (y, sp(y))):
            return "nephew"
        if any(siblings(p, q) for p in up(x) for q in up(y)):
            return "cousin"
        if sp(y) and x in up(sp(y)):
            return "parent-in-law"
        if sp(x) and y in up(sp(x)):
            return "child-in-law"
        if sp(y) and siblings(x, sp(y)) or sp(x) and siblings(sp(x), y):
            return "sibling-in-law"
        return None

    def word(self, x, y):
        k = self.kin(x, y)
        return WORDS[k][self.sex[x]] if k else None

    def links(self):
        people, out = list(self.sex), {p: [] for p in self.sex}
        for a in people:
            for b in people:
                if self.kin(a, b) in ("parent", "child", "sibling", "spouse"):
                    out[a].append(b)
        return out


def chain(rng, fam, start, length):
    links, path = fam.links(), [start]
    while len(path) < length:
        nxt = [p for p in links[path[-1]] if p not in path and fam.kin(p, start)]
        if not nxt:
            raise Redraw
        path.append(rng.choice(nxt))
    return path


def make(rng) -> Puzzle:
    fam = Family(rng)
    path = chain(rng, fam, rng.choice(list(fam.sex)), rng.randint(5, 10))
    y, x = path[0], path[-1]
    answer = fam.word(x, y)
    keep = {"cousin": 1.0, "uncle": .6, "aunt": .6, "nephew": .6, "niece": .6}.get(answer, .45)
    if rng.random() > keep:
        raise Redraw
    links = fam.links()
    used = {frozenset(e) for e in zip(path, path[1:])}
    others = [frozenset((a, b)) for a in links for b in links[a] if a < b and frozenset((a, b)) not in used]
    extra = rng.sample(sorted(others, key=sorted), min(len(others), rng.randint(2, 5)))
    facts, known = [], set()
    for e in [*used, *extra]:
        a, b = rng.sample(sorted(e), 2)
        w = fam.word(a, b)
        facts.append(rng.choice((f"{a} is {b}'s {w}.", f"{a} is the {w} of {b}.")))
        known |= {a, b} if fam.kin(a, b) == "spouse" else {a}
    facts += [f"{p} is {'male' if fam.sex[p] == 0 else 'female'}." for p in path if p not in known]
    rng.shuffle(facts)
    lines = [f"Chain of links: {' - '.join(path)}. Build outwards from {y}."]
    for prev, p in zip(path, path[1:]):
        if prev == y:
            lines.append(f"{p} is {y}'s {fam.word(p, y)}.")
        else:
            lines.append(f"{p} is {prev}'s {fam.word(p, prev)}; {prev} is {y}'s {fam.word(prev, y)}, "
                         f"so {p} is {y}'s {fam.word(p, y)}.")
    opening = rng.choice(("", "Here are some facts about one family. ", "At a wedding a guest notes these facts. "))
    ask = rng.choice(("How is {x} related to {y}?", "What is {x} to {y}?")).format(x=x, y=y)
    q = (f"{opening}{' '.join(facts)} {RULES} {ask} Complete the sentence \"{x} is {y}'s ____.\" Choose one word from: "
         f"{CHOICES}. Answer with just the word.")
    return Puzzle(q, answer, "word", "\n".join(lines), "cousin" if answer == "cousin" else "other")
