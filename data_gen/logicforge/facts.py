"""Family, Direction and Arithmetic: solved by following stated facts."""
from __future__ import annotations

import math
import random

from .core import Clue, Question, Reference, Unsuitable

RELATION = {"parent": ("father", "mother"), "child": ("son", "daughter"), "sibling": ("brother", "sister"),
            "grandparent": ("grandfather", "grandmother"), "grandchild": ("grandson", "granddaughter"),
            "uncle": ("uncle", "aunt"), "nephew": ("nephew", "niece"), "cousin": ("cousin", "cousin")}


class Family:
    name = "family"
    story = ""
    templates = {
        "parent": ("{0} is the {v[0]} of {1}.", "{0} is {1}'s {v[0]}.", "{1} has a {v[0]} named {0}."),
        "child": ("{0} is the {v[0]} of {1}.", "{0} is {1}'s {v[0]}.", "{1} has a {v[0]} named {0}."),
        "gender": ("{0} is a {v[0]}.", "{0} is a {v[0]}.", "{0}, a {v[0]}, is part of this family."),
    }

    def __init__(self, rng: random.Random, n: int, genders: list[str]):
        self.n, self.gender = n, genders
        ids = list(range(n))
        rng.shuffle(ids)
        self.parent, depth = {}, {ids[0]: 0}
        for p in ids[1:]:
            boss = rng.choice([q for q in depth if depth[q] < 2])
            self.parent[p], depth[p] = boss, depth[boss] + 1
        if max(depth.values()) < 2:
            raise Unsuitable
        for _ in range(200):
            self.clues = [self._edge(rng, p, q) for p, q in self.parent.items()]
            unsaid = set(range(n)) - {c.people[0] for c in self.clues}
            if len(unsaid) == 1:                 # n people but n-1 links, so one gender needs its own clue
                p = unsaid.pop()
                self.clues.append(Clue("gender", (p,), ("woman" if genders[p] == "F" else "man",)))
                rng.shuffle(self.clues)
                return
        raise Unsuitable

    def _word(self, rel: str, p: int) -> str:
        return RELATION[rel][self.gender[p] == "F"]

    def _edge(self, rng, child, parent):
        if rng.random() < 0.5:
            return Clue("parent", (parent, child), (self._word("parent", parent),))
        return Clue("child", (child, parent), (self._word("child", child),))

    def is_unique(self) -> bool:
        """Rebuild the tree from the clues; every parent and gender must be stated."""
        parent, gender = {}, {}
        for c in self.clues:
            a = c.people[0]
            gender[a] = "F" if c.values[0] in ("mother", "daughter", "woman") else "M"
            if c.kind != "gender":
                parent.update({c.people[1]: a} if c.kind == "parent" else {a: c.people[1]})
        return parent == self.parent and all(gender.get(p) == self.gender[p] for p in range(self.n))

    def relation(self, a: int, b: int) -> tuple[str, str]:
        """What a is to b, with the short reason. Names are {0}=a, {1}=b, {2}, {3}=links."""
        pa, pb = self.parent.get(a), self.parent.get(b)
        ga, gb = self.parent.get(pa), self.parent.get(pb)
        if pb == a:
            return "parent", ()
        if pa == b:
            return "child", ()
        if pa is not None and pa == pb:
            return "sibling", (pa,)
        if gb == a:
            return "grandparent", (pb,)
        if ga == b:
            return "grandchild", (pa,)
        if pa is not None and pa == gb:
            return "uncle", (pb, pa)
        if pb is not None and pb == ga:
            return "nephew", (pa, pb)
        if ga is not None and ga == gb:
            return "cousin", (pa, pb, ga)
        raise Unsuitable

    def _reason(self, a, b):
        rel, links = self.relation(a, b)
        w, names = self._word(rel, a), (a, b, *links)
        par = lambda p: self._word("parent", p)
        text = {"parent": lambda: "", "child": lambda: "",
                "sibling": lambda: "{0} and {1} are both children of {2}. ",
                "grandparent": lambda: f"{{1}}'s {par(links[0])} is {{2}}, and {{2}}'s {par(a)} is {{0}}. ",
                "grandchild": lambda: f"{{0}}'s {par(links[0])} is {{2}}, and {{2}}'s {par(b)} is {{1}}. ",
                "uncle": lambda: f"{{1}}'s {par(links[0])} is {{2}}. {{0}} and {{2}} are both children of {{3}}. ",
                "nephew": lambda: f"{{0}}'s {par(links[0])} is {{2}}. {{1}} and {{2}} are both children of {{3}}. ",
                "cousin": lambda: f"{{0}}'s {par(links[0])} is {{2}} and {{1}}'s {par(links[1])} is {{3}}. "
                                  f"{{2}} and {{3}} are both children of {{4}}. "}[rel]()
        return rel, w, names, text + f"So {{0}} is {{1}}'s {w}."

    def steps(self, names, style):
        return []

    def references(self):
        out = []
        for b in range(self.n):
            named: dict[str, list[int]] = {}
            for a in range(self.n):
                if a != b:
                    rel = self.relation(a, b)[0]
                    if rel not in ("parent", "child"):
                        named.setdefault(self._word(rel, a), []).append(a)
            for word, who in named.items():
                if len(who) == 1:
                    _, _, people, why = self._reason(who[0], b)
                    out.append(Reference(who[0], f"{{1}}'s {word}", people, why))
        return out

    def questions(self, person):
        out = []
        for b in range(self.n):
            if b != person:
                rel, word, people, why = self._reason(person, b)
                if rel not in ("parent", "child"):
                    out.append(Question("How is {ref} related to {1}? Answer with just the word (e.g. uncle).",
                                        word, people, why))
        return out

    def solo_questions(self):
        out = []
        for a in range(self.n):
            for q in self.questions(a):
                out.append(Question(q.text.replace("{ref}", "{0}"), q.answer, q.people, q.reason))
        return out


COMPASS = {(0, 1): "North", (1, 1): "North-East", (1, 0): "East", (1, -1): "South-East",
           (0, -1): "South", (-1, -1): "South-West", (-1, 0): "West", (-1, 1): "North-West"}
MOVES = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}


class Direction:
    name = "direction"
    story = "Each of them lives in a different house."
    templates = {"offset": ("{0}'s house is {v[0]} km {v[1]} of {1}'s house.",
                            "Going {v[0]} km {v[1]} from {1}'s house leads to {0}'s house.",
                            "{0} lives {v[0]} km due {v[1]} of {1}.")}

    def __init__(self, rng, n, genders):
        self.n = n
        ids = list(range(n))
        rng.shuffle(ids)
        self.at = {ids[0]: (0, 0)}
        self.chain = []
        for p in ids[1:]:
            q, way, d = rng.choice(list(self.at)), rng.choice(list(MOVES)), rng.randint(1, 5)
            spot = tuple(self.at[q][i] + d * MOVES[way][i] for i in (0, 1))
            if spot in self.at.values():
                raise Unsuitable
            self.at[p] = spot
            self.chain.append(Clue("offset", (p, q), (d, way)))
        self.clues = rng.sample(self.chain, len(self.chain))

    def is_unique(self) -> bool:
        """Place houses from the clues alone, in any order, and compare."""
        root = self.chain[0].people[1]
        at, left = {root: (0, 0)}, list(self.clues)
        while left:
            ready = [c for c in left if c.people[1] in at]
            if not ready:
                return False
            for c in ready:
                at[c.people[0]] = tuple(at[c.people[1]][i] + c.values[0] * MOVES[c.values[1]][i] for i in (0, 1))
                left.remove(c)
        return at == self.at

    def steps(self, names, style):
        spot = lambda p: f"{names[p]} ({self.at[p][0]}, {self.at[p][1]})"
        return [f"Use (east, north) in km. Put {spot(self.chain[0].people[1])}.",
                "Then " + ", ".join(spot(c.people[0]) for c in self.chain) + "."]

    def references(self):
        out = []
        for word, axis, sign in (("north", 1, 1), ("south", 1, -1), ("east", 0, 1), ("west", 0, -1)):
            score = {p: sign * xy[axis] for p, xy in self.at.items()}
            best = [p for p in score if score[p] == max(score.values())]
            if len(best) == 1:
                out.append(Reference(best[0], f"the person who lives furthest {word}", (best[0],),
                                     f"{{0}} lives furthest {word}."))
        return out

    def questions(self, person):
        out = []
        for b in range(self.n):
            if b == person or any(set(c.people) == {b, person} for c in self.chain):
                continue                         # skip pairs that one clue already links
            dx, dy = (self.at[person][i] - self.at[b][i] for i in (0, 1))
            gap = f"From {{1}} to {{0}}: {dx} east, {dy} north."
            if dx == 0 or dy == 0 or abs(dx) == abs(dy):
                way = COMPASS[(dx > 0) - (dx < 0), (dy > 0) - (dy < 0)]
                out.append(Question("In which direction is {ref}'s house from {1}'s house? "
                                    "Answer with just the direction (e.g. North, South-West).", way, (person, b), gap))
            if dx and dy:
                sq = dx * dx + dy * dy
                out.append(Question("What is the straight-line distance in km between {ref}'s house and {1}'s house? "
                                    "Answer with just the number, rounded to 2 decimal places if needed.", f"{math.sqrt(sq):.2f}", (person, b),
                                    gap + f" Distance = sqrt({dx * dx} + {dy * dy}) = sqrt({sq}) = {math.sqrt(sq):.2f}."))
        return out

    def solo_questions(self):
        return [Question(q.text.replace("{ref}", "{0}"), q.answer, q.people, q.reason)
                for p in range(self.n) for q in self.questions(p)]


class Arithmetic:
    name = "arithmetic"
    story = "Each of them has some marbles."
    templates = {
        "start": ("{0} has {v[0]} marbles.", "{0} owns {v[0]} marbles.", "There are {v[0]} marbles in {0}'s bag."),
        "more": ("{0} has {v[0]} more marbles than {1}.", "{0} has {v[0]} marbles more than {1} does.",
                 "Compared with {1}, {0} has {v[0]} extra marbles."),
        "fewer": ("{0} has {v[0]} fewer marbles than {1}.", "{1} has {v[0]} more marbles than {0}.",
                  "{0} is {v[0]} marbles short of what {1} has."),
        "times": ("{0} has {v[1]} as many marbles as {1}.", "The number of marbles {0} has is {v[1]} the number {1} has.",
                  "Multiply {1}'s marbles by {v[0]} to get {0}'s marbles."),
        "sum": ("{0} has as many marbles as {1} and {2} together.",
                "{1} and {2} together have the same number of marbles as {0}.",
                "Adding {1}'s and {2}'s marbles gives the number {0} has."),
    }

    def __init__(self, rng, n, genders):
        self.n = n
        ids = list(range(n))
        rng.shuffle(ids)
        self.value = {ids[0]: rng.randint(4, 20)}
        self.chain = [Clue("start", (ids[0],), (self.value[ids[0]],))]
        for p in ids[1:]:
            have = list(self.value)
            kind = rng.choice(["more", "fewer", "times"] + ["sum"] * (len(have) > 1))
            q, k = rng.choice(have), rng.randint(2, 12)
            if kind == "sum":
                clue = Clue("sum", (p, *rng.sample(have, 2)))
            elif kind == "times":
                m = rng.randint(2, 3)
                clue = Clue("times", (p, q), (m, {2: "twice", 3: "three times"}[m]))
            else:
                clue = Clue(kind, (p, q), (k,))
            v = self._apply(clue, self.value)
            if not 1 < v < 400 or v in self.value.values():
                raise Unsuitable
            self.value[p] = v
            self.chain.append(clue)
        self.clues = rng.sample(self.chain, n)

    @staticmethod
    def _apply(c: Clue, known: dict[int, int]) -> int:
        q = [known[p] for p in c.people[1:]]
        return {"start": lambda: c.values[0], "more": lambda: q[0] + c.values[0], "fewer": lambda: q[0] - c.values[0],
                "times": lambda: q[0] * c.values[0], "sum": lambda: sum(q)}[c.kind]()

    def is_unique(self) -> bool:
        known, left = {}, list(self.clues)
        while left:
            ready = [c for c in left if all(p in known for p in c.people[1:])]
            if not ready:
                return False
            for c in ready:
                known[c.people[0]] = self._apply(c, known)
                left.remove(c)
        return known == self.value

    def steps(self, names, style):
        out = []
        for c in self.chain:
            a, q = names[c.people[0]], [self.value[p] for p in c.people[1:]]
            work = {"start": "", "more": f"{q[:1]} + {c.values}", "fewer": f"{q[:1]} - {c.values}",
                    "times": f"{q[:1]} x {c.values[:1]}", "sum": " + ".join(map(str, q))}[c.kind]
            work = "".join(ch for ch in work if ch not in "[](),")
            out.append(f"{a} = {work} = {self.value[c.people[0]]}." if work else f"{a} = {self.value[c.people[0]]}.")
        return [" ".join(out)]

    def references(self):
        top, low = max(self.value, key=self.value.get), min(self.value, key=self.value.get)
        return [Reference(top, "the person with the most marbles", (top,), "{0} has the most."),
                Reference(low, "the person with the fewest marbles", (low,), "{0} has the fewest.")]

    def questions(self, person):
        if person == self.chain[0].people[0]:
            return []                            # the starting amount is stated outright
        return [Question("How many marbles does {ref} have? Answer with just the integer.", str(self.value[person]))]

    def solo_questions(self):
        total = sum(self.value.values())
        work = " + ".join(str(v) for v in self.value.values())
        last = self.chain[-1].people[0]
        return [Question("How many marbles do they have altogether? Answer with just the integer.", str(total), (),
                         f"Total = {work} = {total}."),
                Question("How many marbles does {0} have? Answer with just the integer.", str(self.value[last]), (last,))]
