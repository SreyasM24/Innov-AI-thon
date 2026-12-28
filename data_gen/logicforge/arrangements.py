"""Order (race) and Position (seating): solved by eliminating arrangements."""
from __future__ import annotations

import random
from itertools import combinations

import numpy as np

from .core import ORDINALS, Clue, Question, Reference, Unsuitable, position_table


class Arrangement:
    """Common logic. Subclasses supply wording, clue kinds and questions."""
    name: str
    story: str
    templates: dict[str, tuple[str, ...]]
    direct_kinds: frozenset[str]     # clues that give a place away
    place_word: str

    def __init__(self, rng: random.Random, n: int, genders: list[str]):
        self.n = n
        places = list(range(n))
        rng.shuffle(places)
        self.place = places                      # place[p] = 0-based place of person p
        self.who = {k: p for p, k in enumerate(places)}
        self.clues = self._pick_clues(rng)

    def mask(self, clue: Clue) -> np.ndarray:
        raise NotImplementedError

    def true_clues(self) -> list[Clue]:
        raise NotImplementedError

    def solutions(self) -> np.ndarray:
        """Independent re-solve from the clues alone."""
        keep = np.ones(len(position_table(self.n)), bool)
        for c in self.clues:
            keep &= self.mask(c)
        return position_table(self.n)[keep]

    def told(self, person: int) -> bool:
        """True when a clue states this person's place outright, which makes a question trivial."""
        return any(c.kind in self.direct_kinds and c.people[0] == person for c in self.clues)

    def is_unique(self) -> bool:
        found = self.solutions()
        return len(found) == 1 and list(found[0]) == self.place

    def _pick_clues(self, rng: random.Random) -> list[Clue]:
        pool = self.true_clues()
        rng.shuffle(pool)
        kinds = sorted({c.kind for c in pool})
        weight = {k: rng.random() for k in kinds}          # vary which kinds dominate
        pool.sort(key=lambda c: rng.random() * (0.4 + weight[c.kind]), reverse=True)
        keep = np.ones(len(position_table(self.n)), bool)
        chosen, direct = [], 0
        for c in pool:
            if c.kind in self.direct_kinds and direct:
                continue
            new = keep & self.mask(c)
            if new.sum() < keep.sum():
                chosen.append(c)
                keep = new
                direct += c.kind in self.direct_kinds
            if keep.sum() == 1:
                break
        if keep.sum() != 1:
            raise Unsuitable
        for c in list(chosen):                              # drop redundant clues
            rest = [x for x in chosen if x is not c]
            if rest and np.logical_and.reduce([self.mask(x) for x in rest]).sum() == 1:
                chosen = rest
        if len(chosen) < 2:
            raise Unsuitable
        rng.shuffle(chosen)
        return chosen

    def steps(self, names: list[str], style: int) -> list[str]:
        """Use the most informative clue first and state what it settles."""
        table = position_table(self.n)
        keep, left = np.ones(len(table), bool), list(self.clues)
        known = [set(range(self.n)) for _ in range(self.n)]
        lines = []
        while left:
            c = min(left, key=lambda x: (keep & self.mask(x)).sum())
            left.remove(c)
            keep &= self.mask(c)
            now = [set(table[keep][:, p].tolist()) for p in range(self.n)]
            fixed = [f"{names[p]} {min(now[p]) + 1}" for p in range(self.n)
                     if len(now[p]) == 1 < len(known[p])]
            narrow = [f"{names[p]} " + " or ".join(str(k + 1) for k in sorted(now[p]))
                      for p in range(self.n) if len(now[p]) == 2 < len(known[p])]
            known = now
            found = ", ".join(fixed + narrow[:2])
            lines.append(c.render(self.templates, names, style)[:-1] + (f": {found}." if found else "."))
        order = ", ".join(names[self.who[k]] for k in range(self.n))
        return lines + [f"{self.place_word}: {order}."]



class Order(Arrangement):
    name = "order"
    story = "They ran a race, and there were no ties."
    place_word = "From first to last"
    direct_kinds = frozenset({"rank"})
    templates = {
        "before": ("{0} finished before {1}.", "{1} finished after {0}.", "{0} was faster than {1}."),
        "right_after": ("{0} finished immediately after {1}.", "{1} finished immediately before {0}.",
                        "{0} was the very next person to finish after {1}."),
        "gap": ("Exactly {v[0]} finished between {0} and {1}.", "Between {0} and {1}, exactly {v[0]} finished.",
                "There were exactly {v[0]} between {0} and {1} at the finish."),
        "not_edge": ("{0} finished neither first nor last.", "{0} was not first and not last.",
                     "{0} came neither first nor last."),
        "rank": ("{0} finished {v[0]}.", "{0} came {v[0]}.", "{0} took {v[0]} place."),
    }

    def true_clues(self):
        out = []
        for a, b in combinations(range(self.n), 2):
            a, b = (a, b) if self.place[a] < self.place[b] else (b, a)
            d = self.place[b] - self.place[a]
            out.append(Clue("before", (a, b)))
            if d == 1:
                out.append(Clue("right_after", (b, a)))
            else:
                out.append(Clue("gap", (a, b), (_people(d - 1), d - 1)))
        for p in range(self.n):
            out.append(Clue("rank", (p,), (ORDINALS[self.place[p]], self.place[p])))
            if 0 < self.place[p] < self.n - 1:
                out.append(Clue("not_edge", (p,)))
        return out

    def mask(self, c):
        t = position_table(self.n)
        a = t[:, c.people[0]].astype(int)
        b = t[:, c.people[-1]].astype(int)
        return {"before": lambda: a < b, "right_after": lambda: a == b + 1,
                "gap": lambda: np.abs(a - b) == c.values[1] + 1,
                "not_edge": lambda: (a > 0) & (a < self.n - 1),
                "rank": lambda: a == c.values[1]}[c.kind]()

    def references(self):
        return [Reference(self.who[k], f"the person who finished {ORDINALS[k]}")
                for k in range(self.n) if not self.told(self.who[k])]

    def questions(self, person):
        k = self.place[person]
        out = [] if self.told(person) else [
            Question("In which position did {ref} finish? Answer with just the integer.", str(k + 1))]
        if k + 1 < self.n:
            out.append(Question("Who finished immediately after {ref}? Answer with just the name.",
                                "{0}", (self.who[k + 1],)))
        return out

    def solo_questions(self):
        return [Question(f"Who finished {ORDINALS[k]}? Answer with just the name.", "{0}", (self.who[k],))
                for k in range(self.n) if not self.told(self.who[k])]


class Position(Arrangement):
    name = "position"
    story = ("They sit in one row of {n} seats, all facing north. "
             "Left and right are from the point of view of the people seated.")
    place_word = "From left to right"
    direct_kinds = frozenset({"end"})
    templates = {
        "left_of": ("{0} sits somewhere to the left of {1}.", "{1} sits somewhere to the right of {0}.",
                    "{0} is seated to the left of {1}, though not necessarily next to {1}."),
        "next_left": ("{0} sits immediately to the left of {1}.", "{1} sits immediately to the right of {0}.",
                      "{0} is in the seat directly to the left of {1}."),
        "neighbour": ("{0} is an immediate neighbour of {1}.", "{0} and {1} sit next to each other.",
                      "{0} is seated right beside {1}."),
        "gap": ("Exactly {v[0]} sit{v[2]} between {0} and {1}.", "Between {0} and {1}, there {v[3]} exactly {v[0]}.",
                "{0} and {1} have exactly {v[0]} between them."),
        "not_end": ("{0} does not sit at either end.", "{0} is not at an end of the row.",
                    "{0} is in neither of the end seats."),
        "end": ("{0} sits at the {v[0]} end.", "The {v[0]} end seat belongs to {0}.",
                "{0} occupies the seat at the {v[0]} end of the row."),
    }

    def true_clues(self):
        out = []
        for a, b in combinations(range(self.n), 2):
            a, b = (a, b) if self.place[a] < self.place[b] else (b, a)
            d = self.place[b] - self.place[a]
            out.append(Clue("left_of", (a, b)))
            if d == 1:
                out += [Clue("next_left", (a, b)), Clue("neighbour", (a, b))]
            else:
                one = d == 2
                out.append(Clue("gap", (a, b), (_people(d - 1), d - 1, "s" if one else "", "is" if one else "are")))
        for p in range(self.n):
            if self.place[p] in (0, self.n - 1):
                out.append(Clue("end", (p,), ("left" if self.place[p] == 0 else "right",)))
            else:
                out.append(Clue("not_end", (p,)))
        return out

    def mask(self, c):
        t = position_table(self.n)
        a = t[:, c.people[0]].astype(int)
        b = t[:, c.people[-1]].astype(int)
        return {"left_of": lambda: a < b, "next_left": lambda: a + 1 == b,
                "neighbour": lambda: np.abs(a - b) == 1,
                "gap": lambda: np.abs(a - b) == c.values[1] + 1,
                "not_end": lambda: (a > 0) & (a < self.n - 1),
                "end": lambda: a == (0 if c.values[0] == "left" else self.n - 1)}[c.kind]()

    def references(self):
        spot = {0: "the person at the left end", self.n - 1: "the person at the right end"}
        return [Reference(self.who[k], spot.get(k, f"the person sitting {ORDINALS[k]} from the left end"))
                for k in range(self.n) if not self.told(self.who[k])]

    def questions(self, person):
        k = self.place[person]
        out = [] if self.told(person) else [Question("How many people sit to the left of {ref}? Answer with just the integer.", str(k))]
        if k + 1 < self.n:
            out.append(Question("Who sits immediately to the right of {ref}? Answer with just the name.",
                                "{0}", (self.who[k + 1],)))
        if k:
            out.append(Question("Who sits immediately to the left of {ref}? Answer with just the name.",
                                "{0}", (self.who[k - 1],)))
        return out

    def solo_questions(self):
        out = []
        for side, person_at in (("left", lambda k: self.who[k]), ("right", lambda k: self.who[self.n - 1 - k])):
            for k in range(self.n):
                if not self.told(person_at(k)):
                    spot = f"{ORDINALS[k]} from the {side} end" if k else f"at the {side} end"
                    out.append(Question(f"Who sits {spot}? Answer with just the name.", "{0}", (person_at(k),)))
        return out


def _people(k: int) -> str:
    return "one person" if k == 1 else f"{('zero', 'one', 'two', 'three', 'four', 'five', 'six')[k]} people"
