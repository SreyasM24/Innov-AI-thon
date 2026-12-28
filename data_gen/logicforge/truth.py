"""True or false: truth-tellers and liars, solved by assumption and contradiction."""
from __future__ import annotations

from itertools import product

from .core import Clue, Question, Reference, Unsuitable

KIND = {True: "truth-teller", False: "liar"}


class Truth:
    name = "truth"
    story = "Each of them either always tells the truth or always lies."
    templates = {
        "liar": ('{0} says, "{1} is a liar."', '{0} says, "{1} always lies."', '"{1} never tells the truth," says {0}.'),
        "honest": ('{0} says, "{1} is a truth-teller."', '{0} says, "{1} always tells the truth."',
                   '"{1} never lies," says {0}.'),
        "same": ('{0} says, "{1} and {2} are the same type."',
                 '{0} says, "{1} and {2} are either both truth-tellers or both liars."',
                 '"{1} and {2} are of one kind," says {0}.'),
        "differ": ('{0} says, "{1} and {2} are different types."',
                   '{0} says, "Exactly one of {1} and {2} is a liar."',
                   '"{1} and {2} are not of the same kind," says {0}.'),
    }

    def __init__(self, rng, n, genders):
        self.n = n
        odd, kind = rng.randrange(n), rng.random() < 0.5
        self.type = [kind if p == odd else not kind for p in range(n)] if rng.random() < 0.7 else \
            [rng.random() < 0.5 for _ in range(n)]
        self.clues = []
        for p in rng.sample(range(n), n):
            others = [q for q in range(n) if q != p]
            if rng.random() < 0.55:
                q = rng.choice(others)
                kind_ = "honest" if self.type[q] == self.type[p] else "liar"
                self.clues.append(Clue(kind_, (p, q)))
            else:
                a, b = rng.sample(others, 2)
                kind_ = "same" if (self.type[a] == self.type[b]) == self.type[p] else "differ"
                self.clues.append(Clue(kind_, (p, a, b)))
        if not self.is_unique():
            raise Unsuitable
        self.trace = self._find_trace()

    @staticmethod
    def holds(c: Clue, t) -> bool:
        said = {"liar": lambda: not t[c.people[1]], "honest": lambda: t[c.people[1]],
                "same": lambda: t[c.people[1]] == t[c.people[2]],
                "differ": lambda: t[c.people[1]] != t[c.people[2]]}[c.kind]()
        return said == t[c.people[0]]

    def is_unique(self) -> bool:
        good = [t for t in product((True, False), repeat=self.n) if all(self.holds(c, t) for c in self.clues)]
        return good == [tuple(self.type)]

    def _spread(self, person: int, value: bool):
        """Follow an assumption. Returns (known types, log, clue that breaks or None)."""
        known, log, moved = {person: value}, [], True
        while moved:
            moved = False
            for c in self.clues:
                free = [p for p in dict.fromkeys(c.people) if p not in known]
                fits = []
                for combo in product((True, False), repeat=len(free)):
                    t = {**known, **dict(zip(free, combo))}
                    if self.holds(c, t):
                        fits.append(t)
                if not fits:
                    return known, log, c
                if len(free) == 1 and len(fits) == 1:
                    known[free[0]] = fits[0][free[0]]
                    log.append((c, free[0], known[free[0]]))
                    moved = True
        return known, log, None

    def _find_trace(self):
        for p in range(self.n):
            _, bad_log, broken = self._spread(p, not self.type[p])
            full, good_log, bad = self._spread(p, self.type[p])
            if broken and bad is None and len(full) == self.n:
                return p, bad_log, broken, good_log
        raise Unsuitable

    def steps(self, names, style):
        p, bad_log, broken, good_log = self.trace
        show = lambda log: ", ".join(f"{names[q]} is a {KIND[v]}" for _, q, v in log)
        speaker = names[broken.people[0]]
        first = f"Suppose {names[p]} is a {KIND[not self.type[p]]}. "
        first += f"Then {show(bad_log)}. " if bad_log else ""
        first += f"But {speaker}'s statement then does not fit {speaker}'s type, so {names[p]} is a {KIND[self.type[p]]}."
        return [first, f"Now {show(good_log)}."] if good_log else [first]

    def references(self):
        out = []
        for value, word in KIND.items():
            who = [p for p in range(self.n) if self.type[p] == value]
            if len(who) == 1:
                out.append(Reference(who[0], f"the only {word}", (who[0],), f"{{0}} is the only {word}."))
        return out

    def questions(self, person):
        return [Question("Is {ref} a truth-teller or a liar? Answer with just the word (truth-teller or liar).", KIND[self.type[person]])]

    def solo_questions(self):
        liars = self.type.count(False)
        out = [Question("How many of them are liars? Answer with just the integer.", str(liars), (), f"Number of liars: {liars}.")]
        for r in self.references():
            out += [Question(f"Who is {r.phrase}? Answer with just the name.", "{0}", (r.person,))] * 3
        return out
