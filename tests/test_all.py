"""python -m unittest discover tests   (no GPU or ML libraries needed)"""
import itertools
import random
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from data_gen import generate as g  # noqa: E402
from eval import score as s  # noqa: E402
import solve  # noqa: E402


class Generators(unittest.TestCase):
    def test_every_family_and_level(self):
        for name, fn in (g.OFFICIAL | g.EXTRA | g.HELD_OUT).items():
            for level in range(1, 6):
                with self.subTest(name=name, level=level):
                    for p in g.make(g.Rng(level), {name: fn}, [level], 15, "seen", set()):
                        self.assertTrue(s.correct(s.extract(p["solution"]), p["answer"]))

    def test_seating_from_text_alone(self):
        """Solve puzzles by reading the English, independently of the generator."""
        r = g.Rng(7)
        r.test = True
        done = 0
        while done < 30:
            made = g.seating(r, 2)
            if not made:
                continue
            q, answer = made[0], made[4]
            people = [n for n in g.NAMES if re.search(rf"\b{n}\b", q)]
            clues = re.findall(r"\d+\. ([A-Z][^.]*)\.", q)
            fits = [o for o in itertools.permutations(people) if all(self.holds(c, {a: i + 1 for i, a in enumerate(o)}) for c in clues)]
            self.assertEqual(len(fits), 1, q)
            ask = q.split(". ")[-2] if "?" not in q else q
            if m := re.search(r"Who sits in seat (\d)", ask) or re.search(r"Who is (\d)\w+ from the left end", ask):
                self.assertEqual(fits[0][int(m[1]) - 1], answer)
            else:
                m = re.search(r"person (\d)\w+ from the right end", q)
                self.assertEqual(fits[0][-int(m[1])], answer)
            done += 1

    def holds(self, c, at):
        a = [at[w] for w in re.findall(r"[A-Z][a-z]+", c) if w in at]
        num = [int(x) for x in re.findall(r"\d+", c)]
        if "not" in c:
            return a[0] != num[0]
        if "immediately to the left" in c:
            return a[1] - a[0] == 1
        if "just to the right" in c:
            return a[0] - a[1] == 1
        if "to the left" in c:
            return a[0] < a[1]
        if "to the right" in c:
            return a[0] > a[1]
        if "between" in c.lower():
            return abs(a[0] - a[1]) == num[0] + 1
        return a[0] == num[0]

    def test_syllogisms_against_every_model(self):
        regions = [c for k in range(1, 4) for c in itertools.combinations(range(3), k)]
        worlds = [w for k in range(1, 8) for w in itertools.combinations(regions, k) if all(any(i in m for m in w) for i in range(3))]

        def true(w, p):
            f, a, b = p
            some = any(a in m and (b in m) == (f in ("some", "no")) for m in w)
            return some if f.startswith("some") else not some

        forms = ["all", "no", "some", "some_not"]
        r = random.Random(1)
        for _ in range(400):
            prem = [(r.choice(forms), *r.sample(range(3), 2)) for _ in range(2)]
            goal = (r.choice(forms), *r.sample(range(3), 2))
            ok = [w for w in worlds if all(true(w, p) for p in prem)]
            got = g.follows(prem, goal, 3)
            self.assertEqual(got is not None, bool(ok), prem)
            if ok:
                self.assertEqual(got[0], all(true(w, goal) for w in ok), (prem, goal))

    def test_blood_relations_table(self):
        """Check each step of the relation table on real family trees."""
        kids = {"ga": "abu", "gb": "abu", "a": "xyw", "m": "xyw", "u": "c", "v": "c", "x": "k", "s": "k", "ma": "mn", "mb": "mn"}
        kids = {p: {"abu": ["a", "u"], "xyw": ["x", "y"], "c": ["c"], "k": ["k", "l"], "mn": ["m", "n"]}[v] for p, v in kids.items()}
        wed = {frozenset(p) for p in [("ga", "gb"), ("a", "m"), ("u", "v"), ("x", "s"), ("ma", "mb")]}
        folk = set(kids) | {c for v in kids.values() for c in v}
        par = {c: {p for p in kids if c in kids[p]} for c in folk}
        sib = lambda a, b: a != b and bool(par[a] & par[b])  # noqa: E731
        sp = lambda a, b: frozenset((a, b)) in wed  # noqa: E731
        base = {"parent": lambda z, x: z in par[x], "child": lambda z, x: x in par[z], "sibling": sib, "spouse": sp}
        any_ = lambda f, h, z, y: any(f(z, t) and h(t, y) for t in folk)  # noqa: E731
        rel = dict(base, self=lambda z, y: z == y)
        rel["grandparent"] = lambda z, y: any_(base["parent"], base["parent"], z, y)
        rel["grandchild"] = lambda z, y: rel["grandparent"](y, z)
        rel["uncle"] = lambda z, y: any_(sib, base["parent"], z, y) or any(sp(z, t) and any_(sib, base["parent"], t, y) for t in folk)
        rel["nibling"] = lambda z, y: any_(base["child"], sib, z, y)
        rel["cousin"] = lambda z, y: any_(base["child"], rel["uncle"], z, y)
        rel["child-in-law"] = lambda z, y: any_(sp, base["child"], z, y)
        rel["parent-in-law"] = lambda z, y: rel["child-in-law"](y, z)
        rel["sibling-in-law"] = lambda z, y: any_(sp, sib, z, y) or any_(sib, sp, z, y)
        checked = set()
        for have, moves in g.STEP.items():
            for step, want in moves.items():
                for y, x, z in itertools.product(folk, repeat=3):
                    # The generator never asks for the parent of an uncle by marriage.
                    if (have, step) == ("uncle", "parent") and not any_(sib, base["parent"], x, y):
                        continue
                    if z != y and z != x and rel[have](x, y) and base[step](z, x):
                        self.assertTrue(rel[want](z, y), (have, step, y, x, z))
                        checked.add((have, step))
        self.assertGreaterEqual(len(checked), 20)


class Scoring(unittest.TestCase):
    def test_answer_format(self):
        same = [("Tue", "Tuesday"), ("NE", "North-East"), ("north east", "NE"), ("1,200", "1200"), ("42 km", "42"), ("**Leela**.", "leela"),
                ("the nephew", "nephew"), ("9:05", "09:05"), ("3.50", "3.5"), ("67.5 degrees", "67.5"), ("60 km/h", "60")]
        for a, b in same:
            self.assertTrue(s.correct(a, b), (a, b))
        for a, b in [("Leela or Ravi", "Leela"), ("", "Leela"), (None, "Leela"), ("12", "21"), ("I think Leela", "Leela")]:
            self.assertFalse(s.correct(a, b), (a, b))

    def test_extract_uses_last_line(self):
        self.assertEqual(s.extract("ANSWER: Ravi\nwait\n**ANSWER:** Leela\nbye"), "Leela")
        self.assertIsNone(s.extract("no answer"))

    def test_objective(self):
        gold = [{"id": k, "split": k, "family": "f", "answer": "1"} for k in s.WEIGHTS]
        self.assertAlmostEqual(s.score(gold, {"seen": "1", "harder": "1", "unseen": "1"})["objective"], 1)
        self.assertEqual(s.score(gold, {"seen": "1", "harder": "1", "unseen": "2"})["objective"], 0)


class Solve(unittest.TestCase):
    def test_choose(self):
        self.assertEqual(solve.choose(["ANSWER: NE", "ANSWER: South", "ANSWER: North-East"], "vote"), "NE")
        self.assertEqual(solve.choose(["ANSWER: A1", "ANSWER: B1", "cut off"], "refine"), "B1")
        self.assertEqual(solve.choose(["cut off"], "vote"), "")

    def run_with(self, generate, mode, seconds):
        puzzles = [{"id": str(i), "question": f"Q{i}"} for i in range(5)]
        info = {"parameters": 1, "sha256": {"w": "x"}}
        with tempfile.TemporaryDirectory() as d:
            solve.run(puzzles, generate, Path(d), info, mode, 3, 2, time.monotonic() + seconds)
            return s.read_predictions(d, [p["id"] for p in puzzles]), s.read_jsonl(Path(d) / "generations.jsonl")

    def test_refine_sees_the_draft(self):
        prompts = []

        def fake(chats, temperature, seed):
            prompts.extend(c[-1]["content"] for c in chats)
            return [(f"round {seed}\nANSWER: {seed}", 5) for _ in chats]
        predictions, generations = self.run_with(fake, "refine", 60)
        self.assertEqual(set(predictions.values()), {"2"})
        self.assertEqual(len(generations), 15)
        self.assertIn("round 1", prompts[-1])

    def test_time_limit_still_writes_valid_files(self):
        def slow(chats, temperature, seed):
            time.sleep(0.2)
            return [("ANSWER: 1", 5) for _ in chats]
        predictions, generations = self.run_with(slow, "vote", 0.45)
        self.assertEqual(len(predictions), 5)
        self.assertLess(len(generations), 15)


if __name__ == "__main__":
    unittest.main()
