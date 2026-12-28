"""Combine one or two skills into a single puzzle with a worked solution."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .arrangements import Order, Position
from .core import FEMALE, MALE, Question, Reference, Unsuitable, structure_hash
from .facts import Arithmetic, Direction, Family
from .truth import Truth

SKILLS = {c.name: c for c in (Order, Position, Family, Direction, Arithmetic, Truth)}
PEOPLE_AT_LEVEL = {1: 4, 2: 5, 3: 6, 4: 7}


@dataclass
class Puzzle:
    skills: tuple[str, ...]          # (first, second): the first finds the person, the second asks about them
    level: int
    genders: list[str]
    worlds: list = field(repr=False)
    question: Question
    reference: Reference | None

    @property
    def n(self) -> int:
        return PEOPLE_AT_LEVEL[self.level]

    @property
    def key(self) -> str:
        clues = [c for w in self.worlds for c in w.clues]
        asked = (self.reference.phrase if self.reference else "") + self.question.text
        return structure_hash(self.skills, clues, asked, self.n)

    def verified(self) -> bool:
        return all(w.is_unique() for w in self.worlds)

    def render(self, rng: random.Random, styles: tuple[int, ...] = (0, 1)) -> dict[str, str]:
        """Write the puzzle with fresh names, clue order and wording."""
        names = _names(rng, self.genders)
        lines, solved = [], []
        for w in self.worlds:
            lines += [c.render(w.templates, names, rng.choice(styles)) for c in w.clues]
            solved.append(w.steps(names, styles[0]))
        rng.shuffle(lines)
        roll = rng.sample(names, len(names))
        intro = f"{', '.join(roll[:-1])} and {roll[-1]} are " + \
                ("members of one family." if "family" in self.skills else f"{self.n} friends.")
        story = " ".join([intro] + [w.story.format(n=self.n) for w in self.worlds if w.story])
        q, r = self.question, self.reference
        fill = lambda text, who: text.format(*[names[p] for p in who], ref="{ref}") if who else text
        ask, steps = fill(q.text, q.people), list(solved[0])
        if r:
            ask = ask.replace("{ref}", fill(r.phrase, r.people))
            steps.append(fill(r.reason, r.people) or f"So {fill(r.phrase, r.people)} is {names[r.person]}.")
            steps += solved[1]
        if q.reason:
            steps.append(fill(q.reason, q.people))
        answer = fill(q.answer, q.people)
        goal = ask.split("? ")[0] + "?"
        body = "\n".join(f"{i}. {t}" for i, t in enumerate(lines, 1))
        solution = (f"Facts: {self.n} people, {len(lines)} clues. Find: {goal}\nSteps: " + " ".join(steps) +
                    f"\nCheck: this fits all {len(lines)} clues.\nANSWER: {answer}")
        return {"question": f"{story}\n{body}\n{ask}", "answer_type": answer_type(ask), "answer": answer,
                "solution": solution, "solution_plain": "\n".join(steps) + f"\nANSWER: {answer}"}


def answer_type(ask: str) -> str:
    """The official scorer's answer type, read from the format hint we wrote."""
    hint = ask.split("? ", 1)[1]
    for word, kind in (("name", "name"), ("integer", "integer"), ("direction", "direction"),
                       ("decimal", "decimal"), ("word", "word")):
        if word in hint:
            return kind
    raise ValueError(hint)


def make_puzzle(rng: random.Random, skills: tuple[str, ...], level: int, tries: int = 2000) -> Puzzle:
    """Draw until the puzzle is valid, uniquely solvable and re-verified from its clues."""
    n = PEOPLE_AT_LEVEL[level]
    for _ in range(tries):
        genders = [rng.choice("MF") for _ in range(n)]
        try:
            worlds = [SKILLS[s](rng, n, genders) for s in skills]
            if len(skills) == 1:
                options = worlds[0].solo_questions()
                puzzle = Puzzle(skills, level, genders, worlds, rng.choice(options), None) if options else None
            else:
                refs = worlds[0].references()
                ref = rng.choice(refs) if refs else None
                options = worlds[1].questions(ref.person) if ref else []
                puzzle = Puzzle(skills, level, genders, worlds, rng.choice(options), ref) if options else None
        except Unsuitable:
            continue
        if puzzle and puzzle.verified():
            return puzzle
    raise RuntimeError(f"no valid puzzle for {skills} at level {level}")


def _names(rng: random.Random, genders: list[str]) -> list[str]:
    men, women = rng.sample(MALE, len(genders)), rng.sample(FEMALE, len(genders))
    return [women[i] if g == "F" else men[i] for i, g in enumerate(genders)]
