from __future__ import annotations

from math import isqrt

from .common import INTEGER, Puzzle, Redraw, names, tries

COMPASS = ("North", "East", "South", "West")
MOVE = {"North": (0, 1), "East": (1, 0), "South": (0, -1), "West": (-1, 0)}
TURNS = {"left": 3, "right": 1, "around": 2}
RULE = ("Right turns go North, East, South, West, North. Left turns go North, West, South, East, North. "
        "Start at (0, 0); East is +x, North is +y.")
KINDS = ("one", "one", "one", "two", "two", "two", "facing", "facing", "degrees")


def walk(rng, name, legs):
    d, x, y = rng.randrange(4), 0, 0
    n = rng.randint(2, 15)
    text, steps = [f"{name} walks {n} km towards the {COMPASS[d]}."], []
    for i in range(legs):
        if i:
            turn, n = rng.choice(("left", "left", "right", "right", "around")), rng.randint(2, 15)
            d = (d + TURNS[turn]) % 4
            text.append(rng.choice(("Then {n} turns {t} and walks {k} km.", "Next, {n} turns {t} and goes {k} km."))
                        .format(n=name, t=turn, k=n))
        dx, dy = MOVE[COMPASS[d]]
        x, y = x + dx * n, y + dy * n
        steps.append(f"{turn + ': ' if i else ''}{COMPASS[d]} {n} -> ({x}, {y})")
    return " ".join(text), steps, (x, y), COMPASS[d]


def heading(dx, dy):
    return "-".join(p for p in ("North" if dy > 0 else "South" if dy < 0 else "",
                                "East" if dx > 0 else "West" if dx < 0 else "") if p)


def distance(dx, dy):
    sq = dx * dx + dy * dy
    r = isqrt(sq)
    if r * r != sq or r == 0:
        raise Redraw
    if 0 in (dx, dy):
        return r, f"Distance = {r}."
    return r, f"Distance: {abs(dx)}^2 + {abs(dy)}^2 = {dx * dx} + {dy * dy} = {sq} = {r}^2, so {r}."


def make(rng) -> Puzzle:
    return tries(lambda kind: draw(rng, kind), rng.choice(KINDS))


def draw(rng, kind) -> Puzzle:
    a, b = names(rng, 2)
    place = rng.choice(("home", "the school gate", "a temple", "the park", "the library"))
    if kind == "two":
        ta, sa, pa, _ = walk(rng, a, rng.randint(5, 7))
        tb, sb, pb, _ = walk(rng, b, rng.randint(5, 7))
        dx, dy = pa[0] - pb[0], pa[1] - pb[1]
        r, line = distance(dx, dy)
        lines = [RULE, f"{a}:", *sa, f"{b}:", *sb, f"Gap: {pa[0]} - ({pb[0]}) = {dx} and {pa[1]} - ({pb[1]}) = {dy}."]
        q = f"{a} and {b} leave {place} at the same time. {ta} {tb} "
        if rng.random() < 0.7:
            return Puzzle(q + f"How far apart (in km) are {a} and {b} now? {INTEGER}", str(r), "integer",
                          "\n".join(lines + [line]), "two walkers, distance")
        h = heading(dx, dy)
        return Puzzle(q + f"In which direction is {a} from {b}? Answer with just the direction (e.g. North, South-West).",
                      h, "word", "\n".join(lines + [f"{a} is {h} of {b}."]), "two walkers, direction")
    if kind == "degrees":
        eight = ("North", "North-East", "East", "South-East", "South", "South-West", "West", "North-West")
        d = rng.randrange(8)
        text = [f"{a} faces {eight[d]}."]
        lines = ["Each 45 degrees is one step in the order North, North-East, East, South-East, South, South-West, West, "
                 "North-West (clockwise).", f"Start: {eight[d]}."]
        for _ in range(rng.randint(6, 9)):
            deg, way = rng.choice((45, 90, 135, 180, 225, 270)), rng.choice(("clockwise", "anticlockwise"))
            d = (d + (1 if way == "clockwise" else -1) * deg // 45) % 8
            text.append(f"{a} turns {deg} degrees {way}.")
            lines.append(f"{deg} {way} = {deg // 45} steps: {eight[d]}.")
        q = " ".join(text) + f" Which way does {a} face at the end? Answer with just the direction (e.g. North, South-West)."
        return Puzzle(q, eight[d], "word", "\n".join(lines), "degrees")
    text, steps, (x, y), face = walk(rng, a, rng.randint(8, 12))
    q, lines = f"{a} sets out from {place}. {text} ", [RULE, *steps]
    if kind == "facing":
        if (x, y) == (0, 0):
            raise Redraw
        if rng.random() < 0.4:
            return Puzzle(q + f"Which direction is {a} facing at the end? Answer with just the direction.", face, "word",
                          "\n".join(lines + [f"The last step faces {face}."]), "facing")
        h = heading(x, y)
        return Puzzle(q + f"In which direction is {a} from the starting point? Answer with just the direction "
                      "(e.g. North, South-West).", h, "word",
                      "\n".join(lines + [f"({x}, {y}) is {h} of the start."]), "one walker, direction")
    r, line = distance(x, y)
    return Puzzle(q + f"What is the shortest distance (in km) from {a} to the starting point? {INTEGER}", str(r), "integer",
                  "\n".join(lines + [line]), "one walker, distance")
