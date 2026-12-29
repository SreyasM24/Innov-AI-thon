from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction as F
from math import lcm

from .common import DAYS, INTEGER, TWO_DP, Puzzle, Redraw, exact, listing, names, num

MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December")


def answer(q, x, lines, variant, whole=False):
    x = F(x)
    if whole and x.denominator != 1:
        raise Redraw
    return Puzzle(f"{q} {INTEGER if whole else TWO_DP}", num(x), "integer" if whole else "decimal", "\n".join(lines), variant)


def need(*ok):
    if not all(ok):
        raise Redraw


def rs(x):
    return f"₹{num(x)}"


def shop(rng):
    a, n, cost, up, off = names(rng, 1)[0], rng.randint(3, 12) * 10, rng.randint(4, 60) * 10, rng.choice((20, 25, 30, 40, 50, 60)), rng.choice((5, 10, 15, 20, 25, 30))
    k, extra = rng.randrange(10, n, 5), rng.choice((0, 200, 300, 450, 500))
    spent, mark = F(n * cost + extra), F(cost * (100 + up), 100)
    low = mark * (100 - off) / 100
    p1, p2 = mark * k, low * (n - k)
    gain = p1 + p2 - spent
    need(exact(mark), exact(low), gain != 0)
    q = (f"{a} buys {n} shirts at ₹{cost} each" + (f" and spends ₹{extra} on delivery" if extra else "") +
         f". The marked price is {up}% above the buying price. {k} shirts sell at the marked price. The other shirts sell at "
         f"{off}% off the marked price. ")
    lines = [f"Spent: {n} x {cost} = {n * cost}" + (f"; {n * cost} + {extra} = {num(spent)}" if extra else "") + ".",
             f"Marked price: {cost} x {num(F(100 + up, 100))} = {num(mark)}. Reduced price: {num(mark)} x {num(F(100 - off, 100))} = {num(low)}.",
             f"Money in: {k} x {num(mark)} = {num(p1)}; {n - k} x {num(low)} = {num(p2)}; {num(p1)} + {num(p2)} = {num(p1 + p2)}.",
             f"Profit: {num(p1 + p2)} - {num(spent)} = {num(gain)}."]
    if rng.random() < .5:
        return answer(q + f"What is {a}'s total profit in rupees (negative for a loss)?", gain, lines, "shop")
    pc = gain / spent * 100
    lines.append(f"Profit percent: {num(gain)} / {num(spent)} x 100 = {num(pc)}.")
    return answer(q + "What is the profit as a percentage of all the money spent (negative for a loss)?", pc, lines, "shop")


def interest(rng):
    a, p, r, y = names(rng, 1)[0], rng.randint(5, 80) * 1000, rng.choice((4, 5, 6, 8, 10, 12, 15, 20)), rng.choice((2, 2, 3))
    r2, y2, move = rng.choice((4, 5, 6, 7, 8, 9, 10)), rng.randint(2, 4), rng.randint(1, 8) * 500 * rng.choice((1, -1))
    lines, v = [], F(p)
    for i in range(y):
        w = v * (100 + r) / 100
        lines.append(f"Year {i + 1}: {num(v)} x {num(F(100 + r, 100))} = {num(w)}.")
        v = w
    need(exact(v))
    u = v + move
    si = u * r2 * y2 / 100
    need(exact(si))
    lines += [f"{'Add' if move > 0 else 'Take out'} {abs(move)}: {num(v)} {'+' if move > 0 else '-'} {abs(move)} = {num(u)}.",
              f"Simple interest: {num(u)} x {r2} x {y2} / 100 = {num(si)}.", f"Total: {num(u)} + {num(si)} = {num(u + si)}."]
    q = (f"{a} puts ₹{p} in a bank for {y} years at {r}% a year, compounded every year. Then {a} "
         f"{'adds' if move > 0 else 'takes out'} ₹{abs(move)}, and the whole balance earns {r2}% a year simple interest for {y2} "
         "more years. ")
    if rng.random() < .3:
        lines.append(f"All interest: {num(u + si)} - {p} {'-' if move > 0 else '+'} {abs(move)} = {num(u + si - p - move)}.")
        return answer(q + "How much interest in rupees is earned in all?", u + si - p - move, lines, "interest")
    return answer(q + "How much money is there at the end, in rupees?", u + si, lines, "interest")


def work(rng):
    a, b, c = names(rng, 3)
    x, y, z = rng.sample((6, 8, 9, 10, 12, 15, 18, 20, 24, 30, 36, 40), 3)
    d1, d2, u = rng.randint(2, 5), rng.randint(2, 4), lcm(x, y, z)
    ra, rb, rc = u // x, u // y, u // z
    w1, w2 = d1 * (ra + rb), d2 * (rb + rc)
    left = u - w1 - w2
    need(left > 0, u <= 720)
    lines = [f"Let the job be {u} units. Per day: {a} {u} / {x} = {ra}, {b} {u} / {y} = {rb}, {c} {u} / {z} = {rc}.",
             f"First {d1} days, {a} and {b}: {ra} + {rb} = {ra + rb}; {d1} x {ra + rb} = {w1}.",
             f"Next {d2} days, {b} and {c}: {rb} + {rc} = {rb + rc}; {d2} x {rb + rc} = {w2}.",
             f"Left: {u} - {w1} - {w2} = {left}.", f"{c} alone: {left} / {rc} = {num(F(left, rc))} days."]
    q = (f"Working alone, {a} paints a hall in {x} days, {b} in {y} days and {c} in {z} days. {a} and {b} begin together. "
         f"After {d1} days {a} stops and {c} takes the place. {d2} days later {b} stops too, and {c} completes the work. ")
    total = d1 + d2 + F(left, rc)
    if rng.random() < .3:
        return answer(q + f"For how many days does {c} work alone?", F(left, rc), lines, "work")
    lines.append(f"Total: {d1} + {d2} + {num(F(left, rc))} = {num(total)} days.")
    return answer(q + "How many days does the work take in all?", total, lines, "work")


def ages(rng):
    a, b, c = names(rng, 3)
    k, x, d, t, s = rng.randint(2, 5), rng.randint(4, 15), rng.randint(1, 12), rng.randint(2, 12), rng.randint(2, 15)
    total = k * x + x + x + d + 3 * t
    q = (f"{a} is {k} times as old as {b}. {c} is {d} years older than {b}. After {t} years their three ages will add up to "
         f"{total}. How old will {a} be after {s} years?")
    now = total - 3 * t
    return answer(q, k * x + s, [f"Sum of ages now: 3 x {t} = {3 * t}; {total} - {3 * t} = {now}.",
                                 f"Let {b} be x. Then {k}x + x + x + {d} = {now}.",
                                 f"{k + 2}x = {now} - {d} = {now - d}, so x = {now - d} / {k + 2} = {x}.",
                                 f"{a} now: {k} x {x} = {k * x}.", f"After {s} years: {k * x} + {s} = {k * x + s}."], "ages", True)


def average(rng):
    a, n, m, r, add = names(rng, 1)[0], rng.randint(5, 12), rng.randint(20, 70), rng.randint(20, 90), rng.randint(1, 2)
    out, new = rng.randint(15, 80), [rng.randint(20, 95) for _ in range(add)]
    s0 = n * m
    s1 = s0 - out + r
    s2, k = s1 + sum(new), n + add
    need(out != r)
    q = (f"The average of {n} test scores is {m}. One score of {out} was wrong and should be {r}. After the correction, "
         f"{'one more score' if add == 1 else 'two more scores'}, {listing(map(str, new))}, "
         f"{'is' if add == 1 else 'are'} added. What is the new average?")
    return answer(q, F(s2, k), [f"Old sum: {n} x {m} = {s0}.", f"Corrected sum: {s0} - {out} + {r} = {s1}.",
                                f"New sum: {s1} + {' + '.join(map(str, new))} = {s2}. Number of scores: {n} + {add} = {k}.",
                                f"Average: {s2} / {k} = {num(F(s2, k))}."], "average")


def journey(rng):
    a = names(rng, 1)[0]
    s = rng.sample((30, 40, 45, 50, 60, 75, 80, 90), 3)
    d = [v * rng.choice((1, 2, 3)) for v in s[:2]] + [s[2] * rng.choice((1, 2))]
    stop = rng.choice((15, 30, 45, 60))
    t = [x // v for x, v in zip(d, s)]
    total, hours = sum(d), sum(t) + F(stop, 60)
    q = (f"{a} drives {d[0]} km at {s[0]} km/h, then {d[1]} km at {s[1]} km/h, rests for {stop} minutes, and drives the last "
         f"{d[2]} km at {s[2]} km/h. ")
    lines = ["Times: " + "; ".join(f"{x} / {v} = {h}" for x, v, h in zip(d, s, t)) + " hours.",
             f"Rest: {stop} / 60 = {num(F(stop, 60))} hours.",
             f"Total time: {' + '.join(map(str, t))} + {num(F(stop, 60))} = {num(hours)} hours.",
             f"Total distance: {' + '.join(map(str, d))} = {total} km."]
    lines.append(f"Average speed: {total} / {num(hours)} = {num(total / hours)}.")
    return answer(q + "What is the average speed for the whole trip in km/h, with the rest included?", total / hours, lines, "journey")


def boat(rng):
    b, c, h = rng.randint(6, 25), rng.randint(1, 5), rng.randint(2, 6)
    down = (b + c) * h
    back = F(down, b - c)
    q = (f"A boat goes {down} km with the stream in {h} hours. The speed of the stream is {c} km/h. "
         "How many hours does the boat need to come back against the stream?")
    return answer(q, back, [f"Speed with the stream: {down} / {h} = {b + c}.", f"Speed in still water: {b + c} - {c} = {b}.",
                            f"Speed against the stream: {b} - {c} = {b - c}.", f"Time back: {down} / {b - c} = {num(back)} hours."], "boat")


def partners(rng):
    a, b, c = names(rng, 3)
    x, y, z = (rng.randint(2, 12) * 1000 for _ in range(3))
    m, k = rng.randint(2, 9), rng.randint(2, 9)
    sa, sb, sc = x * 12, y * (12 - m), z * (12 - k)
    unit = rng.randint(2, 20) * 5
    total = (sa + sb + sc) // 1000 * unit
    q = (f"{a} opens a shop with ₹{x}. {b} joins {m} months later with ₹{y}, and {c} joins {k} months after the start with ₹{z}. "
         f"The profit for the first year is ₹{total}, shared by money and time. What is {b}'s share in rupees?")
    A, B, C = sa // 1000, sb // 1000, sc // 1000
    return answer(q, B * unit, [f"Money x months, in thousands: {a} {x // 1000} x 12 = {A}; {b} {y // 1000} x {12 - m} = {B}; "
                                f"{c} {z // 1000} x {12 - k} = {C}.", f"Sum: {A} + {B} + {C} = {A + B + C}.",
                                f"One part: {total} / {A + B + C} = {unit}.", f"{b}: {B} x {unit} = {B * unit}."], "partners", True)


def mixture(rng):
    v, p, out, water = rng.randint(4, 20) * 10, rng.choice((10, 20, 25, 30, 40, 50, 60)), rng.randint(1, 3) * 10, rng.randint(1, 4) * 5
    milk = F(v * p, 100)
    m2 = milk - F(out * p, 100)
    need(v > out, exact(m2))
    end = v - out + water
    pc = m2 / end * 100
    q = (f"A can has {v} litres of juice drink with {p}% pure juice. {out} litres of the drink are taken out and {water} litres of "
         "water are put in. What percentage of the drink is pure juice now?")
    return answer(q, pc, [f"Pure juice at the start: {v} x {num(F(p, 100))} = {num(milk)}.",
                          f"Juice taken out: {out} x {num(F(p, 100))} = {num(F(out * p, 100))}. Left: {num(milk)} - {num(F(out * p, 100))} = {num(m2)}.",
                          f"Drink now: {v} - {out} + {water} = {end}.", f"Percent: {num(m2)} / {end} x 100 = {num(pc)}."], "mixture")


def chase(rng):
    overs, target = rng.choice((20, 50)), rng.randint(140, 340)
    o1, r1, o2 = rng.randint(3, 8), F(rng.randint(8, 24), 2), rng.randint(3, 8)
    s2 = rng.randint(15, 60)
    s1 = r1 * o1
    left, balls = target + 1 - s1 - s2, overs - o1 - o2
    need(s1.denominator == 1, left > 0, balls > 2, left / balls < 20)
    q = (f"A cricket team chases in a {overs}-over match. The other side made {target}, so {target + 1} runs are needed. The team "
         f"scores {num(r1)} runs an over for {o1} overs and then {s2} runs in the next {o2} overs. How many runs an over are "
         "needed from there to win?")
    return answer(q, left / balls, [f"First part: {o1} x {num(r1)} = {num(s1)}.", f"Score: {num(s1)} + {s2} = {num(s1 + s2)}.",
                                    f"Runs left: {target + 1} - {num(s1 + s2)} = {num(left)}.",
                                    f"Overs left: {overs} - {o1} - {o2} = {balls}.", f"Rate: {num(left)} / {balls} = {num(left / balls)}."], "chase")


ARITH = (shop, interest, work, ages, average, journey, boat, partners, mixture, chase)


def hhmm(m):
    return f"{m // 60 % 24:02d}:{m % 60:02d}"


def clock(name, q, minutes, lines):
    return Puzzle(f"{q} Answer in 24-hour HH:MM format.", hhmm(minutes), "time", "\n".join(lines), name)


def shifted(start, add):
    h, m = divmod(add, 60)
    return f"{hhmm(start)} + {h} h {m} min = {hhmm(start + add)}"


def angle_later(rng):
    a, s, add = names(rng, 1)[0], rng.randint(60, 700), rng.randint(70, 420)
    t = (s + add) % 720
    h, m = t // 60, t % 60
    twelve = lambda v: f"{(v // 60 - 1) % 12 + 1}:{v % 60:02d}"
    raw = abs(F(60 * h - 11 * m, 2))
    small = min(raw, 360 - raw)
    big = rng.random() < .25
    ans = 360 - small if big else small
    need(small > 0)
    lines = [f"{twelve(s)} plus {add // 60} h {add % 60} min is {twelve(s + add)}.",
             f"Hour hand: 30 x {h} + {m} / 2 = {num(30 * h + F(m, 2))}. Minute hand: 6 x {m} = {6 * m}.",
             f"Gap: {num(raw)}."]
    lines.append(f"The {'larger' if big else 'smaller'} angle is {num(ans)}." if ans == raw else
                 f"The {'larger' if big else 'smaller'} angle is 360 - {num(raw)} = {num(ans)}.")
    q = (f"The clock on {a}'s desk shows {twelve(s)}. After {add // 60} hours and {add % 60} minutes {a} looks at it again. "
         f"What is the {'larger' if big else 'smaller'} angle in degrees between its two hands at that moment?")
    return answer(q, ans, lines, "angle later")


def two_rates(rng):
    a, s = names(rng, 1)[0], rng.randint(4, 11) * 60 + rng.choice((0, 15, 30, 45))
    (h1, h2), (g1, g2) = (rng.randint(2, 6), rng.randint(2, 5)), (rng.choice([x for x in range(-10, 11) if x]), rng.choice((0, 0, *range(-9, 10))))
    say = lambda g: f"gains {g} minutes" if g > 0 else f"loses {-g} minutes" if g else "keeps exact time"
    err = g1 * h1 + g2 * h2
    real = s + (h1 + h2) * 60
    lines = [f"First {h1} hours: {h1} x {g1} = {g1 * h1} minutes.", f"Next {h2} hours: {h2} x {g2} = {g2 * h2} minutes.",
             f"Error: {g1 * h1} + ({g2 * h2}) = {err} minutes.", f"True time: {shifted(s, (h1 + h2) * 60)}.",
             f"Clock: {hhmm(real)} {'+' if err >= 0 else '-'} {abs(err)} min = {hhmm(real + err)}."]
    per = lambda g: " every hour" if g else ""
    q = (f"{a} sets a clock to the right time at {hhmm(s)}. For {h1} hours it {say(g1)}{per(g1)}. For the {h2} hours after that it "
         f"{say(g2)}{per(g2)}. What time does the clock show at the end of these {h1 + h2} hours?")
    return clock("two rates", q, real + err, lines)


def true_time(rng):
    s, g, h = rng.randint(5, 10) * 60, rng.choice((2, 3, 4, 5, 6, 10, 12, -2, -3, -4, -5, -6, -10, -12)), rng.randint(2, 9)
    shown = h * (60 + g)
    q = (f"A clock {'gains' if g > 0 else 'loses'} {abs(g)} minutes in every true hour. It was right at {hhmm(s)}. Now it shows "
         f"{hhmm(s + shown)} on the same day. What is the true time now?")
    need(s + shown < 1440)
    return clock("true time", q, s + h * 60, [f"The clock moved {hhmm(s)} to {hhmm(s + shown)} = {shown} minutes.",
                                              f"In one true hour it moves 60 {'+' if g > 0 else '-'} {abs(g)} = {60 + g} minutes.",
                                              f"True hours: {shown} / {60 + g} = {h}.", f"True time: {shifted(s, h * 60)}."])


def drift(rng):
    f, l = rng.randint(1, 8), rng.randint(1, 8)
    h, s = rng.randint(3, 15), rng.randint(5, 9) * 60
    q = (f"Two clocks are set right at {hhmm(s)}. One gains {f} minutes an hour and the other loses {l} minutes an hour. "
         f"How many hours later do they differ by {(f + l) * h} minutes?")
    return answer(q, h, [f"The gap grows by {f} + {l} = {f + l} minutes an hour.", f"Hours: {(f + l) * h} / {f + l} = {h}."], "drift", True)


def nth_day(rng):
    a, known, wd, days = names(rng, 1)[0], rng.randint(1, 28), rng.randrange(7), rng.choice((28, 30, 31))
    want, nth, then, k = rng.randrange(7), rng.randint(1, 3), rng.randrange(7), rng.randint(1, 2)
    first = (wd - (known - 1)) % 7
    d1 = (want - first) % 7 + 1
    dn = d1 + 7 * (nth - 1)
    step = (then - want) % 7 or 7
    end = dn + step + 7 * (k - 1)
    need(end <= days)
    word = ("first", "second", "third")
    back = (known - 1) % 7
    lines = [f"Day 1 is {known} - 1 = {known - 1} days before day {known}. {known - 1} is {(known - 1) // 7} weeks and {back} days.",
             f"{DAYS[wd]} minus {back} days is {DAYS[first]}, so day 1 is a {DAYS[first]}.",
             f"First {DAYS[want]}: day 1 plus {(want - first) % 7} is day {d1}.",
             f"The {word[nth - 1]} {DAYS[want]}: {d1} + 7 x {nth - 1} = {dn}.",
             f"The next {DAYS[then]} is {step} days later: {dn} + {step} = {dn + step}."]
    if k == 2:
        lines.append(f"The second one: {dn + step} + 7 = {end}.")
    q = (f"In a month with {days} days, day {known} is a {DAYS[wd]}. {a} marks the {word[nth - 1]} {DAYS[want]} of the month. The "
         f"party is on the {word[k - 1]} {DAYS[then]} after the marked day. What is the date of the party? Give the day number.")
    return answer(q, end, lines, "nth day", True)


def far_day(rng):
    a, start = names(rng, 1)[0], date(rng.randint(1990, 2040), rng.randint(1, 12), rng.randint(1, 28))
    n, more = rng.randint(20, 170), rng.randint(2, 40)
    end, left, m, y, parts = start + timedelta(n), n, start.month, start.year, []
    size = lambda m, y: ((date(y + m // 12, m % 12 + 1, 1)) - date(y, m, 1)).days
    room = size(m, y) - start.day
    lines = []
    if n > room:
        left -= room
        lines.append(f"{MONTHS[m - 1]} has {size(m, y)} days: {size(m, y)} - {start.day} = {room} left. {n} - {room} = {left}.")
        m, y = m % 12 + 1, y + m // 12
        while left > size(m, y):
            lines.append(f"{MONTHS[m - 1]} has {size(m, y)}: {left} - {size(m, y)} = {left - size(m, y)}.")
            left -= size(m, y)
            m, y = m % 12 + 1, y + m // 12
        lines.append(f"So the date is {left} {MONTHS[m - 1]}.")
    else:
        lines.append(f"{start.day} + {n} = {start.day + n}, so the date is {start.day + n} {MONTHS[m - 1]}.")
    total = n + more
    last = DAYS[(start.weekday() + total) % 7]
    lines += [f"Days in all: {n} + {more} = {total}. {total} is {total // 7} weeks and {total % 7} days.",
              f"{DAYS[start.weekday()]} plus {total % 7} days is {last}."]
    base = f"{a} starts a course on {start.day} {MONTHS[start.month - 1]} {start.year}, a {DAYS[start.weekday()]}. "
    if rng.random() < .3:
        q = base + f"The test is {n} days after the start. What day of the month is the test on? Give the day number."
        return answer(q, end.day, lines[:-2], "date later", True)
    q = base + (f"The test is {n} days after the start, and the result comes {more} days after the test. On which day of the week "
                "does the result come? Answer with just the day of the week.")
    return Puzzle(q, last, "word", "\n".join(lines[-2:]), "day later")


def years(rng):
    y, m, d, k = rng.randint(1950, 2060), rng.randint(3, 12), rng.randint(1, 28), rng.randint(3, 15)
    s, e = date(y, m, d), date(y + k, m, d)
    leaps = [v for v in range(y + 1, y + k + 1) if v % 4 == 0 and (v % 100 or v % 400 == 0)]
    add = rng.randint(1, 25)
    odd = k + len(leaps) + add
    day = DAYS[(s.weekday() + odd) % 7]
    assert (e + timedelta(add)).weekday() == DAYS.index(day)
    q = (f"{d} {MONTHS[m - 1]} {y} is a {DAYS[s.weekday()]}. Which day of the week comes {add} days after {d} {MONTHS[m - 1]} "
         f"{y + k}? Use the Gregorian calendar. Answer with just the day of the week.")
    return Puzzle(q, day, "word", "\n".join([
        f"Years: {k}, one odd day each.",
        f"Leap days in between (29 February of {', '.join(map(str, leaps)) or 'no year'}): {len(leaps)}.",
        f"Odd days: {k} + {len(leaps)} + {add} = {odd}. {odd} is {odd // 7} weeks and {odd % 7} days.",
        f"{DAYS[s.weekday()]} plus {odd % 7} days is {day}."]), "years")


CALENDAR = (angle_later, two_rates, true_time, drift, nth_day, far_day, years)
