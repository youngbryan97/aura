"""Does she solve a part that repeats once, and only where it really repeats?

usage: python tools/check_repeated_parts.py SEED GAMES OUT.json

Each game is a sum of parts. A part is two or three choices, taken in turn by somebody who wants the total high or low, and a random rule for
what it pays. Some parts are given again under new names. Some are given again with one thing changed: a number in the rule, who chooses, or
what may be chosen. The turns of different parts are mixed together. A second solver, below, shares no code with hers: it tries every
sequence of choices with plain Python. Her value must equal its value, and her plan, played against every reply, must reach that value.
"""

from __future__ import annotations

import json
import random
import sys
import time
from functools import reduce
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.cognition.factored_floor_game import FloorDecision, solve_factored_floor_game
from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.the_floor_she_stands_on import BELOW, IF, MINUS, PLUS, SAME, TIMES, N, V

HERS = {"+": PLUS, "-": MINUS, "*": TIMES, "<": BELOW, "=": SAME}
PLAIN = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "<": lambda a, b: int(a < b),
    "=": lambda a, b: int(a == b),
}


def rule(rng, axes, depth):
    if depth == 0:
        return ("v", rng.randrange(axes)) if rng.random() < 0.65 else ("n", rng.randint(-4, 5))
    if rng.random() < 0.2:
        return (
            "if",
            (rng.choice("<="), rule(rng, axes, 0), rule(rng, axes, 0)),
            rule(rng, axes, depth - 1),
            rule(rng, axes, depth - 1),
        )
    return (rng.choice("++-**<="), rule(rng, axes, depth - 1), rule(rng, axes, depth - 1))


def hers(t, names):
    if t[0] == "v":
        return V(names[t[1]])
    if t[0] == "n":
        return N(t[1])
    if t[0] == "if":
        return IF(*(hers(x, names) for x in t[1:]))
    return HERS[t[0]](hers(t[1], names), hers(t[2], names))


def plain(t, at):
    if t[0] == "v":
        return at[t[1]]
    if t[0] == "n":
        return t[1]
    if t[0] == "if":
        return plain(t[2] if plain(t[1], at) else t[3], at)
    return PLAIN[t[0]](plain(t[1], at), plain(t[2], at))


def reads(t):
    return (
        {t[1]} if t[0] == "v" else set() if t[0] == "n" else set().union(*(reads(x) for x in t[1:]))
    )


def numbers(t, path=()):
    if t[0] == "n":
        yield path
    elif t[0] != "v":
        for i, x in enumerate(t[1:], 1):
            yield from numbers(x, path + (i,))


def put(t, path, value):
    if not path:
        return ("n", value)
    return t[: path[0]] + (put(t[path[0]], path[1:], value),) + t[path[0] + 1 :]


def part(rng):
    while True:
        axes = rng.choice((2, 2, 3))
        t = rule(rng, axes, rng.choice((2, 3)))
        if reads(t) == set(range(axes)):
            return {
                "rule": t,
                "who": tuple(rng.choice(("max", "min")) for _ in range(axes)),
                "may": tuple(
                    tuple(sorted(rng.sample(range(-2, 5), rng.choice((2, 3))))) for _ in range(axes)
                ),
            }


def nearly(rng, p):
    """The same part with one thing changed."""
    kind = rng.choice(("number", "who", "may"))
    at = rng.randrange(len(p["who"]))
    q = dict(p)
    places = list(numbers(p["rule"]))
    if kind == "number" and places:
        where = rng.choice(places)
        old = p["rule"]
        for i in where:
            old = old[i]
        q["rule"] = put(p["rule"], where, old[1] + rng.choice((-1, 1)))
    elif kind == "may":
        new = tuple(x + 1 for x in p["may"][at])
        q["may"] = p["may"][:at] + (new,) + p["may"][at + 1 :]
    else:
        kind = "who"
        q["who"] = p["who"][:at] + ("min" if p["who"][at] == "max" else "max",) + p["who"][at + 1 :]
    return q, kind


def play(turns, total, follow=None, side=None):
    """The value when everybody chooses best. With `follow`, the turns of `side` are played by her plan."""

    def go(i, at):
        if i == len(turns):
            return total(at)
        name, who, may = turns[i]
        if follow and who == side:
            return go(i + 1, {**at, name: follow[name].action(at)})
        return (max if who == "max" else min)(go(i + 1, {**at, name: x}) for x in may)

    return go(0, {})


def follows(turns, total, plan, want):
    """A plan with no move for a position it can reach is a wrong plan."""
    try:
        return all(play(turns, total, plan, side) == want for side in ("max", "min"))
    except KeyError:
        return False


def main():
    seed, games, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = random.Random(seed)
    began = time.time()
    hersecs = 0.0
    tally = {
        "seed": seed,
        "games": 0,
        "value_right": 0,
        "plan_right": 0,
        "unresolved": 0,
        "games_with_a_repeat": 0,
        "exact_repeats": 0,
        "reused": 0,
        "near_copies": {"number": 0, "who": 0, "may": 0},
        "near_copies_that_change_the_value": 0,
        "games_reusing_more_than_repeat": 0,
        "wrong": [],
    }
    for g in range(games):
        first = part(rng)
        parts = [first]
        repeats = 0
        while sum(len(p["who"]) for p in parts) < 6:
            roll = rng.random()
            if roll < 0.45:
                parts.append(first)
                repeats += 1
            elif roll < 0.85:
                other, kind = nearly(rng, first)
                parts.append(other)
                tally["near_copies"][kind] += 1
                tally["near_copies_that_change_the_value"] += value_of(other) != value_of(first)
            else:
                parts.append(part(rng))
        names, queues = [], []
        labels = rng.sample([a + b for a in "bcdfghjklmnprstvwz" for b in "aeiou"], 40)
        for p in parts:
            mine = [labels.pop() for _ in p["who"]]
            names.append(mine)
            queues.append(list(zip(mine, p["who"], p["may"], strict=True)))
        turns = []
        while any(queues):
            turns.append(rng.choice([q for q in queues if q]).pop(0))
        asked = tuple(zip(parts, names, strict=True))

        def total(at, asked=asked):
            return sum(plain(p["rule"], [at[n] for n in mine]) for p, mine in asked)

        scope = tuple(t[0] for t in turns)
        payoff = OpenFloorProgram.from_expression(
            reduce(PLUS, [hers(p["rule"], mine) for p, mine in zip(parts, names, strict=True)]),
            scope,
        )
        t0 = time.perf_counter()
        got = solve_factored_floor_game([FloorDecision(*t) for t in turns], payoff)
        hersecs += time.perf_counter() - t0
        want = play(turns, total)
        tally["games"] += 1
        tally["exact_repeats"] += repeats
        tally["games_with_a_repeat"] += bool(repeats)
        if got.unresolved is not None:
            tally["unresolved"] += 1
            continue
        plan = {r.variable: r for r in got.policy}
        right = got.value == want
        good = follows(turns, total, plan, want)
        tally["value_right"] += right
        tally["plan_right"] += good
        tally["reused"] += got.component_reuses
        same = len(parts) - len({(repr(p["rule"]), p["who"], p["may"]) for p in parts})
        tally["games_reusing_more_than_repeat"] += got.component_reuses > same
        if not (right and good):
            tally["wrong"].append([g, got.value, want])
    tally |= {"her_seconds": round(hersecs, 2), "all_seconds": round(time.time() - began, 1)}
    json.dump(tally, open(out, "w"), indent=1)
    print(json.dumps(tally))


def value_of(p):
    turns = [(i, w, m) for i, (w, m) in enumerate(zip(p["who"], p["may"], strict=True))]
    return play(turns, lambda at: plain(p["rule"], at))


if __name__ == "__main__":
    main()
