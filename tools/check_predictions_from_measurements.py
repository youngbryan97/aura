#!/usr/bin/env python3
"""A rule nobody tells her, a few measurements of it in plain sentences, and one question. When she says she can't know yet and names a
measurement that would help, she is given that one and asked again.

The judge below does its own exact sums and imports nothing of Aura's. Run from a clean checkout with Python 3.12, numpy and pydantic.

    python tools/check_predictions_from_measurements.py [FIRST_SEED] [HOW_MANY] [other]

With "other" the rules are of shapes she has no solver for, such as the larger of two quantities. Those can fool her, and this counts how often.
"""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement
from math import prod
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("miles", "wait", "bags")
KINDS = ("weighted sum", "squares", "cubes", "ratio")
MOST_ASKED = 24
OTHER = {
    "the larger": lambda a, b, c, k, r: max(a, b) + c,
    "the smallest": lambda a, b, c, k, r: min(k * a, b) + c,
    "free up to a point": lambda a, b, c, k, r: k * a + max(0, b - r) + c,
    "steps of three": lambda a, b, c, k, r: k * (a // 3) + b + c,
    "how far apart": lambda a, b, c, k, r: abs(a - b) + k * c,
    "larger less smaller": lambda a, b, c, k, r: k * max(a, c) - min(b, c),
}


class OfAnotherShape:
    """A rule that bends or jumps, over whole numbers from 1 to 12."""

    def __init__(self, rng: random.Random, kind: str, width: int) -> None:
        self.kind, self.width, self.k, self.r = kind, width, rng.randint(2, 6), rng.randint(2, 9)

    def at(self, point: tuple[Fraction, ...]) -> Fraction:
        return Fraction(OTHER[self.kind](*point, *(Fraction(0) for _ in range(3 - self.width)), self.k, self.r))


def terms(width: int, degree: int) -> list[tuple[int, ...]]:
    return [term for order in range(degree + 1) for term in combinations_with_replacement(range(width), order)]


def features(point: tuple[Fraction, ...], degree: int) -> list[Fraction]:
    return [prod((point[i] for i in term), start=Fraction(1)) for term in terms(len(point), degree)]


class Hidden:
    """The rule the measurements come from."""

    def __init__(self, rng: random.Random, kind: str, width: int) -> None:
        self.kind, self.width = kind, width
        self.degree = {"weighted sum": 1, "squares": 2, "cubes": 3, "ratio": 1}[kind]
        while True:
            self.above = [Fraction(rng.randint(-9, 9), rng.choice((1, 1, 2, 4))) for _ in terms(width, self.degree)]
            top = [one for one, term in zip(self.above, terms(width, self.degree), strict=True) if len(term) == self.degree]
            if any(top):
                break
        self.below = [Fraction(rng.randint(1, 9)) for _ in range(width + 1)] if kind == "ratio" else None

    def at(self, point: tuple[Fraction, ...]) -> Fraction | None:
        above = sum(a * b for a, b in zip(self.above, features(point, self.degree), strict=True))
        if self.below is None:
            return above
        below = sum(a * b for a, b in zip(self.below, features(point, 1), strict=True))
        return above / below if below else None


def reduced(rows: list[list[Fraction]]) -> list[list[Fraction]]:
    """The rows brought to steps by exact elimination, without the empty ones."""
    rows, done = [list(row) for row in rows], []
    for column in range(len(rows[0]) if rows else 0):
        at = next((i for i, row in enumerate(rows) if row[column]), None)
        if at is None:
            continue
        lead = rows.pop(at)
        lead = [value / lead[column] for value in lead]
        rows = [[a - row[column] * b for a, b in zip(row, lead, strict=True)] for row in rows]
        done = [[a - row[column] * b for a, b in zip(row, lead, strict=True)] for row in done] + [lead]
    return done


def settled(rows: list[tuple[tuple[Fraction, ...], Fraction]], asked: tuple[Fraction, ...]) -> tuple[str, Fraction | None]:
    """What the measurements settle: the lowest degree that fits them all, and its value where every rule of that degree agrees."""
    for degree in (1, 2, 3):
        told = reduced([[*features(point, degree), value] for point, value in rows])
        if any(not any(row[:-1]) for row in told):
            continue
        rest = [*features(asked, degree), Fraction(0)]
        for row in told:
            lead = next(i for i, value in enumerate(row) if value)
            rest = [a - rest[lead] * b for a, b in zip(rest, row, strict=True)]
        return f"degree {degree}", None if any(rest[:-1]) else -rest[-1]
    return "none", None


def ratio_settles(rows: list[tuple[tuple[Fraction, ...], Fraction]], asked: tuple[Fraction, ...], value: Fraction) -> bool:
    """Whether every ratio of two weighted sums that fits the measurements gives ``value`` there."""
    told = reduced([[*features(point, 1), *(-found * one for one in features(point, 1))] for point, found in rows])
    rest = [*features(asked, 1), *(-value * one for one in features(asked, 1))]
    for row in told:
        lead = next(i for i, one in enumerate(row) if one)
        rest = [a - rest[lead] * b for a, b in zip(rest, row, strict=True)]
    return not any(rest)


def in_words(rows: list[tuple[tuple[Fraction, ...], Fraction]], asked: tuple[Fraction, ...]) -> str:
    def case(point: tuple[Fraction, ...]) -> str:
        return " and ".join(f"{name} is {value}" for name, value in zip(NAMES, point, strict=False))

    return " ".join(f"When {case(point)}, fare is {value}." for point, value in rows) + f" What is fare when {case(asked)}?"


def other_shapes(first: int, how_many: int) -> dict:
    """How often she calls a wrong value settled when the rule is of a shape she cannot try."""
    sys.path.insert(0, str(ROOT))
    from core.cognition.observation_prediction import predict_from_observations

    count: Counter[str] = Counter()
    for seed in range(first, first + how_many):
        rng = random.Random(seed)
        kind, width = list(OTHER)[seed % len(OTHER)], 2 + seed // len(OTHER) % 2
        rule, points = OfAnotherShape(rng, kind, width), []
        while len(points) < 4 + width:
            here = tuple(Fraction(rng.randint(1, 12)) for _ in range(width))
            if here not in points:
                points.append(here)
        asked = points.pop()
        rows, more = [(point, rule.at(point)) for point in points], 0
        while True:
            _asked, result, _why, proof = predict_from_observations({"text": in_words(rows, asked)})
            probe = proof.get("proposed_observation")
            if proof.get("status") == "proved" or not probe or more == MOST_ASKED or len(rows) >= 24:
                break
            named = dict(zip(probe["fields"], map(Fraction, probe["inputs"]), strict=True))
            here = tuple(named[name] for name in NAMES[:width])
            rows.append((here, rule.at(here)))
            more += 1
        came = "left open" if proof.get("status") != "proved" else "right" if Fraction(result) == rule.at(asked) else "wrong"
        count[came] += 1
        count[f"{kind}: {came}"] += 1
        count[f"{came}, {'at once' if not more else 'after asking'}"] += 1
    return {"laws": how_many, **dict(sorted(count.items()))}


def measure(first: int, how_many: int) -> dict:
    sys.path.insert(0, str(ROOT))
    from core.cognition.observation_prediction import predict_from_observations

    count: Counter[str] = Counter()
    asked_for: dict[str, list[int]] = {kind: [] for kind in KINDS}
    times, wrong = [], []
    for seed in range(first, first + how_many):
        rng = random.Random(seed)
        kind, width = KINDS[seed % 4], rng.choice((1, 1, 2, 2, 3))
        rule = Hidden(rng, kind, width)

        def point(rng: random.Random = rng, width: int = width) -> tuple[Fraction, ...]:
            return tuple(Fraction(rng.randint(1, 40), rng.choice((1, 1, 1, 2))) for _ in range(width))

        rows = []
        while len(rows) < 4:
            here = point()
            if here not in [one for one, _ in rows]:
                rows.append((here, rule.at(here)))
        asked = point()
        while asked in [one for one, _ in rows]:
            asked = point()
        truth, more = rule.at(asked), 0
        while True:
            began = time.perf_counter()
            _asked, result, _why, proof = predict_from_observations({"text": in_words(rows, asked)})
            times.append(time.perf_counter() - began)
            family, value = settled(rows, asked)
            if proof.get("status") == "proved":
                said = Fraction(result)
                # The judge has to find it settled too, by the same family, at the same value.
                agreed = ratio_settles(rows, asked, said) if proof.get("family") == "exact_affine_quotient" else value == said
                count[f"{kind}: settled"] += 1
                count[f"{kind}: the hidden rule's value"] += said == truth
                count["settled and the judge agrees"] += agreed
                if not agreed or said != truth:
                    wrong.append({"seed": seed, "kind": kind, "said": str(said), "truth": str(truth), "judge": [family, str(value)], "rows": len(rows)})
                asked_for[kind].append(more)
                break
            rivals = [Fraction(one["prediction"]) for one in proof.get("witnesses", ())]
            if proof.get("reason") == "ambiguous":
                count["called open"] += 1
                count["called open and two rules differ there"] += len(set(rivals)) == 2 and value is None
            probe = proof.get("proposed_observation")
            if not probe or more == MOST_ASKED or len(rows) >= 24:
                count[f"{kind}: left open"] += 1
                break
            named = dict(zip(probe["fields"], map(Fraction, probe["inputs"]), strict=True))
            here = tuple(named[name] for name in NAMES[:width])
            found = rule.at(here)
            if found is None or here in [one for one, _ in rows]:
                count[f"{kind}: left open"] += 1
                break
            rows.append((here, found))
            more += 1
    return {"laws": how_many, **dict(sorted(count.items())), "measurements_she_asked_for": {
        kind: {"middle": median(found), "most": max(found)} for kind, found in asked_for.items() if found},
        "questions": len(times), "ms": round(1000 * median(times), 2), "not_the_hidden_value": wrong[:20]}


def main() -> None:
    first, how_many = int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 40
    with tempfile.TemporaryDirectory() as directory:
        for name in [name for name in os.environ if name.startswith("AURA_")]:
            del os.environ[name]
        os.environ.update(AURA_STATE_ROOT=directory, AURA_PATHS__HOME_DIR=directory, AURA_LOG_DIR=directory, AURA_TEST_MODE="1",
                          OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        result = (other_shapes if sys.argv[3:] == ["other"] else measure)(first, how_many)
    print(json.dumps({"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                      "python": platform.python_version(), "seeds": [first, first + how_many - 1], **result}, indent=2))


if __name__ == "__main__":
    main()
