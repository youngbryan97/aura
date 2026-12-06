"""Unknowns held apart around what joins them (core/cognition/held_apart.py) give every answer what could still be gives
when it holds every way at once (core/cognition/what_could_still_be.py, unbounded): on random unknowns, observations and
sets of values that cannot be, including ones spanning groups and whole ways."""
from __future__ import annotations

import random

import pytest

from core.cognition.held_apart import HeldApart
from core.cognition.what_could_still_be import WhatCouldStillBe


def _problem(rng: random.Random):
    unknowns = {"a": ("p", "q", "r"), "b": ("yes", "no")}
    apart = []
    for g in range(rng.randint(1, 3)):
        unknowns[f"x{g}"] = tuple(range(rng.randint(1, 3)))
        unknowns[f"y{g}"] = ("one", "two", "three")[: rng.randint(2, 3)]
        apart.append((f"x{g}", f"y{g}"))
    return unknowns, apart


def _step(rng: random.Random, unknowns, apart, both):
    shared = ["a", "b"]
    kind = rng.random()
    if kind < 0.55:
        group = list(rng.choice(apart)) if rng.random() < 0.7 else []
        reads = rng.sample(shared + group, rng.randint(1, min(3, len(shared + group))))
        table = {}

        def likelihood(*values, reads=tuple(reads), table=table):
            if values not in table:
                table[values] = 0.0 if rng.random() < 0.15 else rng.random() + 0.01
            return table[values]

        for held in both:
            held.observe(reads, likelihood, f"saw {reads}")
    else:
        names = list(unknowns)
        if kind < 0.8:
            names = shared + list(rng.choice(apart))
        box = {n: rng.sample(unknowns[n], rng.randint(1, len(unknowns[n]))) for n in rng.sample(names, rng.randint(1, len(names)))}
        if kind > 0.92:
            box = {n: [rng.choice(unknowns[n])] for n in unknowns}
        for held in both:
            held.exclude_products([(box, f"cannot be {box}")])


@pytest.mark.parametrize("seed", range(60))
def test_held_apart_answers_as_every_way_held_at_once(seed):
    rng = random.Random(seed)
    unknowns, apart = _problem(rng)
    whole, held = WhatCouldStillBe.of(unknowns), HeldApart.of(unknowns, apart)
    for _ in range(rng.randint(1, 8)):
        _step(rng, unknowns, apart, (whole, held))
        assert held.ways() == whole.ways()
        for name in unknowns:
            assert held.could_be(name) == whole.could_be(name), name
            want, got = whole.spread(name), held.spread(name)
            assert set(got) == set(want), name
            assert all(abs(got[v] - want[v]) < 1e-9 for v in want), (name, want, got)
        values = {n: rng.choice(unknowns[n]) for n in rng.sample(list(unknowns), rng.randint(1, len(unknowns)))}
        assert abs(held.chance_of(values) - whole.chance_of(values)) < 1e-9


def test_an_observation_joining_two_groups_is_refused_and_a_whole_way_can_be_ruled_out():
    held = HeldApart.of({"m": (1, 2), "x0": ("u", "v"), "x1": ("u", "v")}, [("x0",), ("x1",)])
    with pytest.raises(ValueError):
        held.observe(["x0", "x1"], lambda a, b: 1.0)
    held.exclude_products([({"m": (1,), "x0": ("u",), "x1": ("v",)}, "tried and could not be begun")])
    assert held.ways() == 7 and held.why_not_these({"m": 1, "x0": "u", "x1": "v"}) == ["tried and could not be begun"]
    assert abs(held.chance_of({"m": 1, "x0": "u", "x1": "v"})) < 1e-12


def test_seven_groups_are_held_in_little_and_exactly():
    unknowns = {"moves": tuple(range(7)), "jumps": ("yes", "no")}
    for i in range(7):
        unknowns |= {f"is{i}": ("a thing", "a place"), f"role{i}": tuple(range(4)), f"motion{i}": tuple(range(11))}
    held = HeldApart.of(unknowns, [(f"is{i}", f"role{i}", f"motion{i}") for i in range(7)])
    for i in range(7):
        held.observe([f"role{i}"], lambda r, i=i: 0.9 if r == i % 4 else 0.1)
        held.exclude_products([({f"role{i}": (2,), "jumps": ("no",)}, "landing needs a jump")])
    assert held.written() == 14 + 7 * 14 * 88 and held.exact()
    assert held.most_likely("role3") == 3 and held.spread("jumps")["yes"] > 0.5


def test_equal_survivors_keep_equal_shares_after_unequal_peak_exclusion():
    held = HeldApart.of({"answer": (0, 1), "x": ("peak", "rest"), "y": (0, 1)}, [("x",), ("y",)])
    held.observe(["answer", "x"], lambda answer, x: 1.0 if answer == 0 and x == "peak" else 1e-20)
    held.observe(["y"], lambda y: 1.0 if y == 0 else 0.0)
    assert held.exclude_products([({"x": ("peak",), "y": (0,)}, "ruled out both peaks")]) == 2

    assert held.exact() and held.ways() == 2
    assert held.could_be("answer") == {0, 1}
    assert held.spread("answer") == {0: 0.5, 1: 0.5}
    assert held.chance_of({"answer": 0, "x": "rest"}) == pytest.approx(0.5)
    assert held.chance_of({"answer": 0, "x": "peak"}) == 0.0


def test_all_surviving_weights_can_be_too_small_to_exponentiate_before_normalizing():
    held = HeldApart.of({"answer": (0, 1), "x": ("peak", "rest"), "y": (0, 1)}, [("x",), ("y",)])
    for _ in range(2):
        held.observe(["x"], lambda x: 1.0 if x == "peak" else 1e-230)
    held.exclude_products([
        ({"x": ("peak",), "y": (0,)}, "first peak is ruled out"),
        ({"x": ("peak",), "y": (1,)}, "second peak is ruled out"),
    ])

    assert held.exact() and held.ways() == 4
    assert held.could_be("x") == {"rest"}
    assert held.spread("x") == {"rest": 1.0}
    assert held.spread("answer") == {0: 0.5, 1: 0.5}
    assert held.chance_of({"answer": 0, "x": "rest", "y": 1}) == pytest.approx(0.25)
    assert held.chance_of({"x": "peak"}) == 0.0


def test_invalid_likelihood_does_not_erase_support():
    held = HeldApart.of({"x": (0, 1)}, [("x",)])
    with pytest.raises(ValueError, match="finite"):
        held.observe(["x"], lambda _: float("inf"))

    assert held.observed == 0 and held.ways() == 2
    assert held.spread("x") == {0: 0.5, 1: 0.5}
