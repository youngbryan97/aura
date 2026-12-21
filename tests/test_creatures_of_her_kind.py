"""Variants of her that live, split, inherit and are selected, in a world that is not hers (core/organism/her_kind.py, F07).

The measure itself is tools/creatures_of_her_kind.py, over 24 worlds; here is what must hold for that measure to mean anything.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from core.agency import what_she_does_next as nexts
from core.agency.what_acts_are_worth import HERS, Temper, WhatActsAreWorth
from core.organism import her_kind
from core.organism.her_kind import Creature, Life, World, bred, drawn_wide, fares, lived
from tools.creatures_of_her_kind import _by_sign


@pytest.fixture(scope="module")
def lives() -> dict[str, Life]:
    return {"inherits": lived(1, days=400), "does not": lived(1, days=200, inherits=False)}


def test_she_learns_by_the_learner_they_learn_by():
    assert issubclass(nexts.WhatSheDoesNext, WhatActsAreWorth)
    assert (nexts.UNSURE, nexts.NOISE, nexts.KEEPS) == (HERS.unsure, HERS.noise, HERS.keeps)
    assert nexts.WhatSheDoesNext(Path("/nowhere/kept.json"), seed=1).temper is HERS


def test_a_creature_comes_to_choose_what_pays():
    world, one = World(3, changes=0.0, noise=0.1), Creature(HERS, np.random.default_rng(0))
    came = []
    for _ in range(300):
        world.turns()
        came.append(one.does(world, world.offered()))
    assert np.mean(came[-100:]) > np.mean(came[:30]) + 0.1


@pytest.mark.parametrize("chooses", [True, False])
def test_the_same_seed_is_the_same_life(chooses):
    first, again = (lived(1, days=70, chooses_its_food=chooses) for _ in range(2))
    assert first.alive == again.alive
    assert [one.temper for one in first.left] == [one.temper for one in again.left]


def test_a_child_has_its_parents_temper_and_none_of_what_it_learned(lives):
    assert lives["inherits"].resembles() > 0.8
    assert abs(lives["does not"].resembles()) < 0.3
    young = [one for one in lives["inherits"].left if one.parent is not None and one.days == 0]
    assert all(not one.learned._names for one in young)
    assert all(one.learned is not one.parent.learned for one in lives["inherits"].left if one.parent is not None)


def test_a_child_is_changed_a_little_and_stays_within_what_a_temper_may_be():
    rng = np.random.default_rng(2)
    of = drawn_wide(rng)
    children = np.array([her_kind._measured(bred(of, rng)) for _ in range(400)])
    assert (children >= her_kind._LEAST - 1e-9).all() and (children <= her_kind._MOST + 1e-9).all()
    assert len({tuple(row) for row in children}) == 400


def test_what_is_eaten_where_nobody_eats_by_their_own_choice_is_still_what_was_earned():
    """The population that is not selected is fed as much as it earned: only who eats it is changed."""
    came = np.array([0.5, -0.2, 0.9, 0.0])
    shared = came[np.random.default_rng([1, 5]).permutation(4)]
    assert sorted(shared) == sorted(came)
    source = Path(her_kind.__file__).read_text(encoding="utf-8")
    assert "came = came[rng.permutation(len(alive))]" in source


def test_selection_is_what_those_with_more_children_were_born_with():
    low, high = Temper(noise=0.1), Temper(noise=1.0)
    ended = []
    for temper, children in ((low, 0), (low, 0), (high, 2), (high, 2)):
        one = Creature(temper, np.random.default_rng(0))
        one.children = children
        ended.append(one)
    drawn = Life([], ended, [], [], 0.0).selection()
    assert drawn[1] == pytest.approx(np.log(10.0) / 2.0)
    assert np.allclose(np.delete(drawn, 1), 0.0)


def test_those_left_fare_better_than_the_founders_in_worlds_none_of_them_lived_in(lives):
    judged = range(9201, 9205)
    founders = np.mean([fares(temper, judged, days=150) for temper in lives["inherits"].founders[:16]])
    left = np.mean([fares(one.temper, judged, days=150) for one in lives["inherits"].left[:16]])
    assert left > founders


def test_how_likely_a_count_is_by_chance():
    assert _by_sign(24, 24) == pytest.approx(2.0 / 2**24)
    assert _by_sign(12, 24) == 1.0
    assert _by_sign(3, 24) == _by_sign(21, 24)


def test_nothing_of_theirs_reaches_her(lives):
    """They are made and end in memory: the module writes nothing, and holds no way to her record or to her chooser."""
    tree = ast.parse(Path(her_kind.__file__).read_text(encoding="utf-8"))
    taken = {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert taken & {"WhatSheDoesNext", "get_what_she_does_next", "HERS"} == set()
    called = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "") for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert called & {"open", "write_text", "write_bytes", "keep"} == set()
