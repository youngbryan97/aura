"""Another party is read as one of several it could be, by how well each foretold what it did
(core/cognition/which_of_them_it_is.py). Bryan, 3 December 2026: "use these ideas everywhere we can"; here, a machine
in one of its modes, which is no game.
"""
from __future__ import annotations

import random

import pytest

from core.cognition.which_of_them_it_is import THE_PARTY, which_it_is

pytestmark = pytest.mark.unit


def _mode(name: str):
    """A heating controller in one of its modes: what it does at a temperature."""
    keep = {"cosy": 21, "away": 16, "frost": 8}[name]
    return lambda temperature: "heat" if temperature < keep else "rest"


def test_a_machine_is_read_as_the_mode_it_is_in_from_what_it_did_however_noisily() -> None:
    modes = {name: _mode(name) for name in ("cosy", "away", "frost")}
    rng = random.Random(4)
    truth = modes["away"]
    seen = []
    for _ in range(30):
        temperature = rng.uniform(5, 25)
        did = truth(temperature) if rng.random() < 0.85 else rng.choice(["heat", "rest"])
        seen.append((temperature, did))
    held = which_it_is(modes, seen, alike=0.85)
    assert held.most_likely(THE_PARTY) == "away" and held.chance(THE_PARTY, "away") > 0.9
    # Weighed, not ruled out: a noisy answer lowers a mode and does not kill it.
    assert held.could_be(THE_PARTY) == {"cosy", "away", "frost"}


def test_an_answer_no_candidate_foretold_says_nothing_of_which_it_is() -> None:
    modes = {name: _mode(name) for name in ("cosy", "away")}
    held = which_it_is(modes, [(18.0, "rang a bell")], alike=0.9)
    assert held.chance(THE_PARTY, "cosy") == pytest.approx(0.5)
    with pytest.raises(ValueError):
        which_it_is(modes, [], alike=1.0)


def test_a_candidate_asked_more_than_once_is_weighed_by_how_often_it_did_what_the_party_did() -> None:
    # Two programs that both mostly say "a"; only the second ever says "b", and the party says "b" a third of the time.
    candidates = {"steady": lambda _s: {"a": 3}, "wavering": lambda _s: {"a": 2, "b": 1}}
    seen = [(n, "b" if n % 3 == 0 else "a") for n in range(30)]
    held = which_it_is(candidates, seen, alike=0.84)
    assert held.most_likely(THE_PARTY) == "wavering" and held.chance(THE_PARTY, "wavering") > 0.9


def test_floor_policy_classes_predict_reply_shares_but_each_real_reply_counts_once():
    from core.cognition.floor_classes import OpenFloorProgram, classify_floor_program
    from core.cognition.the_floor_she_stands_on import BELOW, N, V

    domains = {"choice": (0, 1, 2), **{f"unused_{i}": (0, 1) for i in range(1040)}}
    program = OpenFloorProgram.from_expression(BELOW(V("choice"), N(1)), tuple(domains))
    complete = classify_floor_program(program, domains, max_cells=3)
    incomplete = classify_floor_program(program, domains, max_cells=2)
    seen = [(index, int(index % 3 == 0)) for index in range(30)]
    candidates = {"fixed": lambda _: 0, "mixture": lambda _: complete}
    held = which_it_is(candidates, seen, alike=0.84)
    assert held.observed == len(seen)
    assert held.chance(THE_PARTY, "mixture") > 0.9

    untestable = which_it_is({"fixed": lambda _: 0, "mixture": lambda _: incomplete}, seen, alike=0.84)
    assert untestable.observed == 0
    assert untestable.chance(THE_PARTY, "mixture") == pytest.approx(0.5)
