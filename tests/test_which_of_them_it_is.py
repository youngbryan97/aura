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
        seen.append((temperature, did, 2))
    held = which_it_is(modes, seen, alike=0.85)
    assert held.most_likely(THE_PARTY) == "away" and held.chance(THE_PARTY, "away") > 0.9
    # Weighed, not ruled out: a noisy answer lowers a mode and does not kill it.
    assert held.could_be(THE_PARTY) == {"cosy", "away", "frost"}


def test_an_answer_no_candidate_foretold_says_nothing_of_which_it_is() -> None:
    modes = {name: _mode(name) for name in ("cosy", "away")}
    held = which_it_is(modes, [(18.0, "rang a bell", 3)], alike=0.9)
    assert held.chance(THE_PARTY, "cosy") == pytest.approx(0.5)
    with pytest.raises(ValueError):
        which_it_is(modes, [], alike=1.0)
