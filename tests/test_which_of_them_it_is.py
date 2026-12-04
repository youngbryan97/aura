"""Another party is read as one of several it could be, by how well each foretold what it did
(core/cognition/which_of_them_it_is.py). Bryan, 3 December 2026: "use these ideas everywhere we can"; here, a machine
in one of its modes, which is no game.
"""
from __future__ import annotations

import random

import pytest

from core.cognition.which_of_them_it_is import (
    THE_PARTY,
    ReplyRuns,
    calibrate_reply_sampling,
    what_it_would_do,
    which_it_is,
)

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
    assert what_it_would_do(held, candidates, None, alike=0.84, sampled_mix=0.75) == pytest.approx(
        what_it_would_do(held, candidates, None, alike=0.84)
    )
    assert held.chance(THE_PARTY, "mixture") > 0.9

    untestable = which_it_is({"fixed": lambda _: 0, "mixture": lambda _: incomplete}, seen, alike=0.84)
    assert untestable.observed == 0
    assert untestable.chance(THE_PARTY, "mixture") == pytest.approx(0.5)


def test_trial_calibration_uses_held_out_replies_and_preserves_unresolved_identity():
    mixed = ({"sampled": ReplyRuns({"a": 2, "b": 1})},)
    deterministic = ({"first": ReplyRuns({"a": 3}), "second": ReplyRuns({"b": 3})},)
    assert 0.0 < calibrate_reply_sampling(mixed) <= 1.0
    assert calibrate_reply_sampling(deterministic) == 0.0
    with pytest.raises(ValueError):
        calibrate_reply_sampling([{"one": ReplyRuns({"a": 1}), "another": ReplyRuns({"b": 1})}])
    with pytest.raises(TypeError):
        calibrate_reply_sampling([{"possible": {"a": 3, "b": 2}}])

    modes = {"cosy": lambda t: "heat" if t < 21 else "rest",
             "warm": lambda t: "heat" if t < 23 else "rest"}
    held = which_it_is(modes, [(12, "heat"), (18, "heat")], alike=0.9)
    assert held.observed == 0
    assert what_it_would_do(held, modes, 17, alike=0.9) == {"heat": 1.0}
    assert what_it_would_do(held, modes, 22, alike=0.9) == pytest.approx({"heat": 0.5, "rest": 0.5})
    assert what_it_would_do(held, {"cosy": modes["cosy"], "warm": lambda _: None}, 22, alike=0.9) == {}


def test_a_reply_counted_at_half_weighs_as_half_a_reply() -> None:
    """Measured 4 December 2026: one party's replies are not each a fresh look at which it is. Counted fully, 4 of the
    14 settings a recorded game's replies named at 0.9 or more were wrong; counted at 0.4 each, none of the 5 were."""
    modes = {name: _mode(name) for name in ("cosy", "away")}
    seen = [(18.0, "rest")] * 8
    half = which_it_is(modes, seen, alike=0.8, each_counts=0.5)
    fewer = which_it_is(modes, seen[:4], alike=0.8)
    assert half.chance(THE_PARTY, "away") == pytest.approx(fewer.chance(THE_PARTY, "away"))
    assert half.chance(THE_PARTY, "away") < which_it_is(modes, seen, alike=0.8).chance(THE_PARTY, "away")
    with pytest.raises(ValueError):
        which_it_is(modes, seen, alike=0.8, each_counts=0.0)
