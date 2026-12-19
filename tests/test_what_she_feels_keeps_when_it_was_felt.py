"""What she feels about a thing keeps when it was first and last felt (core/affect/feelings_about.py), so a part of her
that may not read some time can tell whether any of it is from then; and it is kept across her restarts with those
times (core/self/what_came_before.py)."""
from __future__ import annotations

from core.affect import feelings_about
from core.affect.feelings_about import FeelingsAbout, Profile
from core.self import what_came_before

FELT = {"joy": 0.5, "fear": 0.1}


def test_a_thing_keeps_when_it_was_first_and_last_felt():
    ledger = FeelingsAbout()
    for at in (10.0, 20.0, 30.0):
        ledger.attach(["topic:tides"], FELT, 0.3, 0.4, at=at)
    profile = ledger.profile("topic:tides")
    assert (profile.first_at, profile.last_at, profile.seen) == (10.0, 30.0, 3)


def test_a_thing_felt_before_times_were_kept_does_not_take_a_first_time_now():
    old = Profile(feelings=dict(FELT), seen=4)
    old.settle(FELT, 50.0)
    assert (old.first_at, old.last_at, old.seen) == (0.0, 50.0, 5)


def test_the_times_are_kept_across_her_restarts():
    ledger = FeelingsAbout()
    ledger.attach(["self"], FELT, 0.3, 0.4, at=7.0)
    ledger.attach(["self"], FELT, 0.3, 0.4, at=9.0)
    back = what_came_before._decode(what_came_before._encode(ledger))
    assert (back.profile("self").first_at, back.profile("self").last_at) == (7.0, 9.0)


def test_a_ledger_kept_before_the_times_were_comes_back_without_them():
    ledger = FeelingsAbout()
    ledger.attach(["self"], FELT, 0.3, 0.4, at=7.0)
    record = what_came_before._encode(ledger)
    for kept in record["fields"]["_objects"].values():
        del kept["fields"]["first_at"], kept["fields"]["last_at"]
    back = what_came_before._decode(record)
    assert (back.profile("self").first_at, back.profile("self").last_at, back.profile("self").seen) == (0.0, 0.0, 1)


def test_the_ledger_in_use_is_kept_across_her_stages():
    assert what_came_before._KEPT.get(feelings_about.__name__) == "_LEDGER"
