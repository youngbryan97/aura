"""What an act came to is one outcome however often it is told, and is kept as long as it takes to judge a change by.

Until 29 November 2026 a telling somebody answered was weighed as two acts, the first worth what it is to have said it
and the second what it is to be answered, and was kept as having taken no time. And what each sort of act came to was
kept only among the last 400 choices of every sort, where a change to one sort is judged by as many as 400 of that sort.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.agency import what_she_does_next as nexts
from core.agency.what_she_does_next import REST, CameOf, Chosen, Option, WhatSheDoesNext

pytestmark = pytest.mark.unit


async def _does() -> CameOf:
    return CameOf()


def _option(kind: str, **how) -> Option:
    return Option(f"{kind}:{how.pop('of', 'x')}", kind, "something to do", known={"wanted": 0.5}, does=_does, **how)


def _chosen(at: float, kind: str) -> Chosen:
    return Chosen(at, f"{kind}:x", kind, "something to do", "", 0.1, 0.2, 0.3, features=_option(kind).features())


def _live(tmp_path: Path, name: str, *, known_at_once: bool, told: int = 1, after: int = 30) -> tuple[WhatSheDoesNext, Chosen]:
    """Forty acts, of which what came of the sixth is known at once, or is thought to be something else until the rest
    have been done and is then told, ``told`` times."""
    hers, pick, first = WhatSheDoesNext(tmp_path / f"{name}.json", seed=3), np.random.default_rng(1), None
    for at in range(after + 10):
        chosen = _chosen(float(at), f"kind {int(pick.integers(4))}")
        got = float(pick.random())
        if at == 5:
            first = chosen
            hers.learn(chosen, CameOf(got=1.0 if known_at_once else 0.5, worth=0.5 if known_at_once else None, seconds=99.0))
        else:
            hers.learn(chosen, CameOf(got=got, seconds=20.0))
    if not known_at_once:
        for _ in range(told):
            hers.learn(first, CameOf(got=1.0, worth=0.5))
    return hers, first


@pytest.mark.parametrize("told", [1, 4])
def test_what_is_known_later_leaves_her_knowing_what_she_would_had_it_been_known_at_the_time(tmp_path, told):
    once, _ = _live(tmp_path, "once", known_at_once=True)
    later, first = _live(tmp_path, "later", known_at_once=False, told=told)
    assert later._names == once._names and later._done == once._done == 40
    np.testing.assert_allclose(later._precision, once._precision, rtol=1e-12)
    np.testing.assert_allclose(later._pulled, once._pulled, rtol=1e-9)
    assert first.came["seconds"] == 99.0 and first.came["worth"] == 0.5, "how long it took is not lost"
    assert [(done.at, done.reward) for done in later.outcomes()] == [(done.at, done.reward) for done in once.outcomes()]


def test_it_is_so_across_a_restart_and_once_what_she_knows_has_been_taken_again(tmp_path):
    later, first = _live(tmp_path, "later", known_at_once=False, told=0)
    later._choices.append(first)
    later.keep()
    again = WhatSheDoesNext(tmp_path / "later.json")
    first = again.choices(1)[0]
    before = again._pulled.copy()
    assert again._weighed == 40 and first.weighed == 6
    again.learn(first, CameOf(got=1.0, worth=0.5))
    x, moved = again._vector(first.features, grow=False), again._pulled - before
    worth = CameOf(got=1.0, worth=0.5, seconds=99.0).reward(60.0) - CameOf(got=0.5, seconds=99.0).reward(60.0)
    np.testing.assert_allclose(moved, nexts.KEEPS ** 34 * x * worth / nexts.NOISE, rtol=1e-9)

    # The way it is done changes, so what she knows is taken again from what is kept, and it counts for less.
    again._ways = {first.kind: "before"}
    first.way = "before"
    again._as_they_are_done_now([_option(first.kind, way="now")])
    assert (first.weighed, first.counts) == (again._weighed, nexts.DONE_ANOTHER_WAY) and again._weighed == 41
    x, before, was = again._vector(first.features, grow=False), again._pulled.copy(), first.reward
    again.learn(first, CameOf(got=0.0, seconds=99.0))
    # The last to be weighed, so it has not faded, and counts for what one done another way does.
    np.testing.assert_allclose(again._pulled - before, nexts.DONE_ANOTHER_WAY * x * (first.reward - was) / nexts.NOISE, rtol=1e-9)
    assert again._done == 40


def test_an_act_weighed_before_that_was_kept_is_faded_by_those_kept_after_it(tmp_path):
    hers = WhatSheDoesNext(tmp_path / "x.json")
    held = [_chosen(float(at), "make") for at in range(5)]
    for chosen in held:
        hers._choices.append(chosen)
        hers.learn(chosen, CameOf(got=0.2, seconds=5.0))
    held[1].weighed, before = None, hers._pulled.copy()
    hers.learn(held[1], CameOf(got=0.9))
    x = hers._vector(held[1].features, grow=False)
    worth = CameOf(got=0.9, seconds=5.0).reward(60.0) - CameOf(got=0.2, seconds=5.0).reward(60.0)
    np.testing.assert_allclose(hers._pulled - before, nexts.KEEPS ** 3 * x * worth / nexts.NOISE, rtol=1e-9)


def test_what_puts_an_act_down_says_nothing_and_does_not_undo_what_came_of_it(tmp_path):
    hers, chosen, rest = WhatSheDoesNext(tmp_path / "x.json"), _chosen(1.0, "tell"), _chosen(2.0, REST)
    assert hers.learn(chosen, CameOf(put_down=True, what="stopped")) is None and chosen.came["put_down"]
    assert hers.outcomes() == [] and hers._done == 0
    reward = hers.learn(chosen, CameOf(got=0.5, seconds=30.0))
    assert hers.learn(chosen, CameOf(put_down=True)) is None
    assert chosen.reward == reward and not chosen.came["put_down"] and hers._done == 1
    assert hers.learn(rest, CameOf(got=0.5)) is not None and [done.kind for done in hers.outcomes()] == ["tell"]


def test_old_pending_social_reward_does_not_attribute_new_speech_after_restart(tmp_path):
    import asyncio

    from core.agency.her_own_time import HerOwnTime

    chooser, chosen = WhatSheDoesNext(tmp_path / "x.json"), _chosen(1.0, "tell")
    chooser._choices.append(chosen)
    chooser.learn(chosen, CameOf(got=0.5, worth=0.5, seconds=62.0))
    journal = tmp_path / "own-time.json"
    journal.write_text(json.dumps({"told": {"at": 1.0, "about": "a thing", "choice": 1.0}}), encoding="utf-8")
    hers = HerOwnTime(chooser, journal)
    assert asyncio.run(hers.restore())
    hers.somebody_spoke()
    hers.somebody_spoke()
    kept = hers.chooser.outcomes()
    assert [(done.got, done.seconds) for done in kept] == [(0.5, 62.0)] and hers.chooser._done == 1


def test_each_sort_is_kept_on_its_own_and_past_the_choices_that_are(tmp_path, monkeypatch):
    monkeypatch.setattr(nexts, "KEPT", 5)
    monkeypatch.setattr(nexts, "OUTCOMES_KEPT", 8)
    hers = WhatSheDoesNext(tmp_path / "x.json")
    for at in range(30):
        chosen = _chosen(float(at), "make" if at % 10 == 0 else "tell")
        hers._choices.append(chosen)
        hers.learn(chosen, CameOf(got=0.5, seconds=1.0))
    assert len(hers.choices(100)) == 5
    assert [done.at for done in hers.outcomes() if done.kind == "make"] == [0.0, 10.0, 20.0], "the many of another sort take no room of its"
    assert [done.at for done in hers.outcomes() if done.kind == "tell"] == [float(at) for at in range(30) if at % 10][-8:]


def test_what_is_kept_is_the_same_after_a_restart_and_holds_no_words_of_what_it_was(tmp_path):
    hers = WhatSheDoesNext(tmp_path / "x.json", seed=2)
    for at in range(4):
        option, chosen = hers.choose([_option("carry_on", of="what somebody said", about="found", way="a way")], can_rest=False)
        assert chosen.plain == (pytest.approx(np.mean([done.reward for done in hers.outcomes()])) if at else None)
        hers.learn(chosen, CameOf(got=0.1 * at, what="what somebody said", seconds=float(at + 1)))
    hers.keep()
    kept = json.loads((tmp_path / "x.json").read_text(encoding="utf-8"))
    assert "what somebody said" not in json.dumps(kept["outcomes"])
    again = WhatSheDoesNext(tmp_path / "x.json")
    assert again.outcomes() == hers.outcomes() and [done.about for done in again.outcomes()] == ["found"] * 4
    assert all(done.way == "a way" and done.expected == chosen.expected for done, chosen in zip(again.outcomes(), again.choices(4), strict=True))


def test_a_record_kept_before_outcomes_were_kept_apart_is_begun_from_its_choices(tmp_path):
    hers = WhatSheDoesNext(tmp_path / "x.json")
    for at, got in enumerate((0.0, 1.0, 0.5)):
        chosen = _chosen(float(at), "make")
        hers._choices.append(chosen)
        hers.learn(chosen, CameOf(got=got, seconds=1.0))
    hers._choices.append(_chosen(9.0, "make"))
    hers.keep()
    kept = json.loads((tmp_path / "x.json").read_text(encoding="utf-8"))
    for name in ("outcomes", "weighed"):
        del kept[name]
    for row in kept["choices"]:
        for name in ("plain", "about", "weighed", "counts"):
            del row[name]
    (tmp_path / "x.json").write_text(json.dumps(kept), encoding="utf-8")
    old = WhatSheDoesNext(tmp_path / "x.json").outcomes()
    rewards = [done.reward for done in hers.outcomes()]
    assert [done.reward for done in old] == rewards
    assert [done.plain for done in old] == [None, pytest.approx(rewards[0]), pytest.approx((rewards[0] + rewards[1]) / 2)]
