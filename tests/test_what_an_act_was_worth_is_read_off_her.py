"""What an act on her own time was worth to her is read off her, and her model says nothing of it
(core/affect/what_an_act_was_worth.py).
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from core.affect import what_an_act_was_worth as acts
from core.affect import what_it_was_worth as turns
from core.affect.what_it_was_worth import WorthLedger
from core.agency import her_own_time as module
from core.agency import what_she_could_do
from core.agency.her_own_time import HerOwnTime, Thought
from core.agency.what_she_does_next import CameOf, Option, WhatSheDoesNext

pytestmark = pytest.mark.unit


def _so(valence: float, arousal: float = 0.5, full: float = 50.0) -> SimpleNamespace:
    return SimpleNamespace(affect=SimpleNamespace(valence=valence, arousal=arousal),
                           motivation=SimpleNamespace(budgets={"curiosity": {"level": full, "capacity": 100.0}}))


@pytest.fixture
def her_state(monkeypatch):
    now = {"is": _so(0.1), "surprises": 0.0}
    monkeypatch.setattr(acts, "_her_state", lambda: now["is"])
    monkeypatch.setattr(acts, "_surprises", lambda: now["surprises"])
    acts.reset_for_test()
    yield now
    acts.reset_for_test()


def _from_to(now, before, after, ledger) -> float | None:
    now["is"] = before
    began = acts.as_she_is()
    now["is"] = after
    return acts.what_it_was_worth(began, acts.as_she_is(), ledger)


def test_an_act_that_leaves_her_better_than_her_acts_do_is_worth_something_and_one_that_leaves_her_worse_less(her_state) -> None:
    ledger = WorthLedger()
    for change in (0.01, 0.02, 0.01, 0.02, 0.01, 0.02, 0.01):
        _from_to(her_state, _so(0.2), _so(0.2 + change), ledger)
    better = _from_to(her_state, _so(0.2), _so(0.7), ledger)
    worse = _from_to(her_state, _so(0.7), _so(0.1), ledger)
    assert better is not None and worse is not None
    assert 0.0 < better <= 1.0 and -1.0 <= worse < 0.0


def test_what_comes_back_to_usual_by_itself_comes_to_be_expected_and_is_worth_less_and_less(her_state) -> None:
    ledger = WorthLedger()
    worths = [_from_to(her_state, _so(0.2), _so(0.3), ledger) for _ in range(40)]
    assert all(one is not None for one in worths[6:])
    assert abs(ledger.read().worth) < 0.2 * abs(ledger.read().payoff["excitement"] + ledger.read().payoff["peace"])


def test_until_enough_acts_have_been_read_nothing_is_said_of_one(her_state) -> None:
    ledger = WorthLedger()
    said = [_from_to(her_state, _so(0.2), _so(0.2 + 0.1 * (n + 1)), ledger) for n in range(8)]
    assert said[0] is None and said[-1] is not None
    first = next(n for n, one in enumerate(said) if one is not None)
    assert all(one is None for one in said[:first]) and all(one is not None for one in said[first:])
    # Where an act stands among those before it can be told once there are as many as a place means something among.
    assert first >= turns._ENOUGH


def test_being_surprised_at_herself_counts_by_how_she_felt(her_state) -> None:
    def worth_of(valence: float) -> float:
        ledger = WorthLedger()
        for n in range(12):
            her_state["surprises"] = 0.0
            her_state["is"] = _so(0.2)
            began = acts.as_she_is()
            her_state["is"] = _so(0.2 + 0.01 * (n % 2 + 1))
            # As often as not, so that it is news each time it comes.
            her_state["surprises"] = float(n % 2)
            acts.what_it_was_worth(began, acts.as_she_is(), ledger)
        her_state["surprises"] = 0.0
        her_state["is"] = _so(valence)
        began = acts.as_she_is()
        her_state["surprises"] = 1.0
        acts.what_it_was_worth(began, acts.as_she_is(), ledger)
        return ledger.read().payoff["wonder"]

    assert worth_of(0.5) > 0.0 > worth_of(-0.5)


def test_where_her_state_cannot_be_read_nothing_is_said_and_nothing_is_kept(her_state) -> None:
    ledger = WorthLedger()
    for unreadable in (None, SimpleNamespace(affect=None), _so(float("nan"))):
        her_state["is"] = unreadable
        assert acts.as_she_is() is None
    her_state["is"] = _so(0.2)
    assert acts.what_it_was_worth(None, acts.as_she_is(), ledger) is None
    assert acts.what_it_was_worth(acts.as_she_is(), None, ledger) is None and ledger.turns == 0


def test_her_acts_and_her_turns_each_have_a_history_of_their_own(her_state) -> None:
    turns.reset_for_test()
    before = turns.get_worth_ledger().turns
    _from_to(her_state, _so(0.2), _so(0.4), None)
    assert acts.get_act_ledger().turns == 1 and turns.get_worth_ledger().turns == before
    assert acts.get_act_ledger() is not turns.get_worth_ledger()
    from core.self import what_came_before

    assert what_came_before._KEPT[acts.__name__] == "_LEDGER"


# ── on her own time ─────────────────────────────────────────────────────────


@pytest.fixture
def hers(monkeypatch, tmp_path):
    """Her own time, with what an act is worth given, and how often it was asked."""
    read = {"worth": 0.6, "asked": []}
    monkeypatch.setattr(module, "as_she_is", lambda: {"valence": 0.0})
    monkeypatch.setattr(module, "what_it_was_worth", lambda before, after: read["asked"].append((before, after)) or read["worth"])
    own = HerOwnTime(WhatSheDoesNext(tmp_path / "c.json", seed=3), tmp_path / "t.json")
    return SimpleNamespace(own=own, read=read)


def _act(hers, came, *, during=None, kind: str = "find_out"):
    async def does() -> CameOf:
        if during is not None:
            during()
        return came

    hers.own.offers("acts", lambda: [Option(f"{kind}:tides", kind, "find out about tides", does=does)])
    return asyncio.run(hers.own.once())


@pytest.mark.asyncio
async def test_own_time_keeps_one_action_in_flight_without_a_lock_during_persistence(hers, monkeypatch):
    from core.rebuilding import her_build_writes
    from core.runtime.lockdep import assert_no_locks_held

    governed = her_build_writes.governed
    checked_writes = []

    def write(*args, **kwargs):
        assert_no_locks_held("own-time checkpoint", strict=True)
        checked_writes.append(args[0])
        return governed(*args, **kwargs)

    monkeypatch.setattr(her_build_writes, "governed", write)
    entered = asyncio.Event()
    finish = asyncio.Event()

    async def does():
        entered.set()
        await finish.wait()
        return CameOf(got=1.0)

    hers.own.offers("acts", lambda: [Option("find:tides", "find", "find tides", does=does)])
    async with asyncio.timeout(10):
        running = asyncio.create_task(hers.own.once())
        await entered.wait()
        assert await hers.own.once() is None
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        finish.set()
        assert (await hers.own.once())["got"] == 1.0
    assert "write_text" in checked_writes


def test_what_her_model_is_asked_for_is_words_and_nothing_else() -> None:
    assert set(Thought.model_fields) == {"thinks"}


@pytest.mark.parametrize("says", [1.0, -1.0, None])
def test_nothing_her_model_writes_changes_what_she_learns_of_an_act(hers, says) -> None:
    class AsItWas(BaseModel):
        thinks: str = "I liked that."
        worth: float | None = says
        tell: bool = says == 1.0

    async def reflects(_facts) -> AsItWas:
        return AsItWas()

    hers.own.reflects = reflects
    done = _act(hers, CameOf(got=0.5, what="three pages read"))
    assert done["reward"] == pytest.approx(CameOf(0.5, 0.6).reward(60.0), abs=0.02)
    assert hers.own.thoughts[-1]["worth"] == 0.6 and hers.own.found[-1]["moved"] == 0.6


def test_what_it_was_worth_is_read_as_the_act_ends_and_not_after_her_model_has_been_asked(hers) -> None:
    order: list[str] = []

    async def reflects(_facts) -> Thought:
        order.append("asked")
        return Thought(thinks="It was good to know.")

    hers.own.reflects = reflects
    hers.read["asked"] = SimpleNamespace(append=lambda _read: order.append("read"))
    _act(hers, CameOf(got=1.0, what="done"))
    assert order == ["read", "asked"]


def test_an_act_somebody_spoke_to_her_during_is_not_read(hers) -> None:
    done = _act(hers, CameOf(got=1.0, what="done"), during=hers.own.somebody_spoke)
    assert hers.read["asked"] == [] and done["reward"] == pytest.approx(CameOf(1.0).reward(60.0), abs=0.02)
    _act(hers, CameOf(got=1.0, what="done"))
    assert len(hers.read["asked"]) == 1, "the next one, with nobody speaking, is read"


@pytest.mark.parametrize("came", [CameOf(put_down=True, what="she was stopped"), CameOf(declined=True, what="nothing of it"),
                                  CameOf(got=1.0, worth=-0.4, what="measured by what it was")])
def test_one_put_down_one_left_undone_and_one_that_measured_itself_are_not_read(hers, came) -> None:
    _act(hers, came)
    assert hers.read["asked"] == []


def test_what_she_thinks_of_an_act_can_be_told_with_how_far_it_moved_her_and_telling_is_one_thing_among_others(hers) -> None:
    async def reflects(_facts) -> Thought:
        return Thought(thinks="It was sad, and I am glad I know it.")

    async def tell(_find) -> bool:
        return True

    hers.own.reflects, hers.read["worth"] = reflects, -0.8
    _act(hers, CameOf(got=1.0, what="done"))
    (option,) = what_she_could_do.things_to_tell(hers.own, tell, lambda: 1.0)
    assert option.kind == "tell" and option.known["moved"] == 0.8 and not option.owed
    assert "known:moved" in option.features()
    # One she found without thinking anything of it says nothing of how far it moved her.
    hers.own.finds("limpets", "they come home")
    newest = what_she_could_do.things_to_tell(hers.own, tell, lambda: 1.0)[0]
    assert newest.known["moved"] == 0.0 and "moved" not in hers.own.found[-1]
    asyncio.run(hers.own.keep())
    assert json.loads(hers.own._where().read_text(encoding="utf-8"))["thoughts"][-1]["worth"] == -0.8
