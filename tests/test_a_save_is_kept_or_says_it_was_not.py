"""A save of her state is kept, or whoever made it is told it was not, and makes it again.

On 22 December 2026 a copy of her lost the last four turns of a conversation. One part of her had saved a state older
than the newest. The keeper of the file refused it and answered that it was saved, and gave it out as the newest, so
each turn after it began from there and was refused too. These run her keeper, her shared memory and the part of her
that talks to them as they run in her app, with only the bus between them left out.
"""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from core.state.aura_state import AuraState
from core.state.onto_the_latest import put_onto, save_onto_the_latest
from core.state.state_repository import StateRepository, StateVersionConflictError
from core.state.vault import StateVaultActor

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _a_home_of_its_own(tmp_path, monkeypatch):
    async def approve(*_args, **_kwargs):
        return True, "approved", SimpleNamespace(
            receipt_id="r", domain="state_mutation", source="test", constraints={}
        )

    gate = SimpleNamespace(approve_state_mutation=approve, record_external_decision=lambda **_: None)
    monkeypatch.setattr("core.constitution.get_constitutional_core", lambda *a, **k: gate)
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))


def _with_her(told):
    """Run `told(her, keeper)` with a keeper that owns the file and the part of her that saves through it."""

    async def run():
        keeper = StateVaultActor()
        await keeper.repo.initialize()
        keeper.shm_transport = keeper.repo._shm
        her = StateRepository(is_vault_owner=False)

        async def request(_actor, kind, payload, **_):
            answer = {"commit": keeper._process_commit_bus, "get_state": keeper._process_get_state_bus}[kind]
            return await answer(json.loads(json.dumps(payload, default=str)), "t")

        her._transport = SimpleNamespace(request=request, is_actor_usable=lambda _name: True)
        await her.initialize()
        try:
            return await told(her, keeper.repo)
        finally:
            await her.close()
            await keeper.repo.close()

    return asyncio.run(run())


async def _saved(her, **feelings) -> AuraState:
    """A turn from the newest state that leaves her feeling as given."""
    turn = (await her.get_current()).derive("a turn", origin="user")
    for name, value in feelings.items():
        setattr(turn.affect, name, value)
    await her.commit(turn, "cognitive_cycle")
    return turn


def test_a_save_made_from_an_older_state_is_refused_aloud_and_not_given_out():
    async def told(her, keeper):
        older = await her.get_current()
        newest = await _saved(her, valence=0.4)
        with pytest.raises(StateVersionConflictError):
            await her.commit(older.derive("a tick"), "tick")
        after = await _saved(her, valence=0.5)
        return newest, after, await her.get_current(), keeper._current

    newest, after, given_out, held = _with_her(told)
    assert after.version == newest.version + 1
    assert given_out.state_id == held.state_id == after.state_id


def test_a_higher_number_does_not_carry_an_older_state_over_a_newer_one():
    async def told(her, _keeper):
        tick = (await her.get_current()).derive("a tick")
        turn = await _saved(her, valence=0.4)
        for _ in range(20):
            tick = tick.derive("a phase")
        assert tick.version > turn.version
        with pytest.raises(StateVersionConflictError):
            await her.commit(tick, "tick")

    _with_her(told)


def test_two_saves_from_one_state_are_both_kept():
    async def told(her, _keeper):
        before = await her.get_current()
        tick = before.derive("a tick")
        tick.motivation.budgets["curiosity"]["level"] = 12.0
        tick.cognition.working_memory.append({"role": "assistant", "content": "a thought of her own"})
        turn = before.derive("a turn", origin="user")
        turn.affect.valence = 0.4
        turn.cognition.working_memory.append({"role": "user", "content": "good evening"})
        await her.commit(turn, "cognitive_cycle")
        kept = await save_onto_the_latest(her, tick, before=before, cause="tick")
        return kept, await her.get_current()

    kept, newest = _with_her(told)
    assert newest.state_id == kept.state_id
    assert newest.affect.valence == pytest.approx(0.4)
    assert newest.motivation.budgets["curiosity"]["level"] == pytest.approx(12.0)
    said = [entry["content"] for entry in newest.cognition.working_memory]
    assert "good evening" in said and "a thought of her own" in said


def test_a_part_that_goes_on_from_what_it_saved_is_not_refused():
    async def told(her, _keeper):
        hers = (await her.get_current()).derive("a tick")
        for _ in range(3):
            await her.commit(hers, "tick")
            hers = hers.derive("the next tick")
        return hers.version, (await her.get_current()).version

    mine, newest = _with_her(told)
    assert newest == mine - 1


def test_what_is_put_into_the_newest_state_between_saves_goes_into_the_next():
    async def told(her, _keeper):
        await _saved(her, valence=0.1)
        (await her.get_current()).motivation.budgets["energy"]["level"] = 33.0
        await _saved(her, valence=0.2)
        return (await her.get_current()).motivation.budgets["energy"]["level"]

    assert _with_her(told) == pytest.approx(33.0)


def test_what_she_had_saved_is_there_when_she_wakes():
    async def told(her, _keeper):
        for valence in (0.1, 0.2, 0.3):
            await _saved(her, valence=valence)

    async def woken(her, _keeper):
        return (await her.get_current()).affect.valence

    _with_her(told)
    assert _with_her(woken) == pytest.approx(0.3)


def test_a_failed_save_is_not_reported_as_kept():
    async def told(_her, keeper):
        async def broken(*_args):
            raise OSError("the disk is full")

        keeper._commit_to_db = broken
        with pytest.raises(OSError, match="the disk is full"):
            await keeper.commit(keeper._current.derive("a turn"), "cognitive_cycle")

    _with_her(told)


@pytest.mark.parametrize(("held", "worked", "before", "kept"), [
    (0.5, 0.2, 0.2, 0.5),                      # only the other changed it
    (0.2, 0.6, 0.2, 0.6),                      # only this one did
    (0.4, 0.09, 0.1, 0.39),                    # both did, and both changes land
    (0.8, 0.9, 0.2, 0.9),                      # and never past what was seen
    ({"a": 1, "c": 3}, {"a": 1, "b": 2}, {"a": 1}, {"a": 1, "b": 2, "c": 3}),
    ({"a": 1}, {"a": 1, "b": 2}, {"a": 1, "b": 2}, {"a": 1}),  # what the other took away stays away
    (["x", "z"], ["x", "y"], ["x"], ["x", "z", "y"]),
    (["x", "y", "z"], ["y"], ["x", "y"], ["y", "z"]),
    ([0.1, 0.5], [0.1, 0.3], [0.1, 0.2], [0.1, 0.3]),  # a list of numbers is one value
    (True, False, True, False),
])
def test_two_changes_to_one_value(held, worked, before, kept):
    states = []
    for value in (held, worked, before):
        state = AuraState.default()
        state.response_modifiers = {"value": copy.deepcopy(value)}
        states.append(state)
    newest, after, was = states
    after.health = was.health = newest.health
    assert put_onto(newest, worked=after, before=was).response_modifiers["value"] == pytest.approx(kept)
    assert after.response_modifiers["value"] == worked and was.response_modifiers["value"] == before


def test_a_redone_turn_keeps_what_it_made_her_feel_and_need():
    from core.brain.cognitive_engine import CognitiveEngine, _commit_the_thought_with_retries

    async def told(her, _keeper):
        first = await her.get_current()
        turn = first.derive("a turn", origin="user")
        before = copy.deepcopy(turn)
        turn.affect.valence = 0.45
        turn.motivation.budgets["social"]["level"] = 61.0
        other = first.derive("a tick")
        other.motivation.budgets["curiosity"]["level"] = 12.0
        await her.commit(other, "tick")
        outcome, _ = await _commit_the_thought_with_retries(
            commit_outcome="not_attempted", cycle_deadline_at=asyncio.get_running_loop().time() + 60,
            is_test_run=False, max_retries=3, origin="user", pre_turn_cognition={}, should_bypass_commit=False,
            state=turn, temp_state=turn, before=before,
            self=SimpleNamespace(state_repository=her, _reapply_turn_changes=CognitiveEngine._reapply_turn_changes),
        )
        return outcome, await her.get_current()

    outcome, newest = _with_her(told)
    assert outcome == "committed"
    assert newest.affect.valence == pytest.approx(0.45)
    assert newest.motivation.budgets["social"]["level"] == pytest.approx(61.0)
    assert newest.motivation.budgets["curiosity"]["level"] == pytest.approx(12.0)


def test_a_tick_that_ran_beside_a_turn_is_saved_onto_it_and_goes_on_from_there():
    from core.kernel.aura_kernel import AuraKernel

    async def told(her, _keeper):
        began = await her.get_current()
        kernel = AuraKernel.__new__(AuraKernel)
        kernel.vault, kernel._tick_began_from = her, began
        kernel.state = began.derive("a tick").derive("a phase").derive("a phase")
        kernel.state.phi = 0.7
        await _saved(her, valence=0.4)
        await kernel._commit_vault("tidy the notes")
        return kernel.state, await her.get_current()

    state, newest = _with_her(told)
    assert state.state_id == newest.state_id
    assert newest.phi == pytest.approx(0.7) and newest.affect.valence == pytest.approx(0.4)


def test_her_state_and_her_shared_memory_are_in_the_folder_the_run_was_given(tmp_path, monkeypatch):
    from core.runtime.state_ownership import where_she_keeps
    from core.state.state_repository import state_shm_name

    assert StateRepository().db_path == str(tmp_path / "data/aura_state.db")
    assert StateVaultActor().db_path == str(tmp_path / "data/aura_state.db")
    here = state_shm_name()
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path / "another"))
    assert state_shm_name() != here and len(here) < 30
    monkeypatch.delenv("AURA_STATE_ROOT")
    assert StateRepository().db_path == "data/aura_state.db" and state_shm_name() == "aura_state_shm"
    assert where_she_keeps("data/x", tmp_path) == tmp_path / "data/x"
