"""A foreground inference lease cannot starve native state observations."""
from __future__ import annotations

import time

import pytest

from core.consciousness import phenomenological_experiencer as psm


def _experiencer():
    """A PhenomenologicalExperiencer without booting the whole runtime."""
    obj = psm.PhenomenologicalExperiencer.__new__(psm.PhenomenologicalExperiencer)
    obj._last_narrative_update = 0.0
    obj._last_witness_update = 0.0
    obj._starved_turns = 0
    obj._loop_started_at = time.time()
    obj._last_update_error = ""
    return obj


def test_a_never_updated_psm_counts_as_starving():
    """No narrative ever is the worst case, not the neutral one."""
    exp = _experiencer()
    exp._loop_started_at = time.time() - (psm.PSM_MAX_STARVATION_S + 60)

    assert exp._narrative_starvation_s() >= psm.PSM_MAX_STARVATION_S
    assert exp.starvation_status()["starving"] is True


def test_a_recent_narrative_is_not_starving():
    exp = _experiencer()
    exp._last_narrative_update = time.time() - 30

    assert exp._narrative_starvation_s() == pytest.approx(30, abs=2)
    assert exp.starvation_status()["starving"] is False


def test_the_busy_afternoon_scenario_eventually_starves():
    """A message every two minutes keeps `is_user_active` true forever.

    This is the actual failure: not an edge case, just an ordinary conversation.
    """
    assert psm.PSM_MIN_IDLE_S == 180, "the gate under test changed"

    now = time.time()
    last_interaction = now - 120          # last message two minutes ago
    is_user_active = (now - last_interaction) < psm.PSM_MIN_IDLE_S
    assert is_user_active, "an ordinary conversation cadence defers the narrative"

    # Three hours of that, and the old loop would have taken zero turns.
    exp = _experiencer()
    exp._loop_started_at = now - 3 * 3600
    assert exp.starvation_status()["starving"] is True, (
        "three hours of conversation left the inner life silent and nothing "
        "noticed"
    )


def test_the_floor_is_bounded_and_sane():
    """A floor so high it never fires is not a floor."""
    assert 0 < psm.PSM_MAX_STARVATION_S <= 7200, (
        f"starvation floor is not a meaningful bound: {psm.PSM_MAX_STARVATION_S}s"
    )
    assert psm.PSM_MAX_STARVATION_S > psm.PSM_MIN_IDLE_S, (
        "the floor must be longer than the idle gate it overrides, or the gate "
        "never applies at all"
    )


def test_starvation_status_is_observable():
    """If starvation is invisible, it gets discovered months later."""
    exp = _experiencer()
    exp._loop_started_at = time.time() - 4000
    exp._starved_turns = 3

    status = exp.starvation_status()
    for key in ("starvation_s", "starvation_floor_s", "starving",
                "starved_turns", "last_narrative_update"):
        assert key in status
    assert status["starved_turns"] == 3
    assert status["starving"] is True


@pytest.mark.asyncio
async def test_archive_proceeds_with_foreground_lease_while_witness_waits(monkeypatch):
    obj = _experiencer()
    obj._running = True
    obj._current_schema = object()
    obj._loop_started_at -= psm.PSM_MAX_STARVATION_S + 1
    archived = []

    async def archive():
        archived.append(True)

    async def witness():
        raise AssertionError("the witness must wait behind foreground inference")

    async def sleep(delay):
        if delay:
            obj._running = False

    obj._run_deep_narrative = archive
    obj._run_witness = witness
    monkeypatch.setattr(psm, "_phenomenology_background_deferral_reason", lambda: "foreground_inference_active")
    monkeypatch.setattr(psm, "BOOT_GRACE_PERIOD_S", 0)
    monkeypatch.setattr(psm.asyncio, "sleep", sleep)

    await obj._update_loop()

    assert archived == [True]
    assert obj.starvation_status()["starved_turns"] == 1
    assert not obj.starvation_status()["starving"]
    assert obj.starvation_status()["last_update_error"] == "deferred:foreground_inference_active"
