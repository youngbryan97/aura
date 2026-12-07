import pytest

from core.consciousness.phenomenological_experiencer import (
    AttentionSchema,
    ExperientialContinuityEngine,
    PhenomenalSelfModel,
    PhenomenologicalExperiencer,
)
from core.runtime.errors import get_degradation_tracker


@pytest.fixture(autouse=True)
def _reset_degradation_tracker():
    get_degradation_tracker().reset()
    yield
    get_degradation_tracker().reset()


@pytest.mark.asyncio
async def test_failed_archive_does_not_record_a_successful_observation(monkeypatch, tmp_path):
    experiencer = PhenomenologicalExperiencer(save_dir=str(tmp_path))
    experiencer._current_schema = AttentionSchema("a hard problem", "aware", "cognitive", 0.7)

    async def unavailable(_observation):
        raise OSError("archive unavailable")

    monkeypatch.setattr(experiencer, "_persist_phenomenal_moment", unavailable)
    with pytest.raises(RuntimeError, match="could not be archived"):
        await experiencer._run_deep_narrative()

    status = experiencer.psm.to_dict()
    assert status["narrative_failure_streak"] == 1
    assert status["report_count"] == 0
    assert status["is_stale"]
    assert "archive unavailable" in status["last_narrative_error"]


def test_the_witness_asks_no_model(monkeypatch):
    """What the witness says is read off the moments; no router is reached for it."""

    def _no_router(name, default=None):
        if name == "llm_router":
            raise AssertionError("the witness reached for her model")
        return default

    monkeypatch.setattr("core.container.ServiceContainer.get", _no_router)
    continuity = ExperientialContinuityEngine()
    psm = PhenomenalSelfModel()

    assert psm.run_witness_reflection(continuity=continuity) == ""
    assert psm.to_dict()["witness_seen"] is None


@pytest.mark.asyncio
async def test_experiencer_update_loop_uses_adaptive_backoff(monkeypatch, tmp_path):
    sleep_delays: list[float] = []
    experiencer = PhenomenologicalExperiencer(save_dir=str(tmp_path))

    async def _broken_narrative():
        _broken_narrative.calls = getattr(_broken_narrative, "calls", 0) + 1
        raise RuntimeError("phenomenal narrative task failed")

    async def _stop_after_sleep(delay):
        if delay == 0:
            return
        sleep_delays.append(delay)
        experiencer._running = False

    experiencer._running = True
    experiencer._current_schema = AttentionSchema("the task", "aware", "cognitive", 0.8)
    experiencer._run_deep_narrative = _broken_narrative
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer.asyncio.sleep",
        _stop_after_sleep,
    )
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer.BOOT_GRACE_PERIOD_S",
        0,
    )

    await experiencer._update_loop()

    assert sleep_delays == [5.0]
    status = experiencer.get_status()
    assert status["update_failure_streak"] == 1
    assert "RuntimeError" in status["last_update_error"]
    last = get_degradation_tracker().recent(subsystem="phenomenological_experiencer")[-1]
    assert last.action == "kept phenomenological update loop alive with adaptive backoff"
    assert last.severity == "degraded"
