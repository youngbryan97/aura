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


@pytest.mark.asyncio
async def test_witness_failure_updates_recovery_state(monkeypatch):
    class _BrokenRouter:
        async def think(self, **_kwargs):
            self.think_calls = getattr(self, "think_calls", 0) + 1
            raise RuntimeError("witness backend offline")

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        lambda name, default=None: _BrokenRouter() if name == "llm_router" else default,
    )
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer._phenomenology_background_deferral_reason",
        lambda: "",
    )

    psm = PhenomenalSelfModel()
    observation = await psm.run_witness_reflection(
        continuity=ExperientialContinuityEngine(),
        credit_summary="credit assignment active",
    )

    assert observation == ""
    assert psm.to_dict()["witness_failure_streak"] == 1
    last = get_degradation_tracker().recent(subsystem="phenomenological_witness")[-1]
    assert last.action == "retained previous witness observation after reflection update failed"


@pytest.mark.asyncio
async def test_witness_timeout_is_bounded_and_debug_only(monkeypatch):
    class _SlowRouter:
        async def think(self, **kwargs):
            self.kwargs = kwargs
            await __import__("asyncio").sleep(5.0)

    router = _SlowRouter()
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        lambda name, default=None: router if name == "llm_router" else default,
    )
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer._phenomenology_background_deferral_reason",
        lambda: "",
    )
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer.PSM_WITNESS_TIMEOUT_S",
        0.01,
    )
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer.PSM_WITNESS_MAX_TOKENS",
        48,
    )

    psm = PhenomenalSelfModel()
    observation = await psm.run_witness_reflection(
        continuity=ExperientialContinuityEngine(),
        credit_summary="credit assignment active",
    )

    assert observation == ""
    assert psm.to_dict()["witness_failure_streak"] == 1
    assert router.kwargs["max_tokens"] == 48
    last = get_degradation_tracker().recent(subsystem="phenomenological_witness")[-1]
    assert last.severity == "debug"
    assert last.action == "bounded opportunistic witness update and retained previous observation"


@pytest.mark.asyncio
async def test_witness_defers_during_proof_without_router_call(monkeypatch):
    class _UnexpectedRouter:
        think_calls = 0

        async def think(self, **_kwargs):
            self.think_calls += 1
            raise AssertionError("background phenomenology should not call the router during proof")

    monkeypatch.setenv("AURA_PROOF_RUN", "1")
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        lambda name, default=None: _UnexpectedRouter() if name == "llm_router" else default,
    )

    psm = PhenomenalSelfModel()
    witness = await psm.run_witness_reflection(
        continuity=ExperientialContinuityEngine(),
        credit_summary="credit assignment active",
    )

    assert witness == ""
    assert psm.to_dict()["witness_failure_streak"] == 0
    assert psm.to_dict()["last_witness_error"] == "deferred:proof_run_active"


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
    monkeypatch.setattr(
        "core.consciousness.phenomenological_experiencer._phenomenology_background_deferral_reason",
        lambda: "",
    )

    await experiencer._update_loop()

    assert sleep_delays == [5.0]
    status = experiencer.get_status()
    assert status["update_failure_streak"] == 1
    assert "RuntimeError" in status["last_update_error"]
    last = get_degradation_tracker().recent(subsystem="phenomenological_experiencer")[-1]
    assert last.action == "kept phenomenological update loop alive with adaptive backoff"
    assert last.severity == "degraded"
