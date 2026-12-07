"""Value autopoiesis: a guardrail that blocked its own repair, and evidence
that could not be interpreted becoming an identity shift."""
from __future__ import annotations

import asyncio
from threading import Event

import pytest

import core.adaptation.value_autopoiesis as va
from core.adaptation.value_autopoiesis import OutcomeEvidence, ValueShift

pytestmark = pytest.mark.unit


# ── evidence must be interpretable before it moves a value ─────────────────


def test_valid_evidence_is_accepted():
    ev = OutcomeEvidence(drive_name="Curiosity", outcome_quality=0.5,
                         engagement_level=0.7, free_energy=0.2, context="ok")

    assert ev.outcome_quality == 0.5
    assert ev.drive_name == "Curiosity"


@pytest.mark.parametrize("field,value", [
    ("outcome_quality", float("nan")),
    ("outcome_quality", float("inf")),
    ("engagement_level", float("nan")),
    ("free_energy", float("-inf")),
    ("outcome_quality", "not a number"),
])
def test_uninterpretable_evidence_is_refused(field, value):
    """NaN compares False against every threshold and then poisons every mean
    it enters, so an unusable signal silently became an identity shift."""
    kwargs = dict(drive_name="Curiosity", outcome_quality=0.5,
                  engagement_level=0.7, free_energy=0.2, context="c")
    kwargs[field] = value

    with pytest.raises(ValueError):
        OutcomeEvidence(**kwargs)


def test_out_of_range_values_are_clamped_not_rejected():
    """Documented ranges are enforced; a merely out-of-range number is a
    saturated signal, not an uninterpretable one."""
    ev = OutcomeEvidence(drive_name="d", outcome_quality=9.0,
                         engagement_level=-4.0, free_energy=17.0, context="c")

    assert ev.outcome_quality == 1.0
    assert ev.engagement_level == 0.0
    assert ev.free_energy == 1.0


def test_empty_drive_name_is_refused():
    with pytest.raises(ValueError, match="drive_name"):
        OutcomeEvidence(drive_name="   ", outcome_quality=0.0,
                        engagement_level=0.0, free_energy=0.0, context="c")


def test_context_is_bounded():
    ev = OutcomeEvidence(drive_name="d", outcome_quality=0.0,
                         engagement_level=0.0, free_energy=0.0,
                         context="x" * 100_000)

    assert len(ev.context) <= 2000


# ── the guardrail must not block its own repair ────────────────────────────


def _engine():
    return va.ValueAutopoiesis.__new__(va.ValueAutopoiesis)


def _shift(name, old, new):
    return ValueShift(value_name=name, old_weight=old, new_weight=new,
                      delta=round(new - old, 4), reason="test",
                      evidence_count=5, cycle_id=1)


def test_a_shift_that_reduces_excessive_drift_is_allowed():
    """A value already outside the band has max_allowed <= 0, and the shift was
    then suppressed unconditionally — including shifts moving BACK toward
    origin. The guardrail pinned drifted values at their drifted position."""
    engine = _engine()
    engine._origin_values = {"Curiosity": 0.50}

    # Currently far outside the band; the shift moves it back toward origin.
    current = {"Curiosity": 0.90}
    shift = _shift("Curiosity", 0.90, 0.80)

    guarded = engine._apply_drift_guardrails([shift], current)

    assert guarded[0].delta != 0.0, "a repairing shift must not be suppressed"
    assert "DRIFT_REPAIR" in guarded[0].reason


def test_a_shift_that_worsens_excessive_drift_is_still_suppressed():
    """The guardrail must still do its actual job."""
    engine = _engine()
    engine._origin_values = {"Curiosity": 0.50}
    current = {"Curiosity": 0.90}
    shift = _shift("Curiosity", 0.90, 0.95)

    guarded = engine._apply_drift_guardrails([shift], current)

    assert guarded[0].delta == 0.0
    assert "DRIFT_CAPPED" in guarded[0].reason


def test_a_shift_within_the_band_passes_untouched():
    engine = _engine()
    engine._origin_values = {"Curiosity": 0.50}
    current = {"Curiosity": 0.52}
    shift = _shift("Curiosity", 0.52, 0.55)

    guarded = engine._apply_drift_guardrails([shift], current)

    assert guarded[0].delta == pytest.approx(0.03)
    assert "DRIFT" not in guarded[0].reason


@pytest.mark.asyncio
async def test_a_cancelled_waiter_cannot_release_its_value_checkpoint_worker(monkeypatch, tmp_path):
    from core.runtime.lockdep import assert_no_locks_held

    monkeypatch.setattr(va, "_DATA_DIR", tmp_path)
    monkeypatch.setattr(va, "_STATE_PATH", tmp_path / "autopoiesis.json")
    engine = va.ValueAutopoiesis()
    started, finish = Event(), Event()
    calls = []

    def write():
        assert assert_no_locks_held("value_checkpoint_test") == []
        calls.append("write")
        started.set()
        assert finish.wait(timeout=5)
        return []

    monkeypatch.setattr(engine, "_evolve_once", write)
    first = asyncio.create_task(engine.evolve_cycle())
    try:
        assert await asyncio.to_thread(started.wait, 5)
        worker = engine._cycle_in_flight
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(engine.evolve_cycle())
        await asyncio.sleep(0)
        assert engine._cycle_in_flight is worker
        assert not second.done()
    finally:
        finish.set()
    assert await second == []
    assert calls == ["write"]
    assert await engine.evolve_cycle() == []
    assert calls == ["write", "write"]


@pytest.mark.asyncio
async def test_outcomes_already_transferred_are_never_replayed_after_evolution_fails(monkeypatch, tmp_path):
    from core.adaptation import dynamic_value_graph

    monkeypatch.setattr(va, "_DATA_DIR", tmp_path)
    monkeypatch.setattr(va, "_STATE_PATH", tmp_path / "autopoiesis.json")
    engine = va.ValueAutopoiesis()
    received = []

    def observe(sequence):
        return OutcomeEvidence("Curiosity", 0.8, 0.9, 0.1, str(sequence), timestamp=float(sequence))

    class FailingGraph:
        def record_evidence(self, evidence):
            received.append(evidence)
            if len(received) == 1:
                engine.record_evidence(observe(4))

        def evolve(self):
            raise RuntimeError("cycle interrupted after transfer")

    monkeypatch.setattr(dynamic_value_graph, "get_dynamic_value_graph", FailingGraph)
    for sequence in (1, 2, 3):
        engine.record_evidence(observe(sequence))

    assert await engine.evolve_cycle() == []
    assert [item.timestamp for item in received] == [1.0, 2.0, 3.0]
    assert [item.timestamp for item in engine._evidence] == [4.0]

    engine.record_evidence(observe(5))
    engine.record_evidence(observe(6))
    assert await engine.evolve_cycle() == []
    assert [item.timestamp for item in received] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert engine._evidence == []
    assert engine.observe_health().score == 0.0


@pytest.mark.asyncio
async def test_value_cycle_reports_the_active_readback_and_leaves_unrelated_values_alone(monkeypatch, tmp_path):
    from core.adaptation import dynamic_value_graph
    from core.affect import heartstone_values

    monkeypatch.setattr(va, "_DATA_DIR", tmp_path)
    monkeypatch.setattr(va, "_STATE_PATH", tmp_path / "autopoiesis.json")
    monkeypatch.setattr(va, "_EVOLUTION_LOG_PATH", tmp_path / "evolution.jsonl")
    monkeypatch.setattr(dynamic_value_graph, "_DATA_DIR", tmp_path)
    monkeypatch.setattr(dynamic_value_graph, "_GRAPH_PATH", tmp_path / "graph.json")
    monkeypatch.setattr(heartstone_values, "_PERSIST_PATH", tmp_path / "active-values.json")
    active = heartstone_values.HeartstoneValues()
    monkeypatch.setattr(active, "_save", lambda: None)
    monkeypatch.setattr(heartstone_values, "get_heartstone_values", lambda: active)
    graph = dynamic_value_graph.DynamicValueGraph()
    graph._nodes["Obedience"].weight = 0.9
    monkeypatch.setattr(dynamic_value_graph, "get_dynamic_value_graph", lambda: graph)
    engine = va.ValueAutopoiesis()
    monkeypatch.setattr(engine, "_publish_event", lambda *_args: None)
    assert engine.observe_health().score is None
    for _ in range(20):
        engine.record_evidence(OutcomeEvidence("Curiosity", 1.0, 1.0, 0.0, "verified outcome"))

    shift, = await engine.evolve_cycle()
    assert shift.value_name == "Curiosity"
    assert shift.old_weight == 0.7
    assert shift.new_weight == active.get("Curiosity") == 0.75
    assert shift.delta == pytest.approx(0.05)
    assert graph._nodes["Curiosity"].weight > shift.new_weight
    assert active.get("Obedience") == 0.6
    assert engine.observe_health().score is None
    assert "no matching active readback" in engine.observe_health().reason
    assert (tmp_path / "autopoiesis.json").is_file()

    assert await engine.evolve_cycle() == []
    assert active.get("Curiosity") == 0.75
    assert "no matching active readback" in engine.observe_health().reason
