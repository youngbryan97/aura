"""What her actions did reaches her selfhood, her sense of agency and her recurrent self-model.

MEASURED 10 November 2026 in her logs, 20 October to 10 November (L06): 1,295 completed intentions, each "1 belief
updates, 0 self-model updates"; her minimal selfhood's learned field all zeros in 122 starts, because nothing called
its reinforcement; and her recurrent self-model resumed at tick 200 on every start, last saved on 3 May.
"""
from __future__ import annotations

import json
import time

import numpy as np

import core.consciousness.agency_comparator as agency_comparator
import core.consciousness.crsm as crsm
import core.consciousness.minimal_selfhood as minimal_selfhood
from core.consciousness.minimal_selfhood import ACTION_CATEGORIES, DEFICIT_KEYS, MinimalSelfhood

TIRED = {"energy_reserves": 0.2, "resource_pressure": 0.3}
RESTED = {"energy_reserves": 0.7, "resource_pressure": 0.3}
TOOL_USE = ACTION_CATEGORIES.index("tool_use")
ENERGY = DEFICIT_KEYS.index("energy")


def _tick(selfhood: MinimalSelfhood, body: dict[str, float]) -> None:
    time.sleep(0.002)  # a tick reads her after what came before it
    selfhood.update(body, {"coherence": 0.6, "curiosity": 0.5}, {})


def test_an_action_learns_from_the_tick_that_read_her_while_she_did_it():
    selfhood = MinimalSelfhood()
    _tick(selfhood, TIRED)
    token = selfhood.action_started("tool_use")
    _tick(selfhood, RESTED)
    taught = selfhood.action_finished(token)
    assert taught == {"energy": 0.5}
    assert selfhood._W[TOOL_USE, ENERGY] > 0.0


def test_with_no_tick_since_she_set_out_it_learns_from_the_next():
    selfhood = MinimalSelfhood()
    _tick(selfhood, TIRED)
    token = selfhood.action_started("tool_use")
    assert selfhood.action_finished(token) is None
    assert selfhood._W[TOOL_USE, ENERGY] == 0.0
    _tick(selfhood, RESTED)
    assert selfhood._W[TOOL_USE, ENERGY] > 0.0
    assert selfhood.get_status()["reinforcements"] == 1


def test_an_intention_says_what_it_taught_her_selfhood(tmp_path, monkeypatch):
    from core.agency.intention_loop import IntentionLoop

    selfhood = MinimalSelfhood()
    monkeypatch.setattr(minimal_selfhood, "_INSTANCE", selfhood)
    loop = IntentionLoop(db_path=str(tmp_path / "intentions.db"))
    _tick(selfhood, TIRED)
    intention = loop.intend("read the notes", drive="curiosity", expected_outcome="read")
    loop.record_action(intention, tool_name="read_file", args={}, result="read", success=True, duration_ms=5.0)
    _tick(selfhood, RESTED)
    loop.observe(intention, observation="tool_succeeded", actual_outcome="read")
    loop.revise(intention, success=True)
    record = loop.get_intention(intention)
    assert record.self_model_updates == ["minimal_selfhood tool_use reduced energy 0.500"]


def test_an_abandoned_intention_teaches_nothing(tmp_path, monkeypatch):
    from core.agency.intention_loop import IntentionLoop

    selfhood = MinimalSelfhood()
    monkeypatch.setattr(minimal_selfhood, "_INSTANCE", selfhood)
    loop = IntentionLoop(db_path=str(tmp_path / "intentions.db"))
    _tick(selfhood, TIRED)
    intention = loop.intend("read the notes", drive="curiosity")
    loop.abandon(intention, "not needed")
    _tick(selfhood, RESTED)
    assert not selfhood._pending and not loop._selfhood_tokens
    assert selfhood._W[TOOL_USE, ENERGY] == 0.0


def test_agency_is_read_only_where_outcomes_were_compared(monkeypatch):
    from core.consciousness.selfhood_tick import read_cognition

    comparator = agency_comparator.AgencyComparator()
    monkeypatch.setattr(agency_comparator, "_instance", comparator)
    assert comparator.agency_reading() is None
    assert "agency_score" not in read_cognition(object())
    comparator.emit_efference(layer="intention_loop", predicted_state={"goal_completed": 1.0, "surprise": 0.0},
                              action_goal="read the notes", action_source="curiosity")
    comparator.compare_and_attribute(None, {"goal_completed": 1.0, "surprise": 0.0}, action_goal="read the notes")
    reading = comparator.agency_reading()
    assert reading is not None
    assert read_cognition(object())["agency_score"] == reading


def test_her_recurrent_self_model_keeps_what_it_learned_when_she_stops(tmp_path, monkeypatch):
    path = tmp_path / "crsm_state.json"
    asked: list = []
    monkeypatch.setattr(crsm, "PERSIST_PATH", path)
    monkeypatch.setattr(crsm, "_save_at_shutdown", asked.append)
    model = crsm.ContinuousRecurrentSelfModel()
    assert asked == [model], "her shutdown is asked to keep it"
    assert not model.save_if_advanced(), "nothing learned, nothing written"
    for step in range(7):
        model.update(valence=0.1 * step, arousal=0.2, energy=0.6)
    assert model.save_if_advanced()
    assert json.loads(path.read_text())["tick_count"] == 7
    assert not model.save_if_advanced()
    again = crsm.ContinuousRecurrentSelfModel()
    assert again._tick_count == 7 and np.allclose(again.hidden_state, model.hidden_state)


def test_what_her_selfhood_learned_is_kept_on_her_state_and_said_in_her_log(monkeypatch, caplog):
    from core.consciousness.selfhood_tick import _drive_minimal_selfhood

    selfhood = MinimalSelfhood()
    monkeypatch.setattr(minimal_selfhood, "_INSTANCE", selfhood)
    _drive_minimal_selfhood(TIRED, {"coherence": 0.6, "curiosity": 0.5}, {})
    token = selfhood.action_started("tool_use")
    selfhood.action_finished(token)
    time.sleep(0.002)
    with caplog.at_level("INFO", logger="Consciousness.MinimalSelfhood"):
        reading = _drive_minimal_selfhood(RESTED, {"coherence": 0.6, "curiosity": 0.5}, {})
    assert reading["reinforcements"] == 1 and reading["learned_norm"] > 0.0
    assert any("learned from tool_use" in record.getMessage() for record in caplog.records)


def test_a_forecast_is_scored_against_the_next_observation(tmp_path, monkeypatch):
    monkeypatch.setattr(crsm, "PERSIST_PATH", tmp_path / "crsm_state.json")
    monkeypatch.setattr(crsm, "_save_at_shutdown", lambda model: None)
    model = crsm.ContinuousRecurrentSelfModel()
    first = [0.4, 0.2, 0.8, 0.7, 0.1, 0.5]
    next_state = [-0.9, 0.9, 0.8, 0.2, 0.5, 0.8]
    model.update(*first)
    hidden = model.hidden_state.copy()
    weights = model._gru.Wo.copy()
    bias = model._gru.bo.copy()
    forecast = np.tanh(weights @ hidden + bias)
    actual = np.asarray(next_state, dtype=np.float32)
    correction = crsm.LR * (actual - forecast) / (1 + hidden @ hidden)

    snapshot = model.update(*next_state)

    assert np.isclose(snapshot.prediction_error, np.mean((forecast - actual) ** 2))
    assert np.allclose(model._gru.Wo, weights + np.outer(correction, hidden))
    assert np.allclose(model._gru.bo, bias + correction)
    updated_forecast = np.tanh(model._gru.Wo @ hidden + model._gru.bo)
    assert np.mean((updated_forecast - actual) ** 2) < snapshot.prediction_error


def test_the_native_affect_phase_advances_recurrence_with_generation_absent(tmp_path, monkeypatch):
    import asyncio

    from core.phases.affect_update import AffectUpdatePhase
    from core.state.aura_state import AuraState

    monkeypatch.setattr(crsm, "PERSIST_PATH", tmp_path / "crsm_state.json")
    monkeypatch.setattr(crsm, "_save_at_shutdown", lambda model: None)
    model = crsm.ContinuousRecurrentSelfModel()
    monkeypatch.setattr(crsm, "_crsm", model)
    state = AuraState.default()
    state.motivation.budgets.clear()

    async def two_observations():
        phase = AffectUpdatePhase(None)
        assert await phase.execute(state) is state
        first = model.current_snapshot
        assert first is not None
        assert first.observed_axes == ("valence", "arousal", "curiosity")
        assert first.prediction_error is None
        state.affect.curiosity = 0.9
        assert await phase.execute(state) is state
        return first

    first = asyncio.run(two_observations())
    current = model.current_snapshot
    assert current is not None
    assert current.prediction_error is not None
    assert current.timestamp >= first.timestamp
    assert model._tick_count == 2
    assert not np.array_equal(first.vector, current.vector)


def test_a_missing_axis_cannot_train_its_output_row(tmp_path, monkeypatch):
    monkeypatch.setattr(crsm, "PERSIST_PATH", tmp_path / "crsm_state.json")
    monkeypatch.setattr(crsm, "_save_at_shutdown", lambda model: None)
    model = crsm.ContinuousRecurrentSelfModel()
    model.observe({"valence": 0.1})
    forecast = model._next_prediction[0]
    before = model._gru.Wo.copy()
    snapshot = model.observe({"valence": -0.99})
    assert snapshot is not None and snapshot.observed_axes == ("valence",)
    assert np.isclose(snapshot.prediction_error, (forecast + 0.99) ** 2)
    assert not np.array_equal(model._gru.Wo[0], before[0])
    assert np.array_equal(model._gru.Wo[1:], before[1:])


def test_small_repeatable_misses_improve_later_native_forecasts(tmp_path, monkeypatch):
    monkeypatch.setattr(crsm, "PERSIST_PATH", tmp_path / "crsm_state.json")
    monkeypatch.setattr(crsm, "_save_at_shutdown", lambda model: None)
    intact = crsm.ContinuousRecurrentSelfModel()
    disconnected = crsm.ContinuousRecurrentSelfModel()
    monkeypatch.setattr(disconnected._gru, "learn_prediction", lambda *_args: None)

    # Identical native readings. Every label arrives after the forecast it
    # scores. The control still advances its own hidden recurrence.
    for i in range(120):
        sample = {"valence": 0.22 + 0.04 * np.sin(i / 8.0)}
        trained = intact.observe(sample)
        control = disconnected.observe(sample)
        assert np.array_equal(trained.vector, control.vector)
        if control.prediction_error is not None:
            assert control.prediction_error < 0.15

    # Untrained inputs arrive only after this comparison forecast is made.
    comparison = {"valence": 0.19, "arousal": 0.13}
    weights_before = intact._gru.Wo[1:].copy()
    target = np.array(tuple(comparison.values()), dtype=np.float32)
    intact_error = np.mean((intact._next_prediction[:2] - target) ** 2)
    control_error = np.mean((disconnected._next_prediction[:2] - target) ** 2)
    assert intact_error < control_error
    assert np.array_equal(weights_before, disconnected._gru.Wo[1:])
    assert np.isclose(intact.observe(comparison).prediction_error, intact_error)


def test_recurrent_checkpoint_advances_only_after_a_write_acknowledgment(tmp_path, monkeypatch):
    path = tmp_path / "crsm_state.json"
    monkeypatch.setattr(crsm, "PERSIST_PATH", path)
    monkeypatch.setattr(crsm, "_save_at_shutdown", lambda model: None)
    model = crsm.ContinuousRecurrentSelfModel()
    model.observe({"valence": 0.3})
    write = crsm.atomic_write_text_behind

    with monkeypatch.context() as context:
        context.setattr(crsm, "atomic_write_text_behind", lambda *_args, **_kwargs: False)
        assert not model.save_if_advanced()
        assert model._saved_tick == 0

    assert crsm.atomic_write_text_behind is write
    assert model.save_if_advanced()
    assert model._saved_tick == 1
    assert json.loads(path.read_text())["tick_count"] == 1


def test_invalid_recurrent_weights_cannot_partially_restore_a_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "crsm_state.json"
    monkeypatch.setattr(crsm, "PERSIST_PATH", path)
    monkeypatch.setattr(crsm, "_save_at_shutdown", lambda model: None)
    baseline = crsm.ContinuousRecurrentSelfModel()
    model = crsm.ContinuousRecurrentSelfModel()
    model.observe({"valence": 0.3})
    assert model.save_if_advanced()
    data = json.loads(path.read_text())
    data["gru"]["Wz"][0][0] += 1.0
    data["gru"]["bo"] = []
    path.write_text(json.dumps(data))

    restored = crsm.ContinuousRecurrentSelfModel()

    assert restored._tick_count == 0
    assert np.array_equal(restored.hidden_state, baseline.hidden_state)
    assert np.array_equal(restored._gru.Wz, baseline._gru.Wz)
