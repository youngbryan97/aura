from pathlib import Path
from types import SimpleNamespace

import pytest


class DictContainer:
    def __init__(self, services=None, *, fail_names=None):
        self.services = services or {}
        self.fail_names = set(fail_names or ())

    def get(self, name, default=None):
        if name in self.fail_names:
            raise RuntimeError(f"{name} lookup failed")
        return self.services.get(name, default)


class HealthyFeedbackProcessor:
    def get_unhealthy_limbs(self, threshold=0.5):
        return []

    def detect_action_stagnation(self, window=10):
        return {"stagnant": False}


class FakePsutil:
    @staticmethod
    def cpu_percent(interval=0):
        return 17.5

    @staticmethod
    def virtual_memory():
        return SimpleNamespace(percent=42.0)

    @staticmethod
    def sensors_temperatures():
        return {"core": [SimpleNamespace(current=39.5)]}

    @staticmethod
    def sensors_battery():
        return SimpleNamespace(percent=88.0)


def test_proprioceptive_loop_degradation_audit_is_clean():
    from tools.audit_degradation import analyze_file

    assert analyze_file(Path("core/phases/proprioceptive_loop.py")) == []


@pytest.mark.asyncio
async def test_proprioception_marks_partial_sensor_loss_without_losing_body_schema(monkeypatch):
    import core.phases.proprioceptive_loop as proprioceptive_module
    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.runtime import generation_timing
    from core.state.aura_state import AuraState

    monkeypatch.setattr(generation_timing, "_latest", None)

    # The body reads its hardware through the one resource observer now, which
    # is the substitutable surface. Replacing `proprioceptive_module.psutil`
    # replaced a reader the loop no longer uses, so the fake was never
    # consulted and this asserted against the real machine.
    from core.runtime.resource_observation import (
        SimulatedResourceObserver,
        resource_observer_scope,
    )

    class ThermallyBlind(SimulatedResourceObserver):
        def thermal(self, *, max_age_s: float = 5.0):
            reason = "thermal bus unavailable"
            raise OSError(reason)

    observer = ThermallyBlind(
        scenario_id="partial-sensor-loss",
        cpu_percent=17.5,
        memory_percent=42.0,
    )
    monkeypatch.setattr(proprioceptive_module, "psutil", FakePsutil)
    stack = resource_observer_scope(observer)
    stack.__enter__()
    monkeypatch.setattr(
        proprioceptive_module, "_observer_scope_for_test", stack, raising=False
    )
    loop = ProprioceptiveLoop(
        DictContainer(
            {
                "feedback_processor": HealthyFeedbackProcessor(),
            }
        )
    )

    try:
        state = await loop.execute(AuraState.default())
    finally:
        stack.__exit__(None, None, None)

    assert state.soma.hardware["cpu_usage"] == 17.5
    assert state.soma.hardware["vram_usage"] == 42.0
    assert state.soma.hardware["temperature_available"] is False
    assert state.soma.latency["token_velocity_available"] is False
    assert "token_velocity" not in state.soma.latency
    assert state.soma.hardware["proprioceptive_status"] == "degraded"
    assert set(state.soma.hardware["proprioceptive_degraded_channels"]) >= {
        "thermal_sensor",
    }


@pytest.mark.asyncio
async def test_proprioception_reads_worker_throughput_without_router_calls(monkeypatch):
    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.runtime import generation_timing
    from core.state.aura_state import AuraState

    monkeypatch.setattr(generation_timing, "_latest", None)
    generation_timing.record_foreground_generation_timing(
        model="test-model", request_id="test-generation",
        performance={"generation_tokens": 80, "generation_tps": 18.75},
    )
    phase = ProprioceptiveLoop(DictContainer({"feedback_processor": HealthyFeedbackProcessor()}))
    state = await phase.execute(AuraState.default())
    assert state.soma.latency["token_velocity_available"] is True
    assert state.soma.latency["token_velocity"] == 18.75
    assert state.soma.latency["token_velocity_sampled_at"] == generation_timing.latest_foreground_generation_timing().observed_at


@pytest.mark.asyncio
async def test_proprioception_surfaces_motor_and_stagnation_causally(monkeypatch):
    import core.phases.proprioceptive_loop as proprioceptive_module
    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.state.aura_state import AuraState

    class MotorCortex:
        def drain_pending_reports(self):
            return [
                SimpleNamespace(
                    success=False,
                    latency_ms=12.0,
                    handler_name="screen",
                    result_summary="capture timeout",
                )
            ]

    class StagnantFeedbackProcessor(HealthyFeedbackProcessor):
        def get_unhealthy_limbs(self, threshold=0.5):
            return ["screen_capture"]

        def detect_action_stagnation(self, window=10):
            return {
                "stagnant": True,
                "failure_rate": 0.8,
                "loop_detected": True,
                "loop_length": 3,
                "degraded_limbs": [{"name": "screen_capture"}],
                "recent_outcomes": [
                    {"action": "screenshot", "outcome": "timeout"},
                    {"action": "screenshot", "outcome": "timeout"},
                ],
            }

    monkeypatch.setattr(proprioceptive_module, "psutil", FakePsutil)
    loop = ProprioceptiveLoop(
        DictContainer(
            {
                "feedback_processor": StagnantFeedbackProcessor(),
                "motor_cortex": MotorCortex(),
            }
        )
    )

    state = await loop.execute(AuraState.default())

    assert state.soma.hardware["motor_cortex_actions"] == 1
    assert state.soma.hardware["motor_cortex_failures"] == 1
    assert state.soma.hardware["unhealthy_limb_count"] == 1
    assert state.soma.hardware["action_stagnation"] is True
    assert state.soma.hardware["action_stagnation_available"] is True
    assert any(
        isinstance(item, dict)
        and item.get("metadata", {}).get("type") == "proprioceptive_percept"
        for item in state.cognition.working_memory
    )


@pytest.mark.asyncio
async def test_autonomic_reflex_failures_are_causal_not_fatal():
    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.state.aura_state import AuraState

    class BrokenInhibition:
        async def inhibit(self, subsystem, *, duration, reason):
            failure = f"{subsystem} cannot be inhibited"
            raise RuntimeError(failure)

    state = AuraState.default()
    state.soma.hardware["cpu_usage"] = 95.0
    loop = ProprioceptiveLoop(
        DictContainer(
            {
                "inhibition_manager": BrokenInhibition(),
                "qualia_synthesizer": SimpleNamespace(q_vector=[0, 0, 0, 0, 0, 0.95]),
                "homeostasis": SimpleNamespace(integrity=0.1),
            }
        )
    )

    await loop._autonomic_reflex_check(state)

    assert state.soma.hardware["autonomic_reflex_degraded"] is True
    assert "autonomic_reflex" in state.soma.hardware["proprioceptive_degraded_channels"]


@pytest.mark.asyncio
async def test_platform_heat_reaches_homeostasis_and_the_world_model_in_its_actual_units():
    import threading

    from core.being.aura_now import BodyState
    from core.consciousness.selfhood_tick import read_body_budget
    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope
    from core.runtime.thermal import body_temperature_c
    from core.soma.resilience_engine import ResilienceEngine
    from core.state.aura_state import AuraState

    body = ResilienceEngine()
    phase = ProprioceptiveLoop(DictContainer({"soma": body, "feedback_processor": HealthyFeedbackProcessor()}))
    loop_thread = threading.get_ident()

    class ObservedHost(SimulatedResourceObserver):
        def memory(self, *, root_pid=None, include_process_tree=True):
            assert threading.get_ident() != loop_thread
            assert not include_process_tree
            return super().memory(root_pid=root_pid, include_process_tree=include_process_tree)

    observer = ObservedHost(cpu_percent=1.0, memory_percent=2.0, thermal_level=3)

    with resource_observer_scope(observer):
        state = await phase.execute(AuraState.default())

    assert state.soma.hardware["thermal_level"] == 3
    assert state.soma.hardware["thermal_source"] == "simulated"
    assert body_temperature_c(state.soma.hardware) is None
    assert body._resource_snapshot()["thermal_load"] == 1.0
    assert read_body_budget(state)["thermal_stress"] == 1.0
    assert BodyState.from_aura_state(state).thermal_pressure == 1.0
    from core.world_model.observe_cycle import observation_of

    assert observation_of(state)[5] == 1.0


def test_load_reaches_the_body_each_time_and_alerts_only_when_observed_limits_rise():
    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.soma.resilience_engine import ResilienceEngine
    from core.state.aura_state import AuraState

    body = ResilienceEngine()
    phase = ProprioceptiveLoop(DictContainer({"soma": body}))
    state = AuraState.default()
    hardware = state.soma.hardware
    hardware.update(cpu_usage=18.0, cpu_observed=True, memory_observed=True)

    def see_ram(percent, *, observed=True):
        hardware.update(ram_usage=percent, memory_observed=observed)
        phase._report_host(state, state.soma)
        return [item["limits"] for item in state.world.recent_percepts if item.get("source") == "host_resources"]

    assert see_ram(42.0) == []
    assert see_ram(85.0) == [{"memory": 1}]
    for load in (85.0, 87.0, 88.0):
        assert see_ram(load) == [{"memory": 1}]
        assert body.get_body_snapshot()["soma"]["ram_pressure"] == pytest.approx(load / 100)
    assert see_ram(0.0, observed=False) == [{"memory": 1}]
    assert body.get_body_snapshot()["soma"]["ram_pressure"] == pytest.approx(0.88)
    assert see_ram(89.0) == [{"memory": 1}]
    assert see_ram(94.0) == [{"memory": 1}, {"memory": 2}]
    assert see_ram(42.0) == [{"memory": 1}, {"memory": 2}]
    assert see_ram(85.0) == [{"memory": 1}, {"memory": 2}, {"memory": 1}]


async def test_her_bodys_load_is_the_work_that_competes_with_her(monkeypatch):
    """The machine at 80% with 5% of it competing with her: her body carries the 5%. Work at a lower priority yields to
    her (core/runtime/cpu_sampler.py), and what affect, the workspace and executive closure read as her load is this."""
    from dataclasses import replace

    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope
    from core.state.aura_state import AuraState

    class MostlyYielding(SimulatedResourceObserver):
        def compute(self, *args, **kwargs):
            return replace(super().compute(*args, **kwargs), cpu_percent_competing=5.0)

    with resource_observer_scope(MostlyYielding(scenario_id="yielding-work", cpu_percent=80.0, memory_percent=40.0)):
        state = await ProprioceptiveLoop(DictContainer({"feedback_processor": HealthyFeedbackProcessor()})).execute(
            AuraState.default())
    assert state.soma.hardware["cpu_usage"] == 5.0
