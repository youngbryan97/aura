"""The heartbeat consumes the shared body's measured load."""

from dataclasses import replace
from time import monotonic, time
from types import SimpleNamespace

from core.affect.phenomenal_integration import PhenomenalIntegrator, _published_body_readings
from core.being.runtime import BeingRuntime
from core.runtime import service_registry
from core.state.aura_state import AuraState


def make_state(*, cpu=76.0, memory=59.0, stamp=None, cpu_seen=True, memory_seen=True):
    state = AuraState.default()
    observed_at = time() if stamp is None else stamp
    state.soma.hardware.update(cpu_usage=cpu, vram_usage=memory, cpu_sampled_at=observed_at,
                               memory_sampled_at=observed_at, cpu_observed=cpu_seen, memory_observed=memory_seen)
    return state


def sample(runtime, **measurements):
    return runtime.sample(make_state(**measurements), objective="measure live body pressure")


def register(monkeypatch, runtime, repository=None):
    resolve = service_registry.get_runtime_service
    services = {"being_runtime": runtime, "state_repository": repository}
    monkeypatch.setattr(service_registry, "get_runtime_service",
                        lambda name, default=None: services[name] if name in services else resolve(name, default))


def test_running_heartbeat_reads_both_pressures_from_the_shared_sample(monkeypatch):
    runtime = BeingRuntime()
    register(monkeypatch, runtime)
    integrator = PhenomenalIntegrator()
    observed = []
    step = integrator.engine.step

    def witnessed_step(**values):
        body = values["body"]
        observed.append((body.compute_pressure, body.memory_pressure))
        return step(**values)

    monkeypatch.setattr(integrator.engine, "step", witnessed_step)
    sample(runtime, cpu=76, memory=59)
    assert integrator._pulse_blocking(orchestrator=SimpleNamespace()) is not None
    sample(runtime, cpu=29, memory=59)
    assert integrator._pulse_blocking(orchestrator=SimpleNamespace()) is not None
    assert observed == [(0.76, 0.59), (0.29, 0.59)]


def test_real_zero_survives_but_missing_and_old_measurements_are_excluded(monkeypatch):
    runtime = BeingRuntime()
    register(monkeypatch, runtime)
    sample(runtime, cpu=0, memory=96, memory_seen=False)
    assert _published_body_readings() == {"compute_pressure": 0.0}
    sample(runtime, cpu=96, memory=70, stamp=time() - 600)
    assert _published_body_readings() == {"compute_pressure": 0.0}
    expired = BeingRuntime()
    register(monkeypatch, expired)
    sample(expired, cpu=96, memory=70, stamp=time() - 600)
    assert _published_body_readings() == {}
    frame = sample(runtime)
    register(monkeypatch, SimpleNamespace(last_now=replace(frame, monotonic_time=monotonic() - 600)))
    assert _published_body_readings() == {}


def test_unavailable_runtime_preserves_the_neutral_pressure_inputs(monkeypatch):
    register(monkeypatch, None)
    integrator = PhenomenalIntegrator()
    missing = integrator.collect_observations(SimpleNamespace())
    neutral = integrator.collect_observations()
    assert missing["compute_pressure"] == neutral["compute_pressure"]
    assert missing["memory_pressure"] == neutral["memory_pressure"]


def test_idle_heartbeat_can_use_a_body_measurement_without_a_conversation_sample(monkeypatch):
    raw = make_state(cpu=15, memory=90)
    repository = SimpleNamespace(cached_current=lambda: raw)
    register(monkeypatch, None, repository)
    assert _published_body_readings() == {"compute_pressure": 0.15, "memory_pressure": 0.9, "continuity": 1.0}


def test_newer_measurements_replace_only_the_channels_they_observed(monkeypatch):
    stamp = time() - 2
    runtime = BeingRuntime()
    sample(runtime, cpu=73, memory=65, stamp=stamp)
    raw = make_state(cpu=14, memory_seen=False, stamp=stamp + 1)
    repository = SimpleNamespace(cached_current=lambda: raw)
    register(monkeypatch, runtime, repository)
    assert _published_body_readings() == {"compute_pressure": 0.14, "memory_pressure": 0.65, "continuity": 1.0}


def test_one_failed_source_does_not_erase_another_source(monkeypatch):
    runtime = BeingRuntime()
    sample(runtime)

    def failed_read():
        raise RuntimeError("cached state unavailable")

    register(monkeypatch, runtime, SimpleNamespace(cached_current=failed_read))
    assert _published_body_readings() == {"compute_pressure": 0.76, "memory_pressure": 0.59}


def test_measured_load_changes_the_heartbeat_result_without_language_generation(monkeypatch):
    runtime = BeingRuntime()
    register(monkeypatch, runtime)
    sample(runtime, cpu=90, memory=90)
    strained = PhenomenalIntegrator()._pulse_blocking(orchestrator=SimpleNamespace())
    sample(runtime, cpu=10, memory=10)
    settled = PhenomenalIntegrator()._pulse_blocking(orchestrator=SimpleNamespace())
    assert strained is not None and settled is not None
    assert strained.free_energy != settled.free_energy
