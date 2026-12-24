"""The sensory loop and the heartbeat advance one experience history."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event as Signal
from types import SimpleNamespace

from core.affect.phenomenal_integration import PhenomenalIntegrator
from core.container import ServiceContainer
from core.perception.perceptual_pump import PerceptualFrame, PerceptualPump
from core.phenomenal_substrate.experience_engine import PhenomenalEngine
from core.phenomenal_substrate.types import Event, RuntimeBody
from core.providers.consciousness_provider import register_consciousness_services


def test_sensor_frame_and_heartbeat_use_the_registered_engine(monkeypatch):
    factories = {}

    def register(name, factory, **_):
        factories[name] = factory

    monkeypatch.setattr(PhenomenalIntegrator, "_instance", None)
    register_consciousness_services(SimpleNamespace(register=register))
    engine = factories["phenomenal_engine"]()
    integrator = PhenomenalIntegrator._sync_instance()
    assert integrator.engine is engine and factories["phenomenal_engine"]() is engine

    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None:
                        engine if name == "phenomenal_engine" else default)
    engine.set_agency(0.93)
    pump = PerceptualPump()
    pump._inject_into_substrate_sync(PerceptualFrame(frame_id=17))

    heard = engine.last_state
    assert heard is not None and heard.t == 1
    assert integrator.get_last_state() is heard
    heartbeat = integrator._pulse_blocking(orchestrator=SimpleNamespace())
    assert heartbeat is not None and heartbeat.t == 2
    assert integrator.get_last_state() is engine.last_state is heartbeat
    assert engine._self_signals["agency"] == 0.93


def test_sensor_and_heartbeat_steps_cannot_overlap_inside_the_same_engine(monkeypatch):
    engine = PhenomenalEngine()
    started_first, second_requested, inside_second, release_first = (Signal() for _ in range(4))
    step = engine._step

    def held_step(body, event, person_key, recurrent_cycles):
        if event.label == "first":
            started_first.set()
            assert release_first.wait(3)
        else:
            inside_second.set()
        return step(body, event, person_key, recurrent_cycles)

    def follow():
        second_requested.set()
        return engine.step(RuntimeBody(), Event(label="second", source="heartbeat"))

    monkeypatch.setattr(engine, "_step", held_step)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(engine.step, RuntimeBody(), Event(label="first", source="sensors"))
        try:
            assert started_first.wait(3)
            second = workers.submit(follow)
            assert second_requested.wait(3)
            assert not inside_second.wait(0.05)
        finally:
            release_first.set()
        assert first.result(timeout=3).t == 1
        assert second.result(timeout=3).t == 2
        assert engine.last_state.t == 2
