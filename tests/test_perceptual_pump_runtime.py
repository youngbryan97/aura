from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from core.container import ServiceContainer
from core.perception.multimodal_sync import Modality
from core.perception.perceptual_pump import (
    AudioState,
    PerceptualFrame,
    PerceptualPump,
    ScreenState,
    SystemState,
    UserState,
    _collect_screen_state,
    frame_to_runtime_body,
)
from core.world_state import WorldState


class _CompletedProcess:
    def __init__(self, stdout: str):
        self.returncode = 0
        self.stdout = stdout


@pytest.mark.parametrize(("sample", "energy", "voice"), (
    ({"transcript": "recorded words"}, None, None),
    ({"rms": 0.8}, 0.8, None),
    ({"vad": True}, None, True),
    ({"rms": 0.0, "vad": False}, 0.0, False),
))
def test_audio_fusion_preserves_independently_observed_channels(monkeypatch, sample, energy, voice):
    import time

    from core.perception import perceptual_pump as module

    monkeypatch.setattr(module, "_read_sensor_snapshot",
                        lambda *_args, **_kwargs: (sample, time.time_ns(), time.monotonic_ns()))
    audio = module._collect_audio_state()
    assert audio.available
    direct = PerceptualFrame(audio=audio)
    assert direct.observed_audio_energy == energy
    assert direct.observed_voice_activity is voice
    pump = PerceptualPump()
    pump._ingest_audio_state(audio)
    fused = PerceptualFrame(audio=audio, fusion=pump._synchronizer.fuse("audio-missingness"))
    assert fused.observed_audio_energy == energy
    assert fused.observed_voice_activity is voice
    assert fused.fusion.has_usable(Modality.AUDIO) is (energy is not None or voice is not None)
    assert fused.fusion.has_usable(Modality.SPEECH) is ("transcript" in sample)


def test_sensor_sequence_and_occurrence_are_bound_to_the_instrument_stream():
    import time

    from core.perception.multimodal_sync import PerceptualClaim

    pump = PerceptualPump()
    wall, monotonic = time.time(), time.monotonic_ns()
    for modality, instrument, value in (
        (Modality.VISION, "sensor-a", 1),
        (Modality.SPATIAL, "sensor-a", 1),
        (Modality.VISION, "sensor-b", 2),
    ):
        pump._ingest_event(
            modality=modality, source=instrument, observed_at=wall, observed_monotonic_ns=monotonic,
            summary="measured panel state", confidence=0.9,
            claims=(PerceptualClaim("panel.position", value, 1.0),), acquisition_id=instrument,
        )
    frame = pump._synchronizer.fuse("panel")
    belief = frame.belief("panel.position")
    assert frame.late_events == 0
    assert belief.status == "contested"
    assert len(set(belief.supporting_event_ids)) == 3


def test_screen_state_probe_uses_read_only_subprocess_gateway(monkeypatch) -> None:
    import core.perception.perceptual_pump as pump_mod

    calls = []

    class Gateway:
        def run(self, argv, **kwargs):
            calls.append((argv, kwargs))
            if "frontmost" in argv[-1]:
                return _CompletedProcess("Notes\n")
            return _CompletedProcess("Aura Journal\n")

    monkeypatch.setattr(
        "core.runtime.subprocess_gateway.get_subprocess_gateway",
        lambda: Gateway(),
    )
    monkeypatch.setattr(pump_mod, "_collect_native_screen_state", lambda: None)

    state = _collect_screen_state("")

    assert state.active_app == "Notes"
    assert state.window_title == "Aura Journal"
    assert state.screen_changed is True
    assert state.change_magnitude == 0.3
    assert [call[1]["source"] for call in calls] == [
        "perceptual_pump.screen.app",
        "perceptual_pump.screen.title",
    ]
    assert all(call[1]["read_only"] is True for call in calls)


def test_screen_state_probe_uses_native_frontmost_metadata_before_subprocess(monkeypatch) -> None:
    import core.perception.perceptual_pump as pump_mod

    class Gateway:
        def __init__(self):
            self.calls = []

        def run(self, *_args, **_kwargs):
            self.calls.append((_args, _kwargs))
            raise AssertionError("native screen probe should avoid AppleScript subprocess")

    gateway = Gateway()
    monkeypatch.setattr(
        "core.runtime.subprocess_gateway.get_subprocess_gateway",
        lambda: gateway,
    )
    monkeypatch.setattr(
        pump_mod,
        "_collect_native_screen_state",
        lambda: ScreenState(active_app="Google Chrome", window_title="Climate News"),
    )

    state = _collect_screen_state("")

    assert state.active_app == "Google Chrome"
    assert state.window_title == "Climate News"
    assert state.screen_changed is True
    assert state.change_magnitude == 0.3


def test_perceptual_frame_maps_into_runtime_body_observed_vector() -> None:
    frame = PerceptualFrame(
        frame_id=7,
        screen=ScreenState(
            active_app="Notes",
            window_title="Aura Journal",
            content_hash="abc123",
            screen_changed=True,
            change_magnitude=0.65,
        ),
        audio=AudioState(
            rms_energy=0.42,
            voice_activity=True,
            transcript_snippet="Hey Aura",
            transcript_changed=True,
        ),
        system=SystemState(
            cpu_percent=35.0,
            memory_percent=45.0,
            thermal_pressure=0.10,
            battery_percent=85.0,
            battery_charging=True,
        ),
        user=UserState(idle_seconds=2.0, presence=0.95),
    )

    body = frame_to_runtime_body(frame)
    observed = body.observed_vector()

    assert body.screen_novelty == 0.65
    assert body.audio_energy == 0.42
    assert body.voice_present is True
    assert body.foreground_app_familiar == 0.8
    assert observed["screen_novelty"] == 0.65
    assert observed["audio_energy"] == 0.42
    assert observed["voice_present"] == 1.0
    assert observed["app_familiarity"] == 0.8


def test_perceptual_pump_updates_world_state_with_grounded_frame() -> None:
    ServiceContainer.clear()
    world = WorldState()
    ServiceContainer.register_instance("world_state", world, required=False)
    pump = PerceptualPump()
    frame = PerceptualFrame(
        frame_id=1,
        screen=ScreenState(
            active_app="Google Chrome",
            window_title="Climate news",
            content_hash="hash-1",
            screen_changed=True,
            change_magnitude=1.0,
        ),
        audio=AudioState(
            rms_energy=0.31,
            voice_activity=True,
            transcript_snippet="Open a few articles",
            transcript_changed=True,
        ),
        system=SystemState(
            cpu_percent=22.5,
            memory_percent=51.0,
            thermal_pressure=0.08,
            thermal_observed=True,
            battery_percent=91.0,
            battery_charging=True,
            battery_observed=True,
            available=True,
        ),
        user=UserState(idle_seconds=1.0, presence=1.0),
    )

    try:
        pump._update_world_state(frame)

        assert world.active_foreground_app == "Google Chrome"
        assert world.active_window_title == "Climate news"
        assert world.screen_content_hash == "hash-1"
        assert world.ambient_audio_level == 0.31
        assert world.voice_activity_detected is True
        assert world.last_voice_activity_at == frame.audio.timestamp
        assert world.last_voice_transcript == "Open a few articles"
        assert world.last_voice_transcript_at == frame.audio.timestamp
        assert world.last_audio_source_assessment["source"] == "perceptual_pump_audio"
        assert world.last_audio_source_assessment["transcript_changed"] is True
        assert world.cpu_percent == 22.5
        assert world.memory_percent == 51.0
        assert world.thermal_pressure == 0.08
        descriptions = [event["description"] for event in world.get_salient_events()]
        assert "App switched to Google Chrome" in descriptions
        assert "Voice detected: Open a few articles" in descriptions
    finally:
        ServiceContainer.clear()


def test_perceptual_pump_tick_fuses_modalities_and_publishes_reconciled_beliefs(
    monkeypatch,
) -> None:
    import asyncio

    world = WorldState()
    ServiceContainer.clear()
    ServiceContainer.register_instance("world_state", world, required=False)
    pump = PerceptualPump()
    pump._frame_count = 9

    monkeypatch.setattr(pump, "_cognitive_load_throttle_active", lambda: False)
    monkeypatch.setattr(
        "core.perception.perceptual_pump._collect_screen_state",
        lambda _prev: ScreenState(
            active_app="Google Chrome",
            window_title="Aura verification",
            content_hash="ocr-digest",
            screen_changed=True,
            change_magnitude=0.8,
            available=True,
            source="unit_screen",
            confidence=0.95,
            missing_reason=None,
        ),
    )
    monkeypatch.setattr(
        "core.perception.perceptual_pump._collect_audio_state",
        lambda: AudioState(
            rms_energy=0.3,
            voice_activity=True,
            transcript_snippet="private spoken request",
            transcript_full="private spoken request",
            transcript_changed=True,
            available=True,
            source="unit_audio",
            confidence=0.90,
            missing_reason=None,
        ),
    )
    monkeypatch.setattr(
        "core.perception.perceptual_pump._collect_system_state",
        lambda: SystemState(
            cpu_percent=21.0,
            memory_percent=42.0,
            thermal_pressure=0.05,
            battery_percent=90.0,
            battery_charging=True,
            available=True,
            source="unit_system",
            confidence=0.99,
            missing_reason=None,
        ),
    )
    monkeypatch.setattr(
        "core.perception.perceptual_pump._collect_user_state",
        lambda: UserState(
            idle_seconds=1.0,
            presence=1.0,
            available=True,
            source="unit_user",
            confidence=0.8,
            missing_reason=None,
        ),
    )

    try:
        asyncio.run(pump._tick())

        frame = pump.latest_frame
        assert frame is not None and frame.fusion is not None
        assert frame.fusion.missing == {}
        assert frame.fusion.has_usable(Modality.VISION) is True
        assert frame.fusion.has_usable(Modality.SPEECH) is True
        assert frame.fusion.confidence > 0.65
        assert world.get_belief("perception.fusion_confidence") == frame.fusion.confidence
        assert world.get_belief("perception.device.cpu_percent") == 21.0
        assert world.last_audio_source_assessment["visual_speech_evidence"] is False

        status_text = repr(pump.get_status())
        assert "private spoken request" not in status_text
        assert "audio_transcript_not_visual_speech" in status_text
    finally:
        ServiceContainer.clear()


def test_resident_pump_delivers_new_device_readings_without_sampling_the_desk(monkeypatch):
    from core.perception import perceptual_pump as module
    from core.world_model.unified_world_model import UnifiedWorldModel

    pump = module.PerceptualPump(collect_ambient=False)
    projections = []
    services = {
        "conscious_substrate": SimpleNamespace(inject_perceptual_frame=projections.append),
        "world_state": SimpleNamespace(active_foreground_app="Existing app", thermal_pressure=0.7),
        "unified_world_model": UnifiedWorldModel(),
    }

    def no_new_sensor(*args):
        raise AssertionError("resident pump must use producers that already own their sensors")

    monkeypatch.setattr(module.ServiceContainer, "get", lambda name, default=None: services.get(name, default))
    monkeypatch.setattr(module, "_collect_screen_state", no_new_sensor)
    monkeypatch.setattr(module, "_collect_audio_state", no_new_sensor)
    monkeypatch.setattr(module, "_collect_user_state", no_new_sensor)
    monkeypatch.setattr(module, "_collect_system_state", lambda: module.SystemState(
        cpu_percent=31, memory_percent=47, available=True, missing_reason=None, confidence=0.98,
    ))

    async def tick():
        for _ in range(6):
            await pump._tick()

    asyncio.run(tick())
    assert projections == [{"cpu_percent": 31, "memory_percent": 47}]
    assert services["world_state"].active_foreground_app == "Existing app"
    assert services["world_state"].thermal_pressure == 0.7
    assert services["world_state"].memory_percent == 47
    prediction = services["unified_world_model"].query("device_prediction")["result"]
    assert prediction["samples"] == 1
    assert prediction["channels"]["memory_percent"]["observed"] == 0.47
    assert "thermal" not in prediction["channels"]


def test_reopening_sensor_sidecars_cannot_refresh_recorded_speech_or_ocr(tmp_path, monkeypatch):
    import json
    import os

    from core.perception import perceptual_pump as module
    from core.perception.multimodal_sync import MissingReason, Modality, MultimodalSynchronizer

    wall = 1_700_000_000_000_000_000
    second = 1_000_000_000
    clocks = [wall + second, 101 * second]
    monkeypatch.setattr(module, "_SENSORY_SIDECARS", tmp_path)
    monkeypatch.setattr(module.time, "time_ns", lambda: clocks[0])
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: clocks[1])
    for name, reading in (
        ("sensory_audio.json", {"rms": .4, "vad": True, "transcript": "a previous observation"}),
        ("sensory_vision.json", {"ocr_text": "earlier window"}),
    ):
        path = tmp_path / name
        path.write_text(json.dumps({**reading, "observed_unix_ns": wall}), encoding="utf-8")
        os.utime(path, ns=(wall + second // 2, wall + second // 2))

    pump = PerceptualPump()
    pump._synchronizer = MultimodalSynchronizer(
        monotonic_clock=lambda: clocks[1], wall_clock=lambda: clocks[0] / second,
    )
    for offset in (1, 3, 7, 9):
        clocks[:] = [wall + offset * second, (100 + offset) * second]
        audio = module._collect_audio_state()
        assert audio.available == (offset < 8)
        if audio.available:
            assert audio.timestamp == wall / second
            assert audio.acquisition_id == f"perceptual_pump.audio:{wall}"
        pump._ingest_audio_state(audio)
        frame = pump._synchronizer.fuse(f"frame-{offset}")
        assert frame.has_usable(Modality.AUDIO) == (offset == 1)
        assert frame.has_usable(Modality.SPEECH) == (offset < 8)
        if offset in (3, 7):
            assert frame.missing[Modality.AUDIO] == MissingReason.STALE

    monkeypatch.setattr(module, "_collect_native_screen_state", lambda: ScreenState(
        active_app="Current window", available=True, confidence=.9,
    ))
    screen = module._collect_screen_state("")
    assert screen.timestamp == clocks[0] / second
    assert screen.text_observed_at == wall / second
    assert screen.source != "screen_observer_ocr"
    pump._ingest_screen_state(screen)
    frame = pump._synchronizer.fuse("fresh-window-with-older-text")
    assert frame.has_usable(Modality.VISION) and frame.has_usable(Modality.TEXT)
    assert frame.observations[Modality.TEXT].observed_at < frame.observations[Modality.VISION].observed_at
    assert frame.observations[Modality.TEXT].acquisition_id != frame.observations[Modality.VISION].acquisition_id


def test_a_contested_projection_withdraws_its_own_world_belief(monkeypatch):
    from time import monotonic_ns, time

    from core.perception.multimodal_sync import (
        Calibration,
        MultimodalSynchronizer,
        PerceptualClaim,
        PerceptualEvent,
    )

    world = WorldState()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: world if name == "world_state" else default)
    pump = PerceptualPump()
    observed_at, clock = time(), monotonic_ns()
    screen = ScreenState(active_app="Drawing", available=True, timestamp=observed_at, monotonic_ns=clock)
    key = "screen.active_app"
    calibration = Calibration("calibrated test readers", status="valid", reliability=1.0)
    first = PerceptualEvent(
        "image", Modality.VISION, "first_reader", 1, observed_at, clock, "window observed", .95,
        claims=(PerceptualClaim(key, "Drawing", 1.0), PerceptualClaim("screen.domain", "drawing", 1.0)),
        calibration=calibration, acquisition_id=f"perceptual_pump.screen:{clock}",
    )
    assert pump._synchronizer.ingest(first).accepted
    fusion = pump._synchronizer.fuse("before-disagreement")
    pump._update_world_state(PerceptualFrame(screen=screen, fusion=fusion))
    assert world.active_foreground_app == "Drawing"
    assert world.get_belief(f"perception.{key}") == "Drawing"

    world.active_foreground_app = "Another active reader's result"
    world.set_belief("perception.screen.domain", "another source's result", source="other verified owner")
    second = PerceptualEvent(
        "spatial", Modality.SPATIAL, "second_reader", 1, observed_at, clock, "window observed", .95,
        claims=(PerceptualClaim(key, "Catalog", 1.0), PerceptualClaim("screen.domain", "collection", 1.0)),
        calibration=calibration, acquisition_id="independent read",
    )
    assert pump._synchronizer.ingest(second).accepted
    fusion = pump._synchronizer.fuse("after-disagreement")
    pump._update_world_state(PerceptualFrame(screen=screen, fusion=fusion))
    assert not fusion.supports_acquisition(Modality.VISION, key, first.acquisition_id)
    assert world.active_foreground_app == "Another active reader's result"
    assert world.get_belief(f"perception.{key}") is None
    assert world.get_belief("perception.screen.domain") == "another source's result"

    # If this pump is still the owner, stale observations must disappear
    # from the simpler fields that voice and planning read directly.
    screen = ScreenState(
        active_app="Drawing", window_title="First sketch", content_hash="sketch-digest",
        available=True, timestamp=observed_at, monotonic_ns=clock,
        source="unit_screen", confidence=0.98, missing_reason=None,
    )
    fresh_pump = PerceptualPump()
    fresh_pump._ingest_screen_state(screen)
    fusion = fresh_pump._synchronizer.fuse("supported-window")
    fresh_pump._update_world_state(PerceptualFrame(screen=screen, fusion=fusion))
    assert (world.active_foreground_app, world.active_window_title, world.screen_content_hash) == (
        "Drawing", "First sketch", "sketch-digest",
    )
    missing = MultimodalSynchronizer().fuse("no-current-window")
    fresh_pump._update_world_state(PerceptualFrame(screen=screen, fusion=missing))
    assert (world.active_foreground_app, world.active_window_title, world.screen_content_hash) == ("", "", "")


def test_contested_audio_stays_out_of_affect_substrate_and_timing(monkeypatch):
    from dataclasses import replace
    from time import monotonic_ns, time

    from core.perception.multimodal_sync import Calibration, PerceptualClaim, PerceptualEvent
    from core.runtime.timescale_bridge import TimescaleBridge

    bodies, projections = [], []

    def step(body, event, recurrent_cycles):
        bodies.append((body, event))
        return SimpleNamespace(valence=0.2, arousal=0.3)

    services = {
        "phenomenal_engine": SimpleNamespace(step=step),
        "conscious_substrate": SimpleNamespace(inject_perceptual_frame=projections.append),
    }
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: services.get(name, default))
    pump = PerceptualPump(collect_ambient=True)
    bridge = TimescaleBridge(sample_interval_s=0)
    audio = AudioState(
        timestamp=time(), monotonic_ns=monotonic_ns(), available=True,
        confidence=0.9, missing_reason=None, source="meter", rms_energy=0.31, voice_activity=True,
    )
    pump._ingest_audio_state(audio)

    def send_frame(label):
        frame = PerceptualFrame(audio=audio, fusion=pump._synchronizer.fuse(label))
        pump._inject_into_substrate_sync(frame)
        bridge.ingest_perceptual_frame(frame)
        return frame

    clear = send_frame("supported")
    assert clear.observed_voice_activity is True
    assert bodies[-1][0].audio_energy == 0.31
    assert projections[-1]["voice_activity"] == 1.0
    assert bridge.get_status()["latest_observation"]["voice_activity"] is True
    replaced = replace(clear, audio=replace(audio, rms_energy=0.8, voice_activity=False))
    assert replaced.observed_audio_energy == 0.31 and replaced.observed_voice_activity is True
    rival = PerceptualEvent(
        "another_audio_meter", Modality.SPEECH, "independent meter", 1, audio.timestamp, audio.monotonic_ns,
        "audio activity observed", 0.9,
        claims=(PerceptualClaim("audio.voice_activity", False, 0.92),
                PerceptualClaim("audio.rms_energy", 0.12, 0.85)),
        calibration=Calibration("independent test meter", status="unknown", reliability=0.78),
        acquisition_id="independent recording",
    )
    assert pump._synchronizer.ingest(rival).accepted
    contested = send_frame("contested")
    assert contested.fusion.has_usable(Modality.AUDIO)
    assert contested.observed_voice_activity is None and contested.observed_audio_energy is None
    body, event = bodies[-1]
    assert body.audio_energy == 0.0 and body.voice_present is False
    assert event.affiliation < bodies[0][1].affiliation
    assert event.novelty < bodies[0][1].novelty
    assert "voice_activity" not in projections[-1]
    assert bridge.get_status()["latest_observation"]["voice_activity"] is None


@pytest.mark.asyncio
async def test_only_an_observed_app_switch_is_recorded_as_one(monkeypatch):
    from core.perception import perceptual_pump as module

    world = WorldState()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: world if name == "world_state" else default)
    pump = PerceptualPump(collect_ambient=True)
    monkeypatch.setattr(pump, "_cognitive_load_throttle_active", lambda: False)
    monkeypatch.setattr(pump, "SCREEN_EVERY_N", 1)
    monkeypatch.setattr(pump, "AUDIO_EVERY_N", 100)
    monkeypatch.setattr(pump, "USER_EVERY_N", 100)
    monkeypatch.setattr(pump, "SUBSTRATE_INJECT_EVERY_N", 100)
    monkeypatch.setattr(module, "_collect_system_state", SystemState)
    captures = iter([
        ("Editor", "First draft", "a"), ("Editor", "First draft", "b"),
        ("Editor", "Second draft", "b"), ("Archive", "Saved drafts", "b"),
    ])

    def collect(previous_hash):
        app, title, content_hash = next(captures)
        return ScreenState(
            active_app=app, window_title=title, content_hash=content_hash, text_observed_at=None,
            text_changed=(content_hash != previous_hash) if previous_hash else None,
            available=True, source="test window sensor", confidence=0.95, missing_reason=None,
        )

    monkeypatch.setattr(module, "_collect_screen_state", collect)

    for expected in (None, 1.0, 0.3, 0.3):
        await pump._tick()
        assert pump.latest_frame.observed_screen_novelty == expected

    events = [event["description"] for event in world.get_salient_events()]
    assert [event for event in events if event.startswith("App switched")] == ["App switched to Archive"]


def test_device_prediction_learns_on_later_acquisitions_and_keeps_missing_open():
    from math import isclose

    from core.world_model.unified_world_model import UnifiedWorldModel

    model = UnifiedWorldModel()

    def reading():
        return model.query("device_prediction")["result"]["channels"]["load"]

    for step in range(1, 8):
        model.observe_device(step, "acquisition", {"load": 0.2 if step % 2 else 0.8})
    paired = reading()
    assert paired["paired_forecasts"] == 4
    assert paired["fit_mean_absolute_error"] < paired["persistence_mean_absolute_error"]
    assert paired["model"] == "increment_regression"
    assert isclose(paired["expected_next_acquisition"], 0.8)

    model.observe_device(7, "acquisition", {"load": 0.5})
    assert reading() == paired

    model.observe_device(8, "acquisition", {})
    assert reading()["expected_next_acquisition"] is None
    model.observe_device(9, "acquisition", {"load": 0.0})
    assert reading()["observed"] == 0.0
    assert reading()["paired_forecasts"] == 4

    model.observe_device(10, "replacement", {"load": 0.5})
    assert reading()["paired_forecasts"] == 0
    assert reading()["fit_residual"] is None


def test_screen_probe_timeout_does_not_propagate_and_sets_backoff(monkeypatch) -> None:
    import subprocess

    import core.perception.perceptual_pump as pump_mod

    monkeypatch.setattr(pump_mod, "_LAST_SCREEN_PROBE_TIMEOUT_AT", 0.0)
    degradation_calls = []
    monkeypatch.setattr(
        pump_mod,
        "record_degradation",
        lambda *args, **kwargs: degradation_calls.append((args, kwargs)),
    )

    class HangingGateway:
        def __init__(self):
            self.calls = 0
            self.kwargs = []

        def run(self, argv, **kwargs):
            self.calls += 1
            self.kwargs.append(kwargs)
            raise subprocess.TimeoutExpired(cmd=argv, timeout=kwargs.get("timeout"))

    gateway = HangingGateway()
    monkeypatch.setattr(
        "core.runtime.subprocess_gateway.get_subprocess_gateway",
        lambda: gateway,
    )
    monkeypatch.setattr(pump_mod, "_collect_native_screen_state", lambda: None)

    # A hung osascript must yield an empty state, not an exception — a
    # TimeoutExpired here killed the entire pump task in live runtime.
    state = _collect_screen_state("")
    assert state.active_app == ""
    assert gateway.calls == 1
    assert gateway.kwargs[0]["timeout"] == pump_mod._SCREEN_PROBE_TIMEOUT_S
    assert degradation_calls
    assert degradation_calls[-1][1]["severity"] == "warning"
    assert degradation_calls[-1][1]["enforce_failure_policy"] is False
    assert "backed off" in degradation_calls[-1][1]["action"]

    # Backoff: the next collection skips the subprocess entirely.
    state = _collect_screen_state("")
    assert gateway.calls == 1
    assert pump_mod._LAST_SCREEN_PROBE_TIMEOUT_AT > 0.0


def test_pump_runtime_errors_cover_subprocess_failures() -> None:
    import subprocess

    from core.perception.perceptual_pump import _PUMP_RUNTIME_ERRORS

    assert issubclass(subprocess.TimeoutExpired, _PUMP_RUNTIME_ERRORS)


def test_throttle_stretches_subprocess_sensor_cadence(monkeypatch) -> None:
    import asyncio

    pump = PerceptualPump()
    screen_calls = []

    async def _run() -> None:
        monkeypatch.setattr(pump, "_cognitive_load_throttle_active", lambda: True)
        monkeypatch.setattr(
            "core.perception.perceptual_pump._collect_screen_state",
            lambda prev: screen_calls.append(prev) or ScreenState(),
        )
        # SCREEN_EVERY_N ticks would normally trigger a screen probe;
        # under throttle it must not.
        for _ in range(pump.SCREEN_EVERY_N):
            await pump._tick()
        assert screen_calls == []

        # At the throttled cadence the probe still happens — perception
        # slows down under load, it never stops.
        for _ in range(pump.SCREEN_EVERY_N * (pump.THROTTLED_MULTIPLIER - 1)):
            await pump._tick()
        assert len(screen_calls) == 1

    asyncio.run(_run())


def test_throttle_reads_foreground_inference_lane(monkeypatch) -> None:
    pump = PerceptualPump()

    class Gate:
        def get_conversation_status(self):
            return {"foreground_owned": True, "active_generations": 1}

    ServiceContainer.register_instance("inference_gate", Gate(), required=False)
    try:
        assert pump._cognitive_load_throttle_active() is True
    finally:
        ServiceContainer.clear()


def test_throttle_uses_lightweight_foreground_probe_without_full_lane_status(monkeypatch) -> None:
    pump = PerceptualPump()
    status_calls = []

    class Gate:
        def _foreground_user_turn_active(self):
            return False

        def _foreground_owner_active(self):
            return True

        def get_conversation_status(self):
            status_calls.append("called")
            return {"foreground_owned": False, "active_generations": 0}

    ServiceContainer.register_instance("inference_gate", Gate(), required=False)
    try:
        assert pump._cognitive_load_throttle_active() is True
        assert status_calls == []
    finally:
        ServiceContainer.clear()


def test_throttle_still_honors_memory_pressure_after_lightweight_probe(monkeypatch) -> None:
    pump = PerceptualPump()
    pump._system = SystemState(memory_percent=90.0)
    status_calls = []

    class Gate:
        def _foreground_user_turn_active(self):
            return False

        def _foreground_owner_active(self):
            return False

        def get_conversation_status(self):
            status_calls.append("called")
            return {"foreground_owned": False, "active_generations": 0}

    ServiceContainer.register_instance("inference_gate", Gate(), required=False)
    try:
        assert pump._cognitive_load_throttle_active() is True
        assert status_calls == []
    finally:
        ServiceContainer.clear()


def test_substrate_injections_are_serialized_off_event_loop_and_shutdown_cleanly(
    monkeypatch,
) -> None:
    pump = PerceptualPump()
    worker_started = threading.Event()
    release_worker = threading.Event()
    calls: list[tuple[str, int, str, int]] = []

    class Engine:
        def step(self, _body, event, recurrent_cycles):
            frame_id = int(event.label.rsplit("_", 1)[-1])
            calls.append(
                (
                    "start",
                    frame_id,
                    threading.current_thread().name,
                    threading.get_ident(),
                )
            )
            if frame_id == 1:
                worker_started.set()
                assert release_worker.wait(timeout=2.0)
            calls.append(
                (
                    "end",
                    frame_id,
                    threading.current_thread().name,
                    threading.get_ident(),
                )
            )
            assert recurrent_cycles == 2
            return SimpleNamespace(
                valence=0.1,
                arousal=0.2,
                curiosity=0.3,
            )

    class Substrate:
        def inject_perceptual_frame(self, _payload):
            return None

        def adapt_projections(self, _payload, *, lr):
            assert lr == 0.005

    async def idle_pump_loop() -> None:
        await asyncio.Event().wait()

    async def run() -> tuple[int, dict]:
        loop_thread = threading.get_ident()
        monkeypatch.setattr(pump, "_pump_loop", idle_pump_loop)
        await pump.start()
        executor = pump._substrate_executor
        assert executor is not None

        first = asyncio.create_task(
            pump._inject_into_substrate(PerceptualFrame(frame_id=1))
        )
        for _ in range(200):
            if worker_started.is_set():
                break
            await asyncio.sleep(0.001)
        assert worker_started.is_set()

        second = asyncio.create_task(
            pump._inject_into_substrate(PerceptualFrame(frame_id=2))
        )
        heartbeats = 0
        for _ in range(8):
            await asyncio.sleep(0.005)
            heartbeats += 1
        assert heartbeats == 8
        assert not first.done()
        assert not second.done()

        release_worker.set()
        await asyncio.gather(first, second)
        status = pump.get_status()
        await pump.stop()

        assert pump._substrate_executor is None
        assert getattr(executor, "_shutdown", False) is True
        return loop_thread, status

    ServiceContainer.clear()
    ServiceContainer.register_instance("phenomenal_engine", Engine(), required=False)
    ServiceContainer.register_instance("conscious_substrate", Substrate(), required=False)
    try:
        loop_thread, status = asyncio.run(run())
    finally:
        release_worker.set()
        ServiceContainer.clear()

    assert [(stage, frame_id) for stage, frame_id, _thread, _ident in calls] == [
        ("start", 1),
        ("end", 1),
        ("start", 2),
        ("end", 2),
    ]
    worker_names = {thread for _stage, _frame_id, thread, _ident in calls}
    worker_idents = {ident for _stage, _frame_id, _thread, ident in calls}
    assert len(worker_names) == 1
    assert len(worker_idents) == 1
    assert next(iter(worker_names)).startswith("AuraPerceptualSubstrate")
    assert loop_thread not in worker_idents
    worker_status = status["substrate_worker"]
    assert worker_status["owner"] == "dedicated_single_worker"
    assert worker_status["ordered"] is True
    assert worker_status["active"] is False
    assert worker_status["last_ms"] > 0.0


def test_device_acquisition_drives_the_native_field_until_its_observation_expires(monkeypatch):
    import core.being.continuous_substrate as field_module
    from core.perception import perceptual_pump as pump_module

    field = field_module.ContinuousSelfField(dim=8)
    control = field_module.ContinuousSelfField(dim=8)
    native_clock = [100.0]
    field.use_clock(lambda: native_clock[0])
    control.use_clock(lambda: native_clock[0])
    sampled_ns = 12_000_000_000
    monkeypatch.setattr(field_module.time, "monotonic_ns", lambda: sampled_ns)
    monkeypatch.setattr(
        pump_module, "_collect_system_state",
        lambda: pump_module.SystemState(
            cpu_percent=25.0, memory_percent=90.0, available=True,
            source="test device telemetry", monotonic_ns=sampled_ns,
        ),
    )
    pump = PerceptualPump(collect_ambient=False)
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, default=None: (
        SimpleNamespace(field=field) if name == "being_runtime" else default
    ))

    asyncio.run(pump._tick())
    receipt = field.read().device_input
    assert receipt is not None and receipt.sampled_ns == sampled_ns
    assert receipt.channels == (("cpu_percent", 0.25), ("memory_percent", 0.9))

    native_clock[0] += 1.0
    active, blank = field.step(), control.step()
    assert active.state[0] - blank.state[0] == pytest.approx(0.08 * 0.9 / 3.0, abs=1e-6)

    native_clock[0] = receipt.expires_at + 1.0
    expired, blank = field.step(), control.step()
    # Two seconds of the final step remain inside the source's declared
    # lifetime. The extra second after expiry adds no device stimulus.
    assert expired.state[0] - blank.state[0] == pytest.approx(
        (0.08 * 0.9 / 3.0) * (1.0 - 0.09 * 3.0 + 2.0), abs=2e-6,
    )
    assert expired.device_input is None
    assert not field.observe_device(
        source=receipt.source, sampled_ns=sampled_ns, observed_at=receipt.observed_at,
        max_age_s=3.0, channels={"memory_percent": 0.9},
    )


@pytest.mark.parametrize("memory_observed", [True, False])
def test_an_unavailable_resource_does_not_become_a_pressure_observation(monkeypatch, memory_observed):
    from core.perception import perceptual_pump
    from core.runtime import resource_observation, resource_psutil

    compute = SimpleNamespace(cpu_percent=100.0, cpu_percent_readable=False)
    monkeypatch.setattr(resource_observation, "get_resource_observer", lambda: SimpleNamespace(compute=lambda: compute))
    monkeypatch.setattr(resource_psutil, "virtual_memory", lambda: SimpleNamespace(
        percent=80.0 if memory_observed else 100.0, observation_available=memory_observed,
    ))
    monkeypatch.setattr(resource_psutil, "sensors_battery", lambda: None)
    monkeypatch.setattr(resource_psutil, "sensors_temperatures", lambda: {"test": [SimpleNamespace(current=60.0)]})
    monkeypatch.setattr(resource_psutil, "disk_io_counters", lambda: None)
    sample = perceptual_pump._collect_system_state()
    assert not sample.cpu_observed
    assert sample.memory_observed is memory_observed
    assert sample.available is memory_observed
    expected = {"memory_percent": 0.8, "thermal": 0.0} if memory_observed else {}
    assert sample.normalized_channels() == expected
