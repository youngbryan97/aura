from types import SimpleNamespace

import pytest

from core.skills import visual_context_skill as visual_context_module
from core.brain.types import ThinkingMode
from core.senses.continuous_vision import ContinuousSensoryBuffer
from core.skills.visual_context_skill import VisualContextSkill


class VisionHarness:
    def __init__(self, result: str):
        self.result = result
        self.calls = []

    async def query_visual_context(self, *args, **kwargs):
        self.calls.append(SimpleNamespace(args=args, kwargs=kwargs))
        return self.result


def test_sensory_buffer_exposes_frame_parts(tmp_path):
    buffer = ContinuousSensoryBuffer(tmp_path)
    try:
        buffer.frame_buffer.append(("image/png", b"frame-1"))
        buffer.frame_buffer.append(("image/jpeg", b"frame-2"))

        assert buffer.get_visual_context_parts() == [
            {"mime_type": "image/png", "data": b"frame-1"},
            {"mime_type": "image/jpeg", "data": b"frame-2"},
        ]
    finally:
        buffer._vision_executor.shutdown(wait=False, cancel_futures=True)


@pytest.mark.asyncio
async def test_visual_context_skill_routes_prompt_to_buffer(monkeypatch):
    vision = VisionHarness("The active window contains a terminal.")
    brain = SimpleNamespace()

    def get_service(name, default=None):
        if name == "continuous_vision":
            return vision
        if name == "cognitive_engine":
            return brain
        return default

    monkeypatch.setattr(visual_context_module.ServiceContainer, "get", staticmethod(get_service))

    result = await VisualContextSkill().execute({"prompt": "What is on screen?"}, {})

    assert result["ok"] is True
    assert result["analysis"] == "The active window contains a terminal."
    assert len(vision.calls) == 1
    assert vision.calls[0].kwargs["prompt"] == "What is on screen?"
    assert vision.calls[0].kwargs["brain"] is brain
    assert vision.calls[0].kwargs["mode"] is ThinkingMode.FAST


def _measurement_image(*, fmt="PNG", fill="#bb3344"):
    import io
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (160, 120), "#ffffff")
    ImageDraw.Draw(image).rectangle((32, 31, 91, 90), fill=fill)
    stream = io.BytesIO()
    image.save(stream, format=fmt, **({"quality": 100, "subsampling": 0} if fmt == "JPEG" else {}))
    return stream.getvalue()


@pytest.mark.asyncio
async def test_screen_measurement_uses_a_fresh_admitted_frame_without_generation(monkeypatch, tmp_path):
    import time
    from core.senses import continuous_vision as vision_module
    from core.senses.continuous_vision import ScreenBackendState
    from core.runtime.chat_delivery_journal import canonical_request_hash

    buffer = ContinuousSensoryBuffer(tmp_path)
    buffer._is_active = True
    buffer._screen_backend_state = ScreenBackendState.READY
    permissions = True

    async def policy():
        return SimpleNamespace(allowed=permissions)

    def service(name, default=None):
        assert name == "continuous_vision", "measurement reached the model"
        return buffer

    monkeypatch.setattr(vision_module, "evaluate_screen_capture_admission_async", policy)
    monkeypatch.setattr(visual_context_module.ServiceContainer, "get", staticmethod(service))
    words = "The screen should contain a connected region of #bb3344 covering at least 3000 pixels."
    image = _measurement_image()
    skill = VisualContextSkill()
    try:
        buffer._publish_frame("screen", "image/png", image, time.monotonic()-10, "foreground_window")
        stale = await skill.execute({"measurement": words}, {})
        assert stale["ok"] is False and stale["effect_verified"] is False
        buffer._publish_frame("screen", "image/png", image, time.monotonic(), "foreground_window")
        measured = await skill.execute({"measurement": words}, {})
        proof = measured["receipt"]
        assert measured["effect_verified"] and proof["condition_met"]
        assert proof["source"] == "screen" and proof["surface"] == "foreground_window" and proof["size"] == [160, 120]
        assert proof["connectivity"] == "shared_edge"
        assert proof["largest_connected_pixels"] == 3600
        assert proof["receipt_sha256"] == canonical_request_hash({k:v for k,v in proof.items() if k!="receipt_sha256"})
        absent = await skill.execute({"measurement": words.replace("3000", "4000")}, {})
        assert absent["effect_verified"] and absent["receipt"]["condition_met"] is False
        permissions = False
        blocked = await skill.execute({"measurement": words}, {})
        assert blocked["ok"] is False and "receipt" not in blocked
    finally:
        buffer._vision_executor.shutdown(wait=False, cancel_futures=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["newer_frame", "evicted", "disabled", "different_surface", "backend_reset"])
async def test_screen_measurement_keeps_its_capture_identity_across_refresh(monkeypatch, tmp_path, change):
    import hashlib
    import time
    from core.senses import continuous_vision as vision_module
    from core.senses.continuous_vision import ScreenBackendState

    vision = ContinuousSensoryBuffer(tmp_path)
    vision._is_active = True
    vision._screen_backend_state = ScreenBackendState.READY
    permissions = True

    async def policy():
        return SimpleNamespace(allowed=permissions)

    monkeypatch.setattr(vision_module, "evaluate_screen_capture_admission_async", policy)
    monkeypatch.setattr(visual_context_module.ServiceContainer, "get", lambda key, **_: vision)
    image = _measurement_image()
    vision._publish_frame("screen", "image/png", image, time.monotonic(), "foreground_window")
    recent = vision.recent_measured_frame

    async def after_measurement(source, *, pinned=None):
        nonlocal permissions
        if pinned is not None:
            if change == "disabled":
                permissions = False
            elif change == "backend_reset":
                await vision._invalidate_screen_backend("test")
                vision._screen_backend_state = ScreenBackendState.READY
            elif change == "evicted":
                # Reusing the same bytes object does not make it the same capture.
                for _ in range(vision.frame_buffer.maxlen):
                    vision._publish_frame(source, "image/png", image, time.monotonic(), "foreground_window")
            else:
                surface = "monitor" if change == "different_surface" else "foreground_window"
                vision._publish_frame(source, "image/png", _measurement_image(fill="#ffffff"), time.monotonic(), surface)
        return await recent(source, pinned=pinned)

    monkeypatch.setattr(vision, "recent_measured_frame", after_measurement)
    try:
        original = await recent("screen")
        words = "The screen should contain a connected region of #bb3344 covering at least 3000 pixels."
        result = await VisualContextSkill().execute({"measurement": words}, {})
        if change == "newer_frame":
            assert result["effect_verified"] is True
            assert result["receipt"]["captured_monotonic"] == original.captured_at
            assert result["receipt"]["frame_sha256"] == hashlib.sha256(original.data).hexdigest()
            assert result["receipt"]["largest_connected_pixels"] == 3600
            assert await recent("screen") is not original
        else:
            assert result["ok"] is False and "receipt" not in result
    finally:
        vision._vision_executor.shutdown(wait=False, cancel_futures=True)


@pytest.mark.asyncio
async def test_camera_measurement_does_not_use_screen_data_or_open_a_device(monkeypatch, tmp_path):
    import time
    from core.runtime import permission_gates

    buffer = ContinuousSensoryBuffer(tmp_path)
    buffer._is_active = True
    buffer.camera_capture_enabled = True
    buffer._camera_lease = SimpleNamespace(active=True)

    def service(name, default=None):
        assert name == "continuous_vision", "measurement reached the model"
        return buffer

    monkeypatch.setattr(permission_gates, "camera_allowed", lambda: True)
    monkeypatch.setattr(visual_context_module.ServiceContainer, "get", staticmethod(service))
    words = "The camera frame should show a region of #bb3344 covering at least 3000 pixels with 8 levels of color tolerance."
    skill = VisualContextSkill()
    try:
        buffer._publish_frame("screen", "image/png", _measurement_image(), time.monotonic(), "monitor")
        wrong_source = await skill.execute({"measurement": words}, {})
        assert wrong_source.get("ok") is False
        buffer._publish_frame("camera", "image/jpeg", _measurement_image(fmt="JPEG"), time.monotonic(), "camera_frame")
        result = await skill.execute({"measurement": words}, {})
        assert result["effect_verified"] and result["receipt"]["condition_met"]
        assert result["receipt"]["source"] == "camera"
        original = await buffer.recent_measured_frame("camera")
        buffer._camera_lease.active = False
        expired = await skill.execute({"measurement": words}, {})
        assert expired["ok"] is False and "receipt" not in expired
        buffer._camera_lease = SimpleNamespace(active=True)
        assert await buffer.recent_measured_frame("camera") is None
        buffer._publish_frame("camera", "image/jpeg", _measurement_image(fmt="JPEG"), time.monotonic(), "camera_frame")
        assert await buffer.recent_measured_frame("camera") is not None
        assert await buffer.recent_measured_frame("camera", pinned=original) is None
        for _ in range(buffer.frame_buffer.maxlen):
            buffer._publish_frame("screen", "image/png", _measurement_image(), time.monotonic(), "monitor")
        assert "camera" not in buffer._measured_frames and buffer._frame_lease is None
        buffer._camera_lease = None
        buffer.stop()
        assert not buffer.frame_buffer and not buffer._measured_frames
    finally:
        buffer._vision_executor.shutdown(wait=False, cancel_futures=True)


@pytest.mark.asyncio
async def test_visual_measurement_binds_to_the_existing_chat_skill(monkeypatch):
    from unittest.mock import AsyncMock
    import json
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory, chat_preflight, chat_registered_binding
    from tests.test_chat_binding_clarification import _owned_turn, _registration, _registry

    words = "The screen should contain a region of #bb3344 covering at least 3000 pixels."
    _registry(monkeypatch, _registration(VisualContextSkill, "read_only"))
    dispatched = []

    async def execute(name, arguments, **context):
        assert name == VisualContextSkill.name
        assert arguments["measurement"] == words and context["extra_context"]["authorised_effect_scope"] == "read_only"
        dispatched.append(arguments)
        return {"ok": True, "effect_verified": True, "message": "A stamped screen frame was measured."}

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", execute)
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    turn = TurnOutcome()
    with _owned_turn(turn.turn_id), bind_turn(turn):
        response = await chat_registered_binding.run_registered_binding(f"Measure `{words}` in the view.")
    assert response is not None
    result = json.loads(response.body)
    assert result["status"] == "bound_operation_observed"
    assert result["live_turn_contract"]["model_generation_used"] is False and len(dispatched) == 1


def test_hidden_pixels_do_not_count_as_a_visible_region():
    import io
    from PIL import Image
    from core.cognition.pixel_goal import measure_pixel_goal, read_pixel_goal

    goal = read_pixel_goal("The viewport should show a region of #bb3344 covering at least 3000 pixels.")
    stream = io.BytesIO()
    Image.new("RGBA", (160, 120), (187, 51, 68, 0)).save(stream, format="PNG")
    with pytest.raises(ValueError, match="transparent"):
        measure_pixel_goal(stream.getvalue(), goal)
