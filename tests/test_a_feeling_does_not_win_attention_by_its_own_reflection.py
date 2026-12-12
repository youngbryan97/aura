"""Her feeling bids for attention as one channel, and does not arouse her by its own win.

On seed 7 at the decisive length the heartbeat's affect bid, priority
`min(1, arousal + |valence|)`, won 2,341 of 2,412 workspace competitions at a
priority of 1.0, every win ignited at 1.0, and the affect phase then blended her
arousal towards the winner's priority at the ignition's weight: her arousal was
told its own value back and sat at 0.91 for the whole run while the substrate's
read 0.54.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from core.consciousness.global_workspace import ContentType
from core.consciousness.heartbeat import CognitiveHeartbeat
from core.phases.affect_update import AffectUpdatePhase

pytestmark = pytest.mark.unit


class _Workspace:
    def __init__(self) -> None:
        self.bids: list = []

    async def submit(self, candidate) -> bool:
        self.bids.append(candidate)
        return True


def _affect_bid(arousal: float, valence: float):
    workspace = _Workspace()
    heartbeat = CognitiveHeartbeat(None, None, workspace, None, None, None)
    state = {"affect_emotion": "joy", "affect_arousal": arousal, "affect_valence": valence, "drive_urgency": 0.0}
    stopped: Exception | None = None
    try:
        asyncio.run(heartbeat._submit_candidates(state, tick=1))
    except Exception as exc:  # noqa: BLE001 - later bids need services a unit test does not build
        stopped = exc
    bid = next((bid for bid in workspace.bids if bid.source == "affect_engine"), None)
    assert bid is not None, f"the heartbeat stopped before the affect bid: {stopped!r}"
    return bid


def test_the_affect_bid_is_the_affect_channel_and_typed_as_affect() -> None:
    bid = _affect_bid(0.6, 0.3)
    assert bid.bidder == "affect"
    assert bid.content_type is ContentType.AFFECTIVE


def test_how_strongly_she_is_moved_does_not_saturate_on_two_moderate_readings() -> None:
    assert _affect_bid(0.6, 0.3).priority == pytest.approx(0.6)
    assert _affect_bid(0.2, -0.5).priority == pytest.approx(0.5)
    assert _affect_bid(0.6, 0.5).priority < 1.0


def _phase_blend(source: str, kind: ContentType, arousal: float = 0.4) -> float:
    from core.consciousness.broadcast_consumers import register_broadcast_consumers

    processors = []
    workspace = SimpleNamespace(ignition_level=1.0, register_processor=processors.append)
    names = register_broadcast_consumers(workspace)
    affect_processor = dict(zip(names, processors, strict=True))["affect"]
    winner = SimpleNamespace(source=source, content_type=kind, effective_priority=0.95)
    asyncio.run(affect_processor(SimpleNamespace(winners=[winner])))
    affect = SimpleNamespace(arousal=arousal)
    state = SimpleNamespace(response_modifiers={})
    phase = AffectUpdatePhase.__new__(AffectUpdatePhase)
    import core.runtime.service_registry as registry

    original = registry.get_runtime_service
    registry.get_runtime_service = lambda name, default=None: workspace if name == "global_workspace" else default
    try:
        phase._blend_broadcast_into_affect(state, affect)
    finally:
        registry.get_runtime_service = original
    return affect.arousal


def test_a_feeling_that_won_attention_does_not_set_her_arousal() -> None:
    assert _phase_blend("affect_engine", ContentType.AFFECTIVE) == pytest.approx(0.4)
    assert _phase_blend("another_subsystem", ContentType.AFFECTIVE) == pytest.approx(0.4)


def test_other_content_that_wins_still_arouses_her() -> None:
    assert _phase_blend("world_model", ContentType.PERCEPTUAL) == pytest.approx(0.95)
    assert _phase_blend("affect_research", ContentType.MEMORIAL) == pytest.approx(0.95)
    assert _phase_blend("world_model", ContentType.UNKNOWN) == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_new_device_acquisition_can_offer_a_grounded_somatic_bid_once(monkeypatch):
    from core.consciousness import heartbeat as module
    from core.world_model.unified_world_model import UnifiedWorldModel

    workspace = _Workspace()
    heartbeat = CognitiveHeartbeat(None, None, workspace, None, None, None)
    model = UnifiedWorldModel()
    monkeypatch.setattr(module, "optional_service", lambda name, default=None: model)
    start = time.monotonic_ns()
    for step in range(1, 8):
        model.observe_device(start + step, "sensor", {"load": 0.2 if step % 2 else 0.8})
    await heartbeat._offer_device_prediction_error()
    assert workspace.bids == []

    model.observe_device(start + 8, "sensor", {"load": 0.2})
    await heartbeat._offer_device_prediction_error()
    await heartbeat._offer_device_prediction_error()
    assert len(workspace.bids) == 1
    bid = workspace.bids[0]
    assert bid.content_type is ContentType.SOMATIC and bid.priority == pytest.approx(0.6)
    assert bid.metadata["device_prediction_errors"][0]["expected"] == pytest.approx(0.8)
    assert bid.metadata["device_prediction_errors"][0]["observed"] == pytest.approx(0.2)

    model.observe_device(start + 9, "sensor", {})
    await heartbeat._offer_device_prediction_error()
    assert len(workspace.bids) == 1
