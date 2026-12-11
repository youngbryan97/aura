import asyncio
import inspect
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.brain.inference_gate import InferenceGate
from core.bus.local_pipe_bus import LocalPipeBus
from core.consciousness.evidence_engine import ConsciousnessEvidenceEngine
from core.conversation.tagged_reply_queue import TaggedReplyQueue
from core.orchestrator.flow_control import CognitiveFlowController
from core.orchestrator.main import RobustOrchestrator

TMP_ROOT = Path(tempfile.gettempdir())


class RecordedCall:
    def __init__(self, args, kwargs):
        self.args = args
        self.kwargs = kwargs

    def __iter__(self):
        yield self.args
        yield self.kwargs


class AsyncCallRecorder:
    def __init__(self, result=None, *, side_effect=None):
        self.result = result
        self.side_effect = side_effect
        self.await_args_list = []
        self.await_args = None

    def __call__(self, *args, **kwargs):
        call = RecordedCall(args, kwargs)
        self.await_args_list.append(call)
        self.await_args = call

        async def _complete():
            if isinstance(self.side_effect, BaseException):
                raise self.side_effect
            if callable(self.side_effect):
                value = self.side_effect(*args, **kwargs)
            else:
                value = self.result
            if inspect.isawaitable(value):
                return await value
            return value

        return _complete()

    def assert_awaited_once(self):
        assert len(self.await_args_list) == 1

    def assert_not_awaited(self):
        assert not self.await_args_list


class CallRecorder:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(RecordedCall(args, kwargs))
        return self.result

    def assert_called_once_with(self, *args, **kwargs):
        assert len(self.calls) == 1
        call = self.calls[0]
        assert call.args == args
        assert call.kwargs == kwargs

    def assert_not_called(self):
        assert not self.calls


@pytest.mark.asyncio
async def test_tagged_reply_queue_preserves_unmatched_replies():
    queue = TaggedReplyQueue(maxsize=10)

    await queue.put("background reply", origin="system", session_id="bg-1")
    await queue.put("user reply", origin="user", session_id="user-1")

    reply = await queue.get_for_origin("user", session_id="user-1", timeout=0.2)

    assert reply == "user reply"
    assert queue.qsize() == 1
    assert queue.get_nowait() == "background reply"


@pytest.mark.asyncio
async def test_session_waiter_never_accepts_an_untagged_reply():
    queue = TaggedReplyQueue(maxsize=10)
    await queue.put("legacy untagged", origin="user")
    await queue.put("owned", origin="user", session_id="turn-1")

    assert await queue.get_for_origin("user", session_id="turn-1", timeout=0.2) == "owned"
    assert queue.get_nowait() == "legacy untagged"


@pytest.mark.asyncio
async def test_concurrent_session_waiters_receive_only_their_owned_reply():
    queue = TaggedReplyQueue(maxsize=10)
    waiter_a = asyncio.create_task(
        queue.get_for_origin("user", session_id="turn-a", timeout=0.5)
    )
    waiter_b = asyncio.create_task(
        queue.get_for_origin("user", session_id="turn-b", timeout=0.5)
    )
    await asyncio.sleep(0)

    await queue.put("reply-b", origin="user", session_id="turn-b")
    await queue.put("reply-a", origin="user", session_id="turn-a")

    assert await waiter_a == "reply-a"
    assert await waiter_b == "reply-b"


@pytest.mark.asyncio
async def test_timed_out_session_waiter_cannot_consume_a_later_reply():
    queue = TaggedReplyQueue(maxsize=10)
    assert await queue.get_for_origin("user", session_id="turn-1", timeout=0.01) is None

    await queue.put("late reply", origin="user", session_id="turn-1")

    assert (
        await queue.get_for_origin("user", session_id="turn-1", timeout=0.2)
        == "late reply"
    )


@pytest.mark.asyncio
async def test_a_reply_survives_cancellation_between_enqueue_and_notification():
    queue = TaggedReplyQueue()
    waiting = asyncio.create_task(queue.get_for_origin("user", "turn-1", timeout=0.5))
    await asyncio.sleep(0)
    queue.put_nowait("formed reply", origin="user", session_id="turn-1")
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert await queue.get_for_origin("user", "turn-1", timeout=0.5) == "formed reply"
    assert queue.empty()


@pytest.mark.asyncio
async def test_waiting_session_owns_its_reply_during_queue_pressure():
    queue = TaggedReplyQueue(maxsize=1)
    broad = asyncio.create_task(queue.get_for_origin("user", timeout=1))
    specific = asyncio.create_task(queue.get_for_origin("user", "turn-1", timeout=1))
    await asyncio.sleep(0)
    queue.put_nowait("owned reply", origin="user", session_id="turn-1")
    with pytest.raises(asyncio.QueueFull):
        queue.put_nowait("ambient update", origin="system")
    with pytest.raises(asyncio.QueueEmpty):
        queue.get_nowait()
    specific.cancel()
    with pytest.raises(asyncio.CancelledError):
        await specific
    assert await broad == "owned reply"


@pytest.mark.asyncio
async def test_reply_delivery_keeps_the_full_scope_across_threads():
    from core.conversation.tagged_reply_queue import reply_delivery_scope

    queue = TaggedReplyQueue()
    first, second = "same-prefix-001", "same-prefix-002"

    def supply(second_only=True):
        with reply_delivery_scope("user", second if second_only else first):
            queue.put_nowait("second" if second_only else "first")

    waiting = asyncio.create_task(queue.get_for_origin("user", first, timeout=1.0))
    await asyncio.to_thread(supply)
    assert not waiting.done()
    await asyncio.to_thread(supply, False)
    assert await waiting == "first"
    assert await queue.get_for_origin("user", second, timeout=0.5) == "second"


@pytest.mark.asyncio
async def test_voice_interruption_preserves_other_requests_replies():
    from core.voice.stable_voice_pipeline import StableVoicePipeline

    queue = TaggedReplyQueue()
    queue.put_nowait("desktop reply", origin="user", session_id="desktop-request")
    thought = asyncio.create_task(asyncio.sleep(10))
    orchestrator = SimpleNamespace(reply_queue=queue, _current_thought_task=thought)
    voice = SimpleNamespace(_orch=orchestrator)
    await StableVoicePipeline._interrupt_autonomous_thought(voice)
    assert thought.cancelled() and orchestrator._current_thought_task is None
    assert await queue.get_for_origin("user", "desktop-request", timeout=0.5) == "desktop reply"


def test_tagged_reply_queue_put_nowait_evicts_oldest_when_full():
    queue = TaggedReplyQueue(maxsize=1)

    queue.put_nowait("first", origin="system", session_id="old")
    queue.put_nowait("second", origin="user", session_id="new")

    assert queue.qsize() == 1
    assert queue.get_nowait() == "second"


@pytest.mark.asyncio
async def test_process_message_ignores_stray_system_reply(orchestrator):
    orchestrator.reply_queue = TaggedReplyQueue(maxsize=10)

    async def fake_handle(_message, origin="user"):
        assert origin == "user"
        await orchestrator.reply_queue.put("background note", origin="system", session_id="bg-1")
        await orchestrator.reply_queue.put("final user reply")
        return None

    orchestrator._handle_incoming_message = AsyncCallRecorder(side_effect=fake_handle)

    result = await orchestrator._process_message("hello")

    assert result == {"ok": True, "response": "final user reply"}
    assert orchestrator.reply_queue.get_nowait() == "background note"


def test_enqueue_message_dispatches_user_origin_once(orchestrator):
    orchestrator._flow_controller = None
    orchestrator.message_queue = SimpleNamespace(put_nowait=CallRecorder())
    orchestrator._dispatch_message = CallRecorder()

    orchestrator.enqueue_message("Ping", origin="websocket")

    orchestrator._dispatch_message.assert_called_once_with("Ping", origin="websocket")
    orchestrator.message_queue.put_nowait.assert_not_called()


def test_flow_controller_applies_backpressure_but_keeps_user_lane_open():
    controller = CognitiveFlowController()
    orch = SimpleNamespace(
        message_queue=SimpleNamespace(qsize=lambda: 95, maxsize=100),
        reply_queue=SimpleNamespace(qsize=lambda: 30, maxsize=50),
        system_governor=SimpleNamespace(current_mode=SimpleNamespace(value="FULL")),
        _event_loop_monitor=SimpleNamespace(_last_lag=0.3),
        _inference_gate=SimpleNamespace(
            get_lane_status=lambda: {
                "active_generations": 1,
                "foreground_owned": True,
                "warmup_in_flight": False,
            }
        ),
        is_busy=True,
    )

    user_decision = controller.admit(orch, origin="user", priority=20)
    background_decision = controller.admit(orch, origin="background", priority=20)

    assert user_decision.allow is True
    assert user_decision.reason == "user_facing"
    assert background_decision.allow is False
    assert background_decision.reason == "hard_backpressure"


def test_flow_controller_does_not_treat_idle_live_inference_as_busy():
    controller = CognitiveFlowController()
    orch = SimpleNamespace(
        message_queue=SimpleNamespace(qsize=lambda: 0, maxsize=100),
        reply_queue=SimpleNamespace(qsize=lambda: 0, maxsize=50),
        system_governor=SimpleNamespace(current_mode=SimpleNamespace(value="FULL")),
        _event_loop_monitor=SimpleNamespace(_last_lag=0.0),
        _inference_gate=SimpleNamespace(
            is_alive=lambda: True,
            get_lane_status=lambda: {
                "active_generations": 0,
                "foreground_owned": False,
                "warmup_in_flight": False,
            },
        ),
        is_busy=False,
    )

    snapshot = controller.snapshot(orch)

    assert snapshot.inference_busy is False
    assert snapshot.load == 0.0


@pytest.mark.asyncio
async def test_local_pipe_bus_dispatch_loop_preserves_arrival_order():
    bus = LocalPipeBus(start_reader=False)
    bus._dispatch_queue = asyncio.Queue()
    bus._is_running = True
    calls = []

    async def handler(payload, _trace_id):
        calls.append(("start", payload))
        if payload == 1:
            await asyncio.sleep(0.05)
        calls.append(("end", payload))

    task = asyncio.create_task(bus._dispatch_loop())
    try:
        await bus._dispatch_queue.put((handler, {"payload": 1, "trace_id": "a"}))
        await bus._dispatch_queue.put((handler, {"payload": 2, "trace_id": "b"}))
        await asyncio.wait_for(bus._dispatch_queue.join(), timeout=1.0)
    finally:
        bus._is_running = False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        bus.read_conn.close()
        bus.write_conn.close()

    assert calls == [
        ("start", 1),
        ("end", 1),
        ("start", 2),
        ("end", 2),
    ]


def test_consciousness_evidence_snapshot_reflects_runtime_subjectivity(service_container):
    orch = SimpleNamespace(
        conversation_history=[{"role": "user", "content": "hello"}],
        reply_queue=TaggedReplyQueue(maxsize=10),
        _inference_gate=SimpleNamespace(
            is_alive=lambda: True,
            is_inference_ready=lambda: True,
        ),
        status=SimpleNamespace(last_error=None),
        agency=object(),
    )
    service_container.register_instance("orchestrator", orch)
    service_container.register_instance(
        "personality_engine",
        SimpleNamespace(
            get_emotional_context_for_response=lambda: {
                "dominant_emotions": ["curiosity", "resolve"],
                "mood": "curious",
                "tone": "engaged",
            }
        ),
    )
    service_container.register_instance(
        "self_report_engine",
        SimpleNamespace(generate_state_report=lambda: "I feel coherent and continuous."),
    )
    service_container.register_instance(
        "phenomenological_experiencer",
        SimpleNamespace(
            get_phenomenal_context_fragment=lambda: "There is a vivid inward texture to this turn.",
            to_dict=lambda: {"is_stale": False},
        ),
    )
    service_container.register_instance("self_model", object())
    service_container.register_instance("global_workspace", object())
    service_container.register_instance("homeostasis", object())
    service_container.register_instance("opinion_engine", object())
    service_container.register_instance("spine", object())
    service_container.register_instance("volition_engine", object())
    service_container.register_instance("liquid_state", object())

    snapshot = ConsciousnessEvidenceEngine().snapshot()

    assert snapshot["signals"]["reply_queue"] == "TaggedReplyQueue"
    assert snapshot["signals"]["inference_ready"] is True
    assert snapshot["dimensions"]["reliability"] >= 0.9
    assert snapshot["dimensions"]["personality_drive"] >= 0.9
    assert snapshot["subjectivity_evidence"] > 0.5


def test_consciousness_evidence_does_not_count_deferred_gate_as_ready(service_container):
    orch = SimpleNamespace(
        conversation_history=[],
        reply_queue=TaggedReplyQueue(maxsize=10),
        _inference_gate=SimpleNamespace(
            is_alive=lambda: True,
            is_inference_ready=lambda: False,
        ),
        status=SimpleNamespace(last_error=None),
        agency=None,
    )
    service_container.register_instance("orchestrator", orch)

    snapshot = ConsciousnessEvidenceEngine().snapshot()

    assert snapshot["signals"]["inference_alive"] is False
    assert snapshot["signals"]["inference_ready"] is False


@pytest.mark.asyncio
async def test_inference_gate_arbitrates_local_tertiary_lane(monkeypatch):
    gate = InferenceGate()
    gate._mlx_client = object()
    observed = {}

    @asynccontextmanager
    async def fake_resource_context(enabled, priority, worker=None, **_kwargs):
        observed["enabled"] = enabled
        observed["priority"] = priority
        observed["worker"] = worker
        yield

    async def fake_generate_with_client(*_args, **_kwargs):
        return "ok"

    gate._resource_context = fake_resource_context
    gate._generate_with_client = AsyncCallRecorder(side_effect=fake_generate_with_client)
    gate._build_system_prompt = lambda brief="": "system"
    gate._build_compact_messages = lambda prompt, system_prompt, history: [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    monkeypatch.setattr(gate, "_background_local_deferral_reason", lambda *, origin=None: None)

    monkeypatch.setattr(
        "core.brain.llm.mlx_client.get_mlx_client",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        "core.brain.llm.model_registry.get_brainstem_path",
        lambda: str(TMP_ROOT / "brainstem"),
    )
    monkeypatch.setattr(
        "core.brain.llm.model_registry.get_fallback_path",
        lambda: str(TMP_ROOT / "fallback"),
    )
    monkeypatch.setattr(
        "core.brain.llm.model_registry.get_deep_model_path",
        lambda: str(TMP_ROOT / "deep"),
    )
    monkeypatch.setattr(
        "core.brain.llm.model_registry.get_model_path",
        lambda _model: str(TMP_ROOT / "primary"),
    )
    monkeypatch.setattr("core.brain.llm.model_registry.ACTIVE_MODEL", "primary")

    result = await gate.generate(
        "quick check",
        context={
            "origin": "background",
            "is_background": True,
            "prefer_tier": "tertiary",
        },
    )

    assert result == "ok"
    assert observed["enabled"] is True
    assert observed["priority"] is False


@pytest.mark.asyncio
async def test_emit_spontaneous_message_routes_autonomous_output_through_authority(service_container):
    orchestrator = RobustOrchestrator.__new__(RobustOrchestrator)
    orchestrator._last_self_initiated_contact = 0.0
    orchestrator.output_gate = SimpleNamespace(emit=AsyncCallRecorder())
    orchestrator._flow_controller = SimpleNamespace(
        snapshot=lambda _orch: SimpleNamespace(
            overloaded=False,
            load=0.1,
            queue_depth=0,
            queue_capacity=10,
        )
    )

    authority = SimpleNamespace(
        release_expression=AsyncCallRecorder(
            {
                "ok": True,
                "action": "released",
                "target": "secondary",
            }
        )
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "core.agency_bus.AgencyBus.get",
            lambda: SimpleNamespace(submit=lambda _payload: True),
        )
        mp.setattr(
            "core.consciousness.executive_authority.get_executive_authority",
            lambda _orchestrator=None: authority,
        )
        await RobustOrchestrator.emit_spontaneous_message(
            orchestrator,
            "Check the internal signal rather than interrupting right now.",
            origin="motivation",
        )

    authority.release_expression.assert_awaited_once()
    orchestrator.output_gate.emit.assert_not_awaited()
    assert orchestrator._last_self_initiated_contact == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [None, {}, {"action": "released", "target": "primary"}, {"action": "unknown"}])
async def test_unconfirmed_autonomous_emission_cannot_bypass_authority(service_container, monkeypatch, decision):
    orchestrator = RobustOrchestrator.__new__(RobustOrchestrator)
    orchestrator._last_self_initiated_contact = 0.0
    orchestrator.output_gate = SimpleNamespace(emit=AsyncCallRecorder())
    authority = SimpleNamespace(release_expression=AsyncCallRecorder(decision))
    monkeypatch.setattr("core.agency_bus.AgencyBus.get", lambda: SimpleNamespace(submit=lambda _payload: True))
    monkeypatch.setattr(
        "core.constitution.get_constitutional_core",
        lambda _orchestrator=None: SimpleNamespace(approve_expression=AsyncCallRecorder((True, "", None))),
    )
    monkeypatch.setattr("core.consciousness.executive_authority.get_executive_authority", lambda _orch: authority)
    result = await RobustOrchestrator.emit_spontaneous_message(orchestrator, "There may be a better proof.", origin="work")
    assert result["action"] == "suppressed" and result["reason"] == "executive_route_failed"
    assert orchestrator._last_self_initiated_contact == 0.0
    authority.release_expression.assert_awaited_once()
    orchestrator.output_gate.emit.assert_not_awaited()


@pytest.mark.asyncio
async def test_emit_spontaneous_message_defers_visible_presence_temporal_block_to_authority(service_container):
    orchestrator = RobustOrchestrator.__new__(RobustOrchestrator)
    orchestrator._last_self_initiated_contact = 0.0
    orchestrator.output_gate = SimpleNamespace(emit=AsyncCallRecorder())
    orchestrator._flow_controller = SimpleNamespace(
        snapshot=lambda _orch: SimpleNamespace(
            overloaded=False,
            load=0.1,
            queue_depth=0,
            queue_capacity=10,
        )
    )

    authority = SimpleNamespace(
        release_expression=AsyncCallRecorder(
            {
                "ok": True,
                "action": "released",
                "target": "primary",
                "output_receipt_id": "presence-1",
            }
        )
    )
    constitution = SimpleNamespace(
        approve_expression=AsyncCallRecorder(
            (False, "temporal_obligation_active:Protect continuity", None)
        )
    )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "core.agency_bus.AgencyBus.get",
            lambda: SimpleNamespace(submit=lambda _payload: True),
        )
        mp.setattr(
            "core.constitution.get_constitutional_core",
            lambda _orchestrator=None: constitution,
        )
        mp.setattr(
            "core.consciousness.executive_authority.get_executive_authority",
            lambda _orchestrator=None: authority,
        )
        result = await RobustOrchestrator.emit_spontaneous_message(
            orchestrator,
            "I'm running a live self-improvement scan.",
            origin="autonomous_initiative_loop",
            metadata={"visible_presence": True, "initiative_activity": True},
        )

    assert result["target"] == "primary"
    assert orchestrator._last_self_initiated_contact > 0.0
    constitution.approve_expression.assert_awaited_once()
    authority.release_expression.assert_awaited_once()
    orchestrator.output_gate.emit.assert_not_awaited()


@pytest.mark.asyncio
async def test_boot_wrapper_forwards_visible_presence_kwargs(monkeypatch):
    observed = {}

    async def _fake_emit(self, message, modality="chat", origin="system", *, urgency=None, metadata=None):
        observed["message"] = message
        observed["modality"] = modality
        observed["origin"] = origin
        observed["urgency"] = urgency
        observed["metadata"] = metadata
        return {"ok": True, "action": "released", "target": "primary"}

    monkeypatch.setattr(
        "core.orchestrator.mixins.autonomy.AutonomyMixin.emit_spontaneous_message",
        _fake_emit,
    )

    orchestrator = RobustOrchestrator.__new__(RobustOrchestrator)
    result = await RobustOrchestrator.emit_spontaneous_message(
        orchestrator,
        "Still here.",
        origin="proactive_presence",
        urgency=0.72,
        metadata={"visible_presence": True},
    )

    assert result["target"] == "primary"
    assert observed == {
        "message": "Still here.",
        "modality": "chat",
        "origin": "proactive_presence",
        "urgency": 0.72,
        "metadata": {"visible_presence": True},
    }
