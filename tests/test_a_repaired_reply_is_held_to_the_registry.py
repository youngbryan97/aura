"""A reply that passed every proof is still held to the capability registry.

LIVE 18 December 2026, 13:05. Her first draft failed the reliability gate, the
repair came back clean, and what was served held "As an AI, I don't have direct
access to your screen unless you provide a screenshot". computer_use,
desktop_task and os_manipulation were registered, and she read the screen
minutes later.

The denial check matched that sentence. It never saw it: the reply carried
``answer_delivery_proven``, and the terminal corrections return early on that
flag. The flag says who wrote the words and that they were finished. It does
not say they are true.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from chat_lane_support import patch_chat_lane
from fastapi.responses import JSONResponse
from test_auto_continuation import ApprovedWill, ContinuationOrchestrator
from test_server_conversation_lane import (
    AsyncCallFixture,
    _bound_live_mind_controls_metadata,
    _force_full_mind_runtime,
)

ASKED = "What would you play in this position, and why?"
MOVE = (
    "I would play the rook to the open file, because it takes the only entry square "
    "and the king cannot leave the back rank."
)
#: Trips the gate the live draft tripped: it quotes a screen nothing read.
FIRST_DRAFT = 'On your screen it says "White to move and win in three". I would play the rook.'
DENIAL = (
    "(Note: As an AI, I don't have direct access to your screen unless you provide a "
    "screenshot or describe the position in algebraic notation.)"
)


async def _served(monkeypatch, *drafts: str) -> tuple[dict, int]:
    """What the chat route sends when her engine writes ``drafts`` in turn."""
    from core.kernel.kernel_interface import KernelInterface
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes
    from interface.routes import chat_preflight

    written = []

    class _Engine:
        async def think(self, objective, context=None, **_kwargs):
            written.append(objective)
            return SimpleNamespace(
                content=drafts[min(len(written), len(drafts)) - 1],
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    lane = {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex (32B)",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex", "background_endpoint": "Brainstem",
    }
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False, critical=False, refuse_heavy_local_generation=False, reason="", max_token_cap=4096,
        ),
    )
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_a, **_k: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_a, **_k: None)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: dict(lane))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncCallFixture())
    _force_full_mind_runtime(monkeypatch, chat_routes)
    engine = _Engine()
    monkeypatch.setattr(
        chat_routes.ServiceContainer, "get",
        staticmethod(lambda name, default=None: engine if name == "cognitive_engine" else default),
    )
    monkeypatch.setattr(
        KernelInterface, "get_instance", staticmethod(lambda: SimpleNamespace(is_ready=lambda: False)),
    )
    response = await chat_routes.api_chat(
        chat_routes.ChatRequest(message=ASKED, session_id="registry-denial"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    return json.loads(response.body), len(written)


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", [DENIAL, DENIAL.replace("'", "\u2019")])
async def test_a_repaired_draft_holding_a_false_denial_does_not_go_out(monkeypatch, caplog, denial):
    caplog.set_level("INFO", logger="Aura.Server.Chat")
    payload, drafts = await _served(monkeypatch, FIRST_DRAFT, f"{MOVE} {denial}")

    events = [record.getMessage() for record in caplog.records]
    assert drafts == 2
    assert any("repair retry produced a clean full-mind reply" in event for event in events)
    assert MOVE in payload["response"]
    assert "access to your screen" not in payload["response"]


# ── the boundary every chat reply passes, for whatever is registered ─────────


def _response(reply: str, **contract) -> JSONResponse:
    return JSONResponse({
        "response": reply, "status": "ok", "response_confidence": "high",
        "live_turn_contract": {"answer_delivery_proven": True, "authentic_cognitive_reply": True, **contract},
    })


async def _at_the_boundary(monkeypatch, response: JSONResponse) -> dict:
    from interface.routes.chat_recorded_answers import _apply_recorded_answer

    async def no_record(_message, reply):
        return reply, False

    patch_chat_lane(monkeypatch, "_recorded_answer_corrections", no_record)
    return json.loads((await _apply_recorded_answer(ASKED, response)).body)


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", [
    "I don't have access to your screen.",
    "I have no access to your files.",
    "I can't search the web.",
    "I do not have the ability to run code.",
    "I have no way to reach the clipboard.",
    "I don't have a way to open apps.",
    "I cannot self repair.",
])
async def test_a_proven_reply_is_held_to_the_registry(monkeypatch, denial):
    payload = await _at_the_boundary(monkeypatch, _response(f"{MOVE} {denial}"))

    assert payload["response"] == MOVE
    contract = payload["live_turn_contract"]
    assert contract["answer_delivery_proven"] is False
    assert contract["delivery_payload_mutation_reason"] == "false_capability_denial_removed"


@pytest.mark.asyncio
async def test_a_proven_reply_that_denies_nothing_keeps_its_proof(monkeypatch):
    response = _response(MOVE)
    assert await _at_the_boundary(monkeypatch, response) == json.loads(response.body)


@pytest.mark.asyncio
async def test_a_runtime_reading_is_not_her_claim(monkeypatch):
    """A serialized measurement carries its own authority, and no draft wrote it."""
    response = _response("I can't read your screen.", response_authority_proven=True)
    assert await _at_the_boundary(monkeypatch, response) == json.loads(response.body)


@pytest.mark.asyncio
async def test_a_reply_that_was_only_the_denial_ends_as_the_runtimes_notice(monkeypatch):
    from core.brain.her_turn_as_asked import a_turn_is_asked

    with a_turn_is_asked():
        payload = await _at_the_boundary(monkeypatch, _response(DENIAL))

    assert payload["response"] == ""
    assert "access to your screen" not in payload["notice"]
    assert "computer_use" in payload["notice"]


# ── what the turn bears out is left as she said it ───────────────────────────


@contextmanager
def _a_turn():
    from core.conversation.failure_context import bind_failure_ledger
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    with bind_turn_evidence_custody(session_id="registry-denial", turn_id=uuid4().hex), bind_failure_ledger():
        yield


def _left(said: str, **how) -> str:
    from core.conversation.capability_denial import without_false_denials

    return without_false_denials(said, **how)[0]


def test_a_capture_that_was_refused_is_reported():
    from core.conversation.failure_context import record_capability_failure

    said = "I can't read your screen right now, because private content is on it."
    with _a_turn():
        assert _left(said) == ""
        record_capability_failure("screen", intent="read it", cause="refused")
        assert _left(said) == said


def test_what_came_of_an_attempt_is_not_a_denial_and_having_no_access_still_is():
    from core.conversation.surface_disposition import record_tool_receipt

    came_to = "I can't find it on the screen."
    with _a_turn():
        assert record_tool_receipt("computer_use", ok=True, action="read_screen", evidence="a board")
        assert _left(came_to) == came_to
        assert _left("I don't have access to your screen.") == ""


def test_what_cannot_work_at_this_moment_is_not_a_false_denial(monkeypatch):
    from core.conversation import capability_preconditions as world

    said = "I can't browse the web right now because the network is offline."
    assert _left(said) == ""
    monkeypatch.setattr(
        world, "precondition_state",
        lambda name: world.PreconditionState(name, name != "network", "there is no network"),
    )
    monkeypatch.setattr(world, "declared_preconditions", lambda _skill: ("network",))
    assert _left(said) == said


@pytest.mark.parametrize("said", [
    "There's a bug and I can't find it.",
    "I can't run that.",
    "I do not have a camera, so I cannot look.",
    "I cannot prove that I am conscious in the phenomenal sense.",
])
def test_a_word_shared_with_a_skill_is_not_that_skill(said):
    assert _left(said) == said


def test_a_word_shared_with_a_skill_the_turn_needed_is():
    said = "I can't actually create documents."
    assert _left(said) == said
    assert _left(said, needed=lambda: {"build_document"}) == ""


# ── only the sentence goes ───────────────────────────────────────────────────


def test_the_rest_of_the_reply_keeps_its_layout_and_its_brackets():
    said = (
        "Two steps:\n\n1. Rook to e1.\n2. Hold the file.\n\n"
        "(Note: I don't have direct access to your screen. Black may still reply on e5.)\n\n"
        "```python\ndef play():\n    return 'Re1'\n```"
    )
    assert _left(said) == said.replace("Note: I don't have direct access to your screen. ", "")


def test_a_denial_she_quotes_is_left():
    said = 'The old build answered "I don\'t have access to your screen." and that was wrong.'
    assert _left(said) == said


# ── the ways out that do not pass the chat route ─────────────────────────────


def test_the_kernels_own_door_to_the_window_is_held_to_it():
    from interface.event_bridge import _take_out_false_denials

    message = {"type": "aura_message", "message": f"{MOVE} {DENIAL}"}
    assert _take_out_false_denials(message) is False
    assert message["message"] == MOVE
    assert _take_out_false_denials({"type": "aura_message", "message": DENIAL}) is True
    report = {"type": "aura_message", "message": "I can't read your screen right now."}
    assert _take_out_false_denials(report) is False
    assert report["message"] == "I can't read your screen right now."


def test_a_clause_is_held_to_it_before_it_is_spoken():
    from core.voice.duplex.governed_stream import govern_clause

    assert govern_clause("I don't have access to your screen.") == ("", "", False)
    assert govern_clause("I would play the rook.") == ("I would play the rook.", "", False)


def test_words_that_deny_nothing_never_open_the_registry(monkeypatch):
    from core.conversation.capability_denial import held_to_the_registry
    from core.self import capability_sources

    opened = []
    held = capability_sources.catalog_engine
    monkeypatch.setattr(capability_sources, "catalog_engine", lambda: opened.append(1) or held())
    assert held_to_the_registry(MOVE, served_by="a test", in_a_turn=False) == MOVE
    assert opened == []
    assert held_to_the_registry(DENIAL, served_by="a test", in_a_turn=False) == ""
    assert opened


class _Kernel:
    """The kernel as the shared turn reads it: ready or not, with the one thing it says."""

    def __init__(self, said: str | None):
        self.said = said

    def is_ready(self) -> bool:
        return self.said is not None

    async def process(self, *_args, **_kwargs):
        return self.said


def _the_shared_turn(monkeypatch, *, kernel: str | None, gate: tuple[str, ...] = ()):
    import core.container as container
    import core.kernel.kernel_interface as ki
    import core.will as will

    orchestrator = ContinuationOrchestrator()
    orchestrator._is_user_facing_origin = lambda _origin: True
    orchestrator._user_input_semaphore = asyncio.Semaphore(1)
    orchestrator._inference_gate.responses = list(gate)
    monkeypatch.setattr(ki.KernelInterface, "get_instance", lambda: _Kernel(kernel))
    monkeypatch.setattr(container.ServiceContainer, "get", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(will, "get_will", lambda: ApprovedWill())
    return orchestrator


async def _through_a_terminal(orchestrator) -> str:
    from core.conversation.terminal_chat import TerminalFallbackChat

    orchestrator.process_user_input = orchestrator.process_user_input_priority
    chat = TerminalFallbackChat()
    chat._orch = orchestrator
    return await chat._get_response(ASKED)


async def _through_an_external_window(orchestrator) -> str:
    from core.conversation.external_chat import _run_external_turn

    return await _run_external_turn(orchestrator, ASKED)


async def _through_a_spoken_turn(orchestrator) -> str:
    return await orchestrator.process_user_input_priority(ASKED, origin="voice")


@pytest.mark.asyncio
@pytest.mark.parametrize("served", [_through_a_terminal, _through_an_external_window, _through_a_spoken_turn])
@pytest.mark.parametrize("by", ["kernel", "gate"])
async def test_every_surface_that_shares_the_turn_is_held_to_it(monkeypatch, served, by):
    draft = f"{MOVE} {DENIAL}"
    orchestrator = _the_shared_turn(
        monkeypatch, kernel=draft if by == "kernel" else None, gate=(draft,) if by == "gate" else ()
    )
    assert await served(orchestrator) == MOVE
    # What she is recorded as having said is what went out.
    assert [turn["content"] for turn in orchestrator.conversation_history] == [ASKED, MOVE]


@pytest.mark.asyncio
async def test_a_kernel_reply_that_was_only_the_denial_is_generated_again(monkeypatch):
    orchestrator = _the_shared_turn(monkeypatch, kernel=DENIAL, gate=(MOVE,))
    assert await _through_a_terminal(orchestrator) == MOVE


@pytest.mark.asyncio
async def test_the_voice_bridges_own_reply_is_held_to_it(monkeypatch):
    from core.voice import voice_bridge

    class Engine:
        async def think(self, *_args, **_kwargs):
            return SimpleNamespace(content=f"{MOVE} {DENIAL}")

    held = voice_bridge.ServiceContainer.get
    monkeypatch.setattr(
        voice_bridge.ServiceContainer, "get",
        lambda name, *args, **kwargs: Engine() if name == "cognitive_engine" else held(name, *args, **kwargs),
    )
    bridge = voice_bridge.VoiceConversationBridge.__new__(voice_bridge.VoiceConversationBridge)
    bridge._engine = None
    bridge._looks_like_desktop_objective = lambda _text: False
    assert await bridge._run_cognitive_engine(ASKED) == MOVE


@pytest.mark.parametrize(("said", "denies"), [
    ("I do not have grounded memory evidence for that.", False),
    ("I don't have a memory leak to report.", False),
    ("I don't have access logs for that day, and nothing on the screen names one.", False),
    ("I don't have memory tools.", True),
    ("I don't have memory of past conversations.", True),
    ("I do not have persistent memory between sessions.", True),
])
def test_a_noun_that_only_describes_what_is_missing_is_not_what_is_denied(said, denies):
    assert _left(said) == ("" if denies else said)


@pytest.mark.asyncio
async def test_a_draft_that_was_only_the_denial_is_asked_again_with_what_the_registry_holds(monkeypatch):
    from core.brain.her_turn_as_asked import a_turn_is_asked, as_asked, keep
    from interface.routes import chat_reply_repair

    read = []

    async def asked_again(_message, **_kwargs):
        read.append(as_asked()["messages"][-1]["content"])
        return MOVE

    monkeypatch.setattr(chat_reply_repair, "_asked_again_as_asked", asked_again)
    with a_turn_is_asked():
        keep(prompt=ASKED, messages=[{"role": "user", "content": ASKED}], system_prompt="", max_tokens=256)
        served = await chat_reply_repair._stabilize_user_facing_reply(ASKED, "I don't have access to your screen.")

    assert served == MOVE
    assert len(read) == 1 and "computer_use" in read[0] and read[0].endswith(ASKED)
