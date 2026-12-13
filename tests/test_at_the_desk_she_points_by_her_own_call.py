"""Desktop effect contracts and the desktop observation speaking path."""
from __future__ import annotations

import asyncio
import json
import time

import pytest

from core.brain import her_unprompted_turn as turn
from core.capabilities.permission_model import PermissionRiskModel
from core.executive.execution_policy import classify_execution_risk, resolve_execution_effect_scope
from core.executive.standing_authority import (
    DESK_COMPANY_GRANT,
    DESK_COMPANY_ORIGIN,
    DESK_COMPANY_TOOLS,
)
from core.skills.at_the_desk import PointAtOnScreenSkill, tool_definitions
from core.skills.catalog_policy import DESK_COMPANY_TOOLS as CATALOGUED_DESK_TOOLS
from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN
from tests.test_standing_authority import _manager

POINT = {"words": "Back"}


def _rated(tool, args):
    scope = resolve_execution_effect_scope(tool, args)
    return scope, classify_execution_risk(tool, args, effect_scope=scope)


def test_the_grant_names_exactly_her_desk_tools_and_her_desk_turn():
    assert DESK_COMPANY_TOOLS == CATALOGUED_DESK_TOOLS == set(tool_definitions())
    assert turn.DESK_ORIGIN == DESK_COMPANY_ORIGIN
    assert DESK_COMPANY_TOOLS <= NOT_OFFERED_TO_A_TURN, "a conversational turn was offered a desk tool"


@pytest.mark.asyncio
async def test_her_desk_turn_holds_a_lease_to_point():
    scope, risk = _rated("point_at_on_screen", POINT)
    decision = await _manager().issue_child_lease("point_at_on_screen", POINT, origin=DESK_COMPANY_ORIGIN,
                                                  effect_scope=scope, risk_level=risk)
    assert decision.approved, decision.reason
    assert decision.grant_id == DESK_COMPANY_GRANT


@pytest.mark.asyncio
@pytest.mark.parametrize(("tool", "args", "origin"), [
    ("point_at_on_screen", POINT, "autonomous_initiative"),
    ("point_at_on_screen", {"words": "Back", "x": 10}, DESK_COMPANY_ORIGIN),
    ("point_at_on_screen", {"words": "  "}, DESK_COMPANY_ORIGIN),
    ("os_manipulation", {"action": "click", "x": 10, "y": 10}, DESK_COMPANY_ORIGIN),
    ("computer_use", {"action": "type", "text": "hello"}, DESK_COMPANY_ORIGIN),
])
async def test_the_grant_covers_nothing_else(tool, args, origin):
    scope, risk = _rated(tool, args)
    decision = await _manager().issue_child_lease(tool, args, origin=origin, effect_scope=scope, risk_level=risk)
    assert not (decision.approved and decision.grant_id == DESK_COMPANY_GRANT)


@pytest.mark.asyncio
async def test_pointing_within_the_grant_needs_no_person_and_without_it_still_does(monkeypatch):
    manager = _manager()
    monkeypatch.setattr("core.executive.standing_authority.get_standing_authority_manager", lambda: manager)
    tool, args = "point_at_on_screen", POINT
    scope, risk = _rated(tool, args)
    assert (scope, risk) == ("foreground_desktop_control", "high")
    lease = await manager.issue_child_lease(tool, args, origin=DESK_COMPANY_ORIGIN, effect_scope=scope,
                                            risk_level=risk)
    model = PermissionRiskModel()

    def asked(context):
        return model.check_permission("tool_execution", f"tool:{tool}", context, effect_scope=scope,
                                      execution_risk=risk)

    held = asked({**lease.context, "tool": tool, "origin": DESK_COMPANY_ORIGIN, "authority_arguments": args})
    assert held.approved and not held.requires_confirmation
    assert DESK_COMPANY_GRANT in held.reason
    bare = asked({"tool": tool, "origin": DESK_COMPANY_ORIGIN})
    assert not bare.approved and bare.requires_confirmation
    forged = asked({"tool": tool, "origin": DESK_COMPANY_ORIGIN, "standing_authority_grant_id": DESK_COMPANY_GRANT})
    assert not forged.approved and forged.requires_confirmation


def test_the_skill_draws_what_she_names_as_hers_to_draw(monkeypatch):
    from core.perception import screen_highlight

    drawn: dict[str, object] = {}

    async def highlight(needle, **kwargs):
        drawn.update(needle=needle, **kwargs)
        return screen_highlight.HighlightResult(shown=True, reason="drawn", matched_text=needle)

    monkeypatch.setattr(screen_highlight, "highlight", highlight)

    result = asyncio.run(PointAtOnScreenSkill().execute({"words": " Back "}, {}))

    assert drawn == {"needle": "Back", "invited": True}
    assert result["ok"] is True and "Back" in result["summary"]


def test_a_ring_that_was_not_drawn_says_why(monkeypatch):
    from core.perception import screen_highlight

    async def highlight(needle, **kwargs):
        return screen_highlight.HighlightResult(shown=False, reason="a private window is in the foreground")

    monkeypatch.setattr(screen_highlight, "highlight", highlight)

    result = asyncio.run(PointAtOnScreenSkill().execute({"words": "Back"}, {}))

    assert result["ok"] is False and result["error"] == "a private window is in the foreground"


class _HerCortex:
    def __init__(self, result):
        self.result, self.asked = result, {}

    async def generate_text_async(self, prompt, **kwargs):
        self.asked = {"prompt": prompt, **kwargs}
        return self.result

    async def think_and_act(self, *args, **kwargs):
        pytest.fail("desktop observation composition must not call the action loop")


def _her_desk_turn(monkeypatch, result, conversation):
    cortex = _HerCortex(result)
    monkeypatch.setattr("core.together.remarks.said_since", lambda began: conversation)
    gate = type("Gate", (), {"_mlx_client": cortex})()
    monkeypatch.setattr("core.runtime.service_access.resolve_inference_gate", lambda default=None: gate)
    monkeypatch.setattr("core.brain.llm_health_router.a_person_is_waiting_for_her_model", lambda: False)

    async def lease(**_kwargs):
        return object()

    monkeypatch.setattr("core.brain.llm_health_router.acquire_external_generation_gate_lease", lease)
    monkeypatch.setattr("core.brain.llm_health_router.release_external_generation_gate_lease", lambda _lease: None)
    said = asyncio.run(turn.her_turn_at_the_desk("WHAT IS ON THE SCREEN", "ChatGPT\n< Back", least_s=1.0))
    return said, cortex.asked


def test_her_desk_turn_speaks_from_conversation_and_screen_evidence(monkeypatch):
    now = time.time()
    conversation = [(now - 60.0, "user", "Can you see the back button?"), (now - 30.0, "assistant", "One moment.")]
    said, asked = _her_desk_turn(monkeypatch, "The back button is at the top left.", conversation)

    assert said == "The back button is at the top left."
    assert asked["prompt"] == ""
    assert [message["role"] for message in asked["messages"]] == ["user", "assistant", "runtime_evidence"]
    assert "< Back" in asked["messages"][-1]["content"]
    assert not any(key in asked for key in ("tools", "context", "native_tools_only"))
    assert asked["origin"] == DESK_COMPANY_ORIGIN
    assert asked["cognitive_mode"] == turn._HER_MODE
    from core.runtime.structured_input import A_CLOSED_QUESTIONS_FLOOR

    assert asked["max_tokens"] == A_CLOSED_QUESTIONS_FLOOR


def test_a_desktop_reply_cannot_execute_or_publish_a_tool_call(monkeypatch):
    tool_call = (
        "<tool_call>\n<function=point_at_on_screen>\n<parameter=words>\nBack\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    said, _ = _her_desk_turn(monkeypatch, tool_call, [])
    assert said == ""


def test_an_earlier_sitting_is_not_the_conversation_her_desk_turn_answers(monkeypatch):
    long_ago = time.time() - 8 * 3600
    said, asked = _her_desk_turn(monkeypatch, "That page is the submit form for r/ResearchML.", [
        (long_ago, "user", "Can you highlight the back button?"), (long_ago + 90, "assistant", "No tool for that.")])

    assert said.startswith("That page")
    assert [message["role"] for message in asked["messages"]] == ["user", "runtime_evidence"]
    assert "back button" not in str(asked["messages"])


def test_the_loop_follows_a_conversation_in_place_of_a_request():
    from core.brain.llm.mlx_client_tool_results import (
        _how_the_loop_generates,
        _what_the_loop_answers,
    )

    conversation = [{"role": "user", "content": "Hi."}, {"role": "runtime_evidence", "content": "## SCREEN"}]
    assert _what_the_loop_answers("", conversation) == conversation
    assert _what_the_loop_answers("Read the file.", None) == [{"role": "user", "content": "Read the file."}]
    assert _how_the_loop_generates({"work_in_background": True, "origin": "x", "cognitive_mode": "reflective"}) == {
        "origin": "x", "is_background": True, "cognitive_mode": "reflective"}
    assert _how_the_loop_generates({}) == {}


def test_only_her_own_passes_carry_bryans_standing_yes():
    from core.executive.standing_authority import OWN_GOAL_ORIGIN, carries_bryans_standing_yes

    assert carries_bryans_standing_yes(DESK_COMPANY_ORIGIN, "point_at_on_screen")
    assert carries_bryans_standing_yes(OWN_GOAL_ORIGIN, "edit_draft")
    assert not carries_bryans_standing_yes(DESK_COMPANY_ORIGIN, "edit_draft")
    assert not carries_bryans_standing_yes(OWN_GOAL_ORIGIN, "point_at_on_screen")
    assert not carries_bryans_standing_yes("autonomous_initiative", "point_at_on_screen")


@pytest.fixture
def her_permission_model():
    """Her permission model where her capability engine asks for it, as in her running app.

    Without one registered, the engine skips the permission gate, and on 16 November 2026 a test of the whole chain
    passed while her live runtime refused the same call there, before any lease existed.
    """
    from core.capabilities.permission_model import PermissionRiskModel
    from core.container import ServiceContainer

    model = PermissionRiskModel()
    ServiceContainer.register_instance("permission_model", model, required=False)
    yield model
    ServiceContainer.unregister("permission_model")


@pytest.mark.asyncio
async def test_her_capability_engine_runs_her_call_from_the_desk_and_from_nowhere_else(monkeypatch, her_permission_model):
    """16 November 2026: with the grant and the permission model answering, the constitution still held the call
    for a fresh confirmation (runtime_setting_user_confirmation_required:approval_mode_destructive)."""
    from core.capability_engine import CapabilityEngine
    from core.perception import screen_highlight

    async def highlight(needle, **kwargs):
        return screen_highlight.HighlightResult(shown=True, reason="drawn", matched_text=needle)

    monkeypatch.setattr(screen_highlight, "highlight", highlight)
    engine = CapabilityEngine()

    at_the_desk = await engine.execute("point_at_on_screen", dict(POINT),
                                       context={"origin": DESK_COMPANY_ORIGIN, "requested_by": "aura"})
    elsewhere = await engine.execute("point_at_on_screen", dict(POINT),
                                     context={"origin": "autonomous_initiative", "requested_by": "aura"})

    assert at_the_desk.get("ok") is True, at_the_desk
    assert elsewhere.get("ok") is not True, elsewhere


@pytest.mark.asyncio
async def test_exact_owner_request_reaches_desktop_through_real_governance(monkeypatch, her_permission_model):
    from core.capability_engine import CapabilityEngine
    from core.container import ServiceContainer
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.executive import action_confirmation
    from core.perception import screen_highlight
    from core.runtime import runtime_settings
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_preflight
    from interface.routes.chat_registered_binding import run_registered_binding

    calls = []

    async def highlight(needle, *, requested):
        calls.append((needle, requested))
        return screen_highlight.HighlightResult(shown=True, reason="drawn", matched_text=needle)

    async def log_exchange(*args, **kwargs):
        return None

    monkeypatch.setattr(screen_highlight, "highlight", highlight)
    monkeypatch.setattr(chat_preflight, "_log_exchange", log_exchange)
    confirmations = action_confirmation.ActionConfirmationRegistry()
    monkeypatch.setattr(action_confirmation, "get_action_confirmation_registry", lambda: confirmations)
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "destructive")

    async def request(turn: str, label: str):
        with (bind_shared_past_scope(SharedPastScope("desk-session", "principal", "owner")),
              bind_turn_evidence_custody(session_id="desk-session", turn_id=turn), bind_turn(TurnOutcome())):
            response = await run_registered_binding(f"Highlight '{label}' on the screen.")
        return json.loads(response.body)

    ServiceContainer.register_instance("capability_engine", CapabilityEngine(), required=False)
    try:
        held = await request("held-turn", "Back")
        assert held["status"] == "approval_required" and not calls
        confirmations.authorize(held["approval"]["challenge_id"])
        changed = await request("changed-turn", "Next")
        assert changed["status"] == "approval_required" and not calls
        approved = await request("approved-turn", "Back")
        assert approved["status"] == "bound_operation_observed", approved
        repeated = await request("repeated-turn", "Back")
        assert repeated["status"] == "approval_required"
    finally:
        ServiceContainer.unregister("capability_engine")

    assert calls == [("Back", True)]


SHOWS = {"show_page": {"url": "https://docs.python.org/3/library/asyncio.html"},
         "reveal_file": {"path": "~/Desktop/notes.txt"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", sorted(SHOWS))
async def test_her_desk_turn_holds_a_lease_to_show_him_something(tool):
    """Bryan, 15 November 2026: "highlight, show me something, literally anything OS related"."""
    scope, risk = _rated(tool, SHOWS[tool])
    decision = await _manager().issue_child_lease(tool, SHOWS[tool], origin=DESK_COMPANY_ORIGIN,
                                                  effect_scope=scope, risk_level=risk)
    assert decision.approved, decision.reason
    assert decision.grant_id == DESK_COMPANY_GRANT


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["javascript:alert(1)", "file:///etc/passwd", "https://user:pass@example.com/",
                                 "x-apple-systempreferences:com.apple.preference.security", "https://"])
async def test_what_she_shows_from_the_desk_is_a_web_page(url):
    args = {"url": url}
    scope, risk = _rated("show_page", args)
    decision = await _manager().issue_child_lease("show_page", args, origin=DESK_COMPANY_ORIGIN,
                                                  effect_scope=scope, risk_level=risk)
    assert not (decision.approved and decision.grant_id == DESK_COMPANY_GRANT)


@pytest.mark.parametrize("observed", ["https://docs.python.org/3/library/asyncio.html", "https://example.org/"])
def test_a_page_she_shows_opens_in_a_new_tab(monkeypatch, observed):
    from types import SimpleNamespace

    from core.skills.at_the_desk import ShowPageSkill

    opened: list[tuple[str, bool]] = []

    class Browser:
        async def open_url(self, url, new_tab=True):
            opened.append((url, new_tab))
            return SimpleNamespace(success=True, error="")

        async def current_page(self):
            return {"url": observed}

    monkeypatch.setattr("core.runtime.service_registry.get_runtime_service",
                        lambda name, default=None: Browser() if name == "browser_controller" else default)

    shown = asyncio.run(ShowPageSkill().execute(dict(SHOWS["show_page"]), {}))
    refused = asyncio.run(ShowPageSkill().execute({"url": "javascript:alert(1)"}, {}))

    assert shown["ok"] is True and opened == [(SHOWS["show_page"]["url"], True)]
    assert shown["effect_verified"] is (observed == SHOWS["show_page"]["url"])
    assert shown["manual_reconciliation_required"] is not shown["effect_verified"]
    assert refused["ok"] is False and len(opened) == 1


def test_a_file_she_shows_is_selected_in_finder_and_nothing_is_run(monkeypatch):
    from core.skills.at_the_desk import RevealFileSkill

    revealed: list[str] = []

    class Broker:
        async def reveal_in_finder(self, path):
            revealed.append(path)
            return path.endswith("notes.txt")

    monkeypatch.setattr("core.capabilities.file_broker.get_file_broker", lambda: Broker())

    shown = asyncio.run(RevealFileSkill().execute(dict(SHOWS["reveal_file"]), {}))
    outside = asyncio.run(RevealFileSkill().execute({"path": "/System/Library/CoreServices"}, {}))

    assert shown["ok"] is True and outside["ok"] is False
    assert shown["input_dispatched"] is True and shown["effect_verified"] is False
    assert shown["manual_reconciliation_required"] is True
    assert revealed == ["~/Desktop/notes.txt", "/System/Library/CoreServices"]


@pytest.mark.asyncio
async def test_her_capability_engine_shows_a_page_from_the_desk_and_from_nowhere_else(monkeypatch,
                                                                                      her_permission_model):
    from types import SimpleNamespace

    from core.capability_engine import CapabilityEngine

    opened: list[str] = []

    class Browser:
        async def open_url(self, url, new_tab=True):
            opened.append(url)
            return SimpleNamespace(success=True, error="")

    monkeypatch.setattr("core.runtime.service_registry.get_runtime_service",
                        lambda name, default=None: Browser() if name == "browser_controller" else default)
    engine = CapabilityEngine()

    at_the_desk = await engine.execute("show_page", dict(SHOWS["show_page"]),
                                       context={"origin": DESK_COMPANY_ORIGIN, "requested_by": "aura"})
    elsewhere = await engine.execute("show_page", dict(SHOWS["show_page"]),
                                     context={"origin": "autonomous_initiative", "requested_by": "aura"})

    assert at_the_desk.get("ok") is True, at_the_desk
    assert elsewhere.get("ok") is not True, elsewhere
    assert opened == [SHOWS["show_page"]["url"]]


def test_what_she_has_decided_to_say_here_comes_before_her_background_work(monkeypatch):
    """LIVE 16 November 2026, 08:31: her desk turn waited out its time behind her goal pass, "her model is held for
    something else", and nothing was said."""
    from core.brain import llm_health_router_gate_owners as owners

    asked_to_stop: list[str] = []
    seen_waiting: list[bool] = []
    monkeypatch.setattr(owners, "_background_stands_aside", lambda reason: asked_to_stop.append(reason))
    cortex = _HerCortex("That form wants one thing you built.")
    monkeypatch.setattr("core.together.remarks.said_since", lambda began: [])
    gate = type("Gate", (), {"_mlx_client": cortex})()
    monkeypatch.setattr("core.runtime.service_access.resolve_inference_gate", lambda default=None: gate)
    monkeypatch.setattr("core.brain.llm_health_router.a_person_is_waiting_for_her_model", lambda: False)

    async def lease(**_kwargs):
        seen_waiting.append(owners.a_person_is_waiting_for_her_model())
        return object()

    monkeypatch.setattr("core.brain.llm_health_router.acquire_external_generation_gate_lease", lease)
    monkeypatch.setattr("core.brain.llm_health_router.release_external_generation_gate_lease", lambda _lease: None)

    said = asyncio.run(turn.her_turn_at_the_desk("WHAT IS ON THE SCREEN", "TextEdit\nDescribe it.", least_s=1.0))

    assert said.startswith("That form")
    assert seen_waiting == [True], "her background work reads someone waiting while she waits for her model"
    assert len(asked_to_stop) == 1 and "something to say" in asked_to_stop[0]
    assert owners.a_person_is_waiting_for_her_model() is False, "the wait ends with her turn"


def test_a_call_to_a_tool_she_was_not_offered_goes_back_to_her_and_is_never_her_words(monkeypatch):
    """LIVE 16 November 2026, 11:23 local: her desk turn called "point_at_on_words", which was never offered; the loop
    read a call it could not match as her answer, and the bubble showed "<tool_call> <function=point_at_on_words>"."""
    from core.brain.llm.mlx_client import MLXLocalClient
    from core.container import ServiceContainer

    executed: list[str] = []

    class Engine:
        async def execute(self, name, args, context=None, **_kwargs):
            executed.append(name)
            return {"ok": True, "result": "drawn"}

    replies = iter([
        "<tool_call>\n<function=point_at_on_words>\n<parameter=words>\nBack\n</parameter>\n</function>\n</tool_call>",
        "That form wants one thing you built, five levels down.",
    ])
    seen: list[list[dict]] = []

    async def generate(_prompt, *, messages, **_kwargs):
        seen.append([dict(message) for message in messages])
        return next(replies)

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(
        lambda name, default=None: Engine() if name == "capability_engine" else default))
    client = MLXLocalClient.__new__(MLXLocalClient)
    client.max_tokens, client.model_path, client.generate_text_async = 512, "her-cortex", generate

    out = asyncio.run(client.think_and_act("", "", tools=tool_definitions(), max_turns=2,
                                           conversation=[{"role": "user", "content": "## WHAT IS ON THE SCREEN\nBack"}]))

    assert out["content"] == "That form wants one thing you built, five levels down."
    assert executed == [], "nothing she was not offered ran"
    assert "no tool by that name was offered" in str(seen[1][-1]["content"])


def test_her_look_at_the_screen_reaches_her_model_as_her_own_call_not_the_persons_turn(monkeypatch):
    """LIVE 17 November 2026, 09:50 and 12:08 local: the screen went in as the person's turn under a heading, and her
    remarks were "Here's what I can see on your screen:" and "What can I help you with? Are you looking to: ..."."""
    import time

    from core.brain.her_unprompted_turn import A_LOOK_AT_THE_SCREEN, her_conversation_now_with

    reading = "TextEdit\nDescribe a project you led."
    monkeypatch.setattr("core.together.remarks.said_since",
                        lambda _began: [(time.time() - 60.0, "user", "I'm on the second question."),
                                        (time.time() - 30.0, "assistant", "Take your time.")])
    messages = her_conversation_now_with("WHAT IS ON THE SCREEN", reading, looked_with=A_LOOK_AT_THE_SCREEN)
    assert [m["role"] for m in messages] == ["user", "assistant", "assistant", "tool"]
    call = messages[-2]["tool_calls"][0]["function"]
    assert call == {"name": "computer_use", "arguments": {"action": "read_screen_text"}}
    assert messages[-1]["content"] == reading and messages[-1]["tool_call_id"] == messages[-2]["tool_calls"][0]["id"]
    assert not any(m["role"] == "user" and reading in str(m["content"]) for m in messages)

    monkeypatch.setattr("core.together.remarks.said_since", lambda _began: [])
    alone = her_conversation_now_with("WHAT IS ON THE SCREEN", reading, looked_with=A_LOOK_AT_THE_SCREEN)
    assert alone[0] == {"role": "user", "content": ""}, "with nobody's words, the person is there and says nothing"
    assert [m["role"] for m in alone] == ["user", "assistant", "tool"]

    monkeypatch.setattr("core.together.remarks.said_since",
                        lambda _began: [(time.time() - 5.0, "user", "What's this error?")])
    waiting = her_conversation_now_with("WHAT IS ON THE SCREEN", reading, looked_with=A_LOOK_AT_THE_SCREEN)
    assert waiting[-1]["role"] != "user" and waiting[-2] == {"role": "user", "content": "What's this error?"}


def test_what_she_has_to_say_here_stops_no_work_somebody_asked_for(monkeypatch):
    """LIVE 24 November 2026, 06:43: a remark of hers stopped a mend of a game she had been asked for at 1,222 tokens."""
    from core.brain import llm_health_router_gate_owners as owners
    from core.runtime import work_somebody_asked_for

    asked_to_stop: list[str] = []
    seen_waiting: list[bool] = []
    monkeypatch.setattr(owners, "_background_stands_aside", lambda reason: asked_to_stop.append(reason))
    cortex = _HerCortex("That form wants one thing you built.")
    monkeypatch.setattr("core.together.remarks.said_since", lambda began: [])
    gate = type("Gate", (), {"_mlx_client": cortex})()
    monkeypatch.setattr("core.runtime.service_access.resolve_inference_gate", lambda default=None: gate)
    monkeypatch.setattr("core.brain.llm_health_router.a_person_is_waiting_for_her_model", lambda: False)

    async def lease(**_kwargs):
        seen_waiting.append(owners.a_person_is_waiting_for_her_model())
        return object()

    monkeypatch.setattr("core.brain.llm_health_router.acquire_external_generation_gate_lease", lease)
    monkeypatch.setattr("core.brain.llm_health_router.release_external_generation_gate_lease", lambda _lease: None)
    work_somebody_asked_for.begun("a game")
    try:
        said = asyncio.run(turn.her_turn_at_the_desk("WHAT IS ON THE SCREEN", "TextEdit\nDescribe it.", least_s=1.0))
    finally:
        work_somebody_asked_for.ended("a game")

    assert said.startswith("That form"), "it is still said, between two steps of the work"
    assert asked_to_stop == [] and seen_waiting == [False]
