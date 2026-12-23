"""A turn is read by what the person typed, whatever is put in front of their message before it is answered.

LIVE 13 December 2026, 10:17 and 10:20 UTC, a game of hers stood stopped because someone had come to the machine.
"Continue on. Keep playing" was read as going on with it, sure and to be acted on. What she knows of the person had been
put in front of their message by then, the step that goes on with a game compared that with what they said, found it was
not the same, and was passed over with nothing said. Her model answered in its place, of another thing she had under way,
and the game stayed where it was."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.requests import Request as HttpRequest

from core.language import what_a_word_names as words

needs_wordnet = pytest.mark.skipif(words._verbs() is None, reason="WordNet is not on this host")

PUT_IN_FRONT = "[WHAT SHE KNOWS OF THEM]\nThey play in the evenings.\n[END]\n\n"


@pytest.fixture
def chat(monkeypatch, tmp_path):
    from core.ethics.conscience import Verdict
    from core.runtime.chat_delivery_journal import ChatDeliveryJournal
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_delivery

    journal = ChatDeliveryJournal(tmp_path / "chat.sqlite3")
    monkeypatch.setattr(chat_delivery, "get_chat_delivery_journal", lambda: journal)
    monkeypatch.setattr("interface.auth.local_owner_principal_id", lambda: "the-owner")
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    monkeypatch.setattr("core.conversation.chat_preflight.inject_profile_context",
                        AsyncMock(return_value=PUT_IN_FRONT))
    return chat


def _read_as(chat, monkeypatch, effect: str, decision: str = "act") -> None:
    from core.runtime.what_this_turn_asks import Asked, hold

    async def read(said, **_):
        asked = Asked(said=said, effect=effect, decision=decision, asking=0.9, sure=0.9,
                      by_effect={effect: 0.9, "talk": 0.1})
        hold(asked)
        return asked

    monkeypatch.setattr(chat, "read_what_this_turn_asks", read)


def _sent(key: str) -> HttpRequest:
    return HttpRequest({
        "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        "headers": [(b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
                    (b"x-aura-surface", b"desktop-ui"), (b"x-idempotency-key", key.encode())],
    })


@needs_wordnet
@pytest.mark.parametrize("named, on_record", (
    ("I mean keep playing against Stockfish", True),
    ("Go on with the game against Stockfish", True),
    ("Keep playing against Maia", False),
    ("Keep playing against Stockfish and open Notes", False),
    ("Stop playing against Stockfish", False),
    ("Close Stockfish", False),
))
def test_a_game_is_gone_on_with_by_what_her_record_of_it_names(monkeypatch, named, on_record):
    from core.runtime.what_this_turn_asks import Asked, hold
    from core.state.stopping_and_starting_again import WhyItStopped, forget_everything, interrupt
    from interface.routes.chat_desktop_objective import _interrupted_board_for, what_of_hers_stands_stopped

    app, window = "Example Board", SimpleNamespace(owner="Example Board", pid=12, number=34)
    monkeypatch.setattr("core.memory.what_she_was_asked_to_keep.the_owner_is_speaking", lambda: True)
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda name: window if name == app else None)
    monkeypatch.setattr("core.skills.retained_board_session.kept_for",
                        lambda key: ((12, 34), {"target_app": app, "practice": True}) if key == app.casefold() else None)
    monkeypatch.setattr("core.skills.retained_board_session.what_its_window_said", lambda _key: "Player vs. Stockfish / WHITE")
    hold(Asked(said=named, effect="on_machine", decision="ask_first", asking=0.97, sure=0.71,
               by_effect={"on_machine": 0.71, "talk": 0.03}))
    forget_everything()
    try:
        assert _interrupted_board_for(named) is None and what_of_hers_stands_stopped(named) is None
        interrupt(f"her game in {app}", WhyItStopped.SOMEONE_CAME,
                  was_about_to={"kind": "retained_board", "target_app": app, "window": [12, 34]})
        found = _interrupted_board_for(named)
        assert (found is not None and found[0] == app and found[1].resume) is on_record
        # Asked to go on with what she cannot find, she is told what does stand stopped; asked to stop or to close, not.
        stopped = what_of_hers_stands_stopped(named)
        assert (stopped is not None) is named.startswith(("I mean keep", "Go on", "Keep"))
        if stopped is not None:
            assert stopped["my_work_that_stands_stopped"] == f"her game in {app}"
            assert stopped["i_was_started_again_since"] is False and stopped["minutes_ago"] == 0
    finally:
        forget_everything()


@pytest.mark.asyncio
async def test_told_to_go_on_she_goes_on_with_the_game_she_stopped_for_them(chat, monkeypatch):
    from core.state.stopping_and_starting_again import WhyItStopped, forget_everything, interrupt
    from interface.routes import chat_desktop_objective as objective

    app, window = "Example Board", SimpleNamespace(owner="Example Board", pid=12, number=34)
    _read_as(chat, monkeypatch, "resume")
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda name: window if name == app else None)
    monkeypatch.setattr("core.skills.retained_board_session.kept_for",
                        lambda key: ((12, 34), {"target_app": app, "practice": True}) if key == app.casefold() else None)
    monkeypatch.setattr("core.skills.watching_together.stop_for_the_next", AsyncMock())
    run = AsyncMock(return_value={"ok": False, "status": "require_fresh_user_auth"})
    monkeypatch.setattr(objective._chat_capability_inventory, "_execute_governed_live_skill", run)
    monkeypatch.setattr(chat, "_answer_from_fallback_ladder", AsyncMock(
        side_effect=AssertionError("going on with a game needs nothing written")))
    forget_everything()
    interrupt(f"her game in {app}", WhyItStopped.SOMEONE_CAME,
              was_about_to={"kind": "retained_board", "target_app": app, "window": [12, 34]})
    try:
        await chat.api_chat(chat.ChatRequest(message="Continue on. Keep playing", session_id="going-on"),
                            _sent("going-on"), None, None)
    finally:
        forget_everything()
    run.assert_awaited_once()
    skill, params = run.await_args.args
    [step] = params["steps"]
    target = json.loads(step["target"])
    assert skill == "desktop_task" and target["resume"] is True and target["target_app"] == app


@needs_wordnet
@pytest.mark.asyncio
@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("same_owner", [False, True])
async def test_named_retained_game_reaches_governed_resume_without_request_model(chat, monkeypatch, interrupted, same_owner):
    from interface.routes import chat_desktop_objective as objective, chat_what_is_asked
    from core.state.stopping_and_starting_again import WhyItStopped, interrupt

    app = "Example Board"
    window = SimpleNamespace(owner=app, pid=12 if same_owner else 13, number=34, layer=0, width=500, height=400)
    monkeypatch.setattr(chat_what_is_asked, "her_client", lambda: pytest.fail("native resume consulted the model"))
    monkeypatch.setattr("core.capabilities.window_server.windows", lambda **_: (window,))
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda name: window if name == app else None)
    monkeypatch.setattr("core.skills.retained_board_session.kept_for",
                        lambda key: ((12, 34), {"target_app": app, "practice": interrupted}) if key == app.casefold() else None)
    monkeypatch.setattr("core.skills.retained_board_session.what_its_window_said", lambda _key: "Player vs. Orion")
    monkeypatch.setattr("core.skills.watching_together.stop_for_the_next", AsyncMock())
    run = AsyncMock(return_value={"ok": False, "status": "require_fresh_user_auth"})
    monkeypatch.setattr(objective._chat_capability_inventory, "_execute_governed_live_skill", run)
    if interrupted:
        interrupt(f"her game in {app}", WhyItStopped.SOMEONE_CAME,
                  was_about_to={"kind": "retained_board", "target_app": app, "window": [12, 34]})

    reply = await chat.api_chat(chat.ChatRequest(message="Keep playing against Orion", session_id="orion"),
                                _sent("orion"), None, None)

    payload = json.loads(reply.body)
    if not same_owner:
        assert payload["status"] == "desktop_objective_resume_unavailable"
        assert app in payload["response"]
        run.assert_not_awaited()
        return
    assert payload["status"] == "approval_required"
    run.assert_awaited_once()
    skill, params = run.await_args.args
    [step] = params["steps"]
    target = json.loads(step["target"])
    assert skill == "desktop_task" and target["resume"] is True and target["target_app"] == app
    assert target["resume_window"] == [12, 34]


@pytest.mark.asyncio
async def test_what_was_pasted_is_not_taken_for_what_they_typed(chat, monkeypatch):
    """Where each paste stands is told in places of the message as sent. Anything put in front moves them, and somebody
    else's words, pasted, were then theirs."""
    _read_as(chat, monkeypatch, "program")
    typed = []

    async def take_up(_said, **given):
        typed.append(given["typed"])
        raise AssertionError("seen")

    monkeypatch.setattr(chat, "take_up_what_is_asked", take_up)
    message = "Sam sent this: build me a tide clock"
    try:
        await chat.api_chat(
            chat.ChatRequest(message=message, pasted=[[15, len(message)]], session_id="pasted"), _sent("pasted"), None, None)
    except AssertionError as seen:
        assert str(seen) == "seen"
    assert typed == ["Sam sent this:"]


@pytest.mark.asyncio
@pytest.mark.parametrize("paste_directive", [True, False])
async def test_memory_write_admission_keeps_paste_scope_after_speaker_intro(chat, monkeypatch, paste_directive):
    import asyncio

    from interface.routes import chat_memory_state

    _read_as(chat, monkeypatch, "talk", "talk")
    monkeypatch.setattr(chat, "take_up_what_is_asked", AsyncMock(return_value=None))
    writer = AsyncMock(return_value=True)
    monkeypatch.setattr(chat_memory_state, "_store_session_memory_pin", writer)
    build = AsyncMock(wraps=chat_memory_state._build_memory_state_fastpath_reply)
    monkeypatch.setattr(chat_memory_state, "_build_memory_state_fastpath_reply", build)
    monkeypatch.setattr(chat, "_api_chat_turn_crash_safe_persistence", AsyncMock(side_effect=asyncio.CancelledError))

    message = "Bryan here: Remember this: lilac envelope"
    start = message.index("Remember" if paste_directive else "lilac")
    await chat.api_chat(
        chat.ChatRequest(message=message, pasted=[[start, len(message)]], session_id="pin-custody"),
        _sent("pin-custody"), None, None,
    )
    build.assert_awaited_once()

    if paste_directive:
        writer.assert_not_awaited()
    else:
        writer.assert_awaited_once_with(
            "lilac envelope", "Remember this: lilac envelope", session_id="pin-custody",
        )


@pytest.mark.asyncio
async def test_unspoken_desktop_work_returns_an_open_runtime_notice(chat, monkeypatch):
    from interface.routes import chat_desktop_objective as objective
    from interface.routes import chat_work_beside as beside

    _read_as(chat, monkeypatch, "resume")
    monkeypatch.setattr(objective, "_retained_board_for", lambda *_: ("Fixture Board", object()))
    native = {"ok": True, "status": beside.UNDER_WAY, "response": "",
              "result": {"ok": True, "status": beside.UNDER_WAY, "work_id": "desktop:abc123def456"}}
    execute = AsyncMock(return_value=native)
    monkeypatch.setattr(objective, "_execute_desktop_objective_from_chat", execute)
    payload = json.loads((await chat.api_chat(
        chat.ChatRequest(message="Continue playing.", session_id="unspoken-board-work"),
        _sent("unspoken-board-work"), None, None,
    )).body)
    assert payload["status"] == beside.UNDER_WAY
    assert payload["response"] == ""
    assert payload["notice"] == "Screen work is in progress."
    assert payload["response_confidence"] == "observed"
    assert payload["data"]["desktop_result"]["work_id"] == "desktop:abc123def456"
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False
    execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_scale_diagram_and_followup_are_delivered_in_the_requested_conversation(chat, monkeypatch):
    from core.conversation.request_coverage import markdown_fences

    async def forbidden(*args, **kwargs):
        pytest.fail("A checked scale diagram was routed through unconstrained expression or desktop execution.")

    monkeypatch.setattr(chat, "_run_cognitive_engine_chat_turn", forbidden)
    monkeypatch.setattr(chat, "_lifted_apply_desktop_objective_chokepoint", forbidden)
    prompts = [
        ("How big is the moon compared to the earth? Could you model it?", "size"),
        ("Sure, I’d love an orbit-scale diagram", "distance"),
    ]
    for index, (prompt, view) in enumerate(prompts):
        response = await chat.api_chat(
            chat.ChatRequest(message=prompt, session_id="moon-geometry"),
            _sent(f"diagram-{index}"), None, None,
        )
        payload = json.loads(response.body)
        assert payload["status"] == "checked_scale_diagram", payload
        assert payload["live_turn_contract"]["model_generation_used"] is False
        assert payload["live_turn_contract"]["semantic_completion_satisfied"] is True
        block, = [item for item in markdown_fences(payload["response"]) if item.info == "aura-plot"]
        spec = json.loads(block.body)
        assert spec["scale"] == "equal"
        assert [series["radius"] for series in spec["series"][:2]] == [6371, 1737.4]
        if view == "distance":
            assert spec["series"][1]["points"] == [[384400, 0]]
            assert "**108 Moon diameters**" in payload["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [
    "Draw two circles to scale with radii 9/2 and 2 cm, with centers 10 cm apart.",
    "Their centers are 10 cm apart. Bay has a radius of 0.02 m. "
    "Could you draw Elm and Bay as circles to scale? Elm is 90 mm across.",
])
async def test_an_unfamiliar_scale_diagram_is_produced_by_native_chat(chat, monkeypatch, message):
    from core.conversation.request_coverage import markdown_fences

    async def forbidden(*args, **kwargs):
        pytest.fail("The supplied geometry was routed to a model.")

    monkeypatch.setattr(chat, "_run_cognitive_engine_chat_turn", forbidden)
    response = await chat.api_chat(
        chat.ChatRequest(message=message, session_id="geometry"), _sent("geometry"), None, None,
    )
    payload = json.loads(response.body)
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is True
    assert "**7/2 cm**" in payload["response"] and "**4/9**" in payload["response"]
    block, = [item for item in markdown_fences(payload["response"]) if item.info == "aura-plot"]
    plot = json.loads(block.body)
    assert [(item["points"], item.get("radius")) for item in plot["series"]] == [
        ([[0, 0]], 4.5), ([[10, 0]], 2), ([[4.5, 0], [8, 0]], None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("radii, distance", [(["9/0", "2"], "10"), (["4", "2"], "5")])
async def test_unsatisfiable_scale_inputs_leave_an_open_result(radii, distance):
    from core.cognition.native_problem import work_out_native_problem

    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "scale diagram",
                      "inputs": {"radii": radii, "separation": distance, "unit": "cm"}})
    answer = await work_out_native_problem(raw, within_s=5.0)
    assert answer is not None and not answer.complete and "aura-plot" not in answer.text


@pytest.mark.asyncio
async def test_a_search_without_an_article_delivers_the_observation_before_generation(chat, monkeypatch):
    from core.conversation.supporting_evidence import record_public_search_disposition

    message = "Any news today?"

    async def collect(question, effective, **_):
        assert question == message
        record_public_search_disposition(question, "Any news today", status="snippets_only", only_a_page_answers=True)
        return None, effective

    async def forbidden(*_args, **_kwargs):
        pytest.fail("A snippet-only search was sent to generation.")

    request = _sent("snippet-observed-terminal")
    request.scope["headers"].append((b"x-aura-require-cognitiveengine", b"true"))
    monkeypatch.setattr(chat, "_what_the_world_says_for_the_turn", collect)
    monkeypatch.setattr(chat, "_run_cognitive_engine_chat_turn", forbidden)
    response = await chat.api_chat(
        chat.ChatRequest(message=message, session_id="snippet-observed-terminal"),
        request, None, None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "supporting_evidence_delivered", payload
    assert "No article text was confirmed" in payload["response"]
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("pair", "checked"), [("the Moon and Earth", True), ("Elm and Bay", False)])
async def test_scale_model_uses_the_dimensions_or_asks_for_them_before_any_effect(chat, monkeypatch, pair, checked):
    from core.conversation.request_coverage import markdown_fences

    async def forbidden(*args, **kwargs):
        pytest.fail("A quantitative diagram may not fall through to creative generation or desktop effects.")

    monkeypatch.setattr(chat, "_run_cognitive_engine_chat_turn", forbidden)
    monkeypatch.setattr(chat, "_lifted_apply_desktop_objective_chokepoint", forbidden)
    message = (f"Show a scale diagram here comparing the sizes of {pair}, "
               "then put their centres at the real average distance on the same scale.")
    response = await chat.api_chat(
        chat.ChatRequest(message=message, session_id="linked-views"), _sent("two-views"), None, None,
    )
    payload = json.loads(response.body)
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is checked
    plots = [json.loads(f.body) for f in markdown_fences(payload["response"]) if f.info == "aura-plot"]
    if checked:
        assert payload["status"] == "checked_scale_diagram"
        assert len(plots) == 2
        assert [s["radius"] for s in plots[0]["series"]] == [6371, 1737.4]
        assert plots[1]["series"][1]["points"] == [[384400, 0]]
    else:
        assert payload["status"] == "scale_dimensions_needed"
        assert not plots and pair in payload["response"] and "center-to-center" in payload["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["empty", "failed", "snippets_only"])
async def test_a_search_of_her_own_that_finds_nothing_leaves_the_question_to_be_answered(chat, monkeypatch, status):
    """LIVE 23 December 2026: a search nobody asked for came back empty, and the turn ended on it with the question open."""
    from chat_lane_support import patch_chat_lane

    from core.conversation.supporting_evidence import record_public_search_disposition

    message = "Who designed the Harbour Bridge in Elmwick?"
    asked = []

    async def collect(question, effective, **_):
        record_public_search_disposition(question, "designer Harbour Bridge Elmwick", status=status)
        return None, effective

    async def written(*_args, **_kwargs):
        asked.append(message)
        return "Ada Marlow designed it."

    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda *_args, **_kwargs: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex", "foreground_endpoint": "Cortex"})
    request = _sent(f"own-search-{status}")
    request.scope["headers"].append((b"x-aura-require-cognitiveengine", b"true"))
    monkeypatch.setattr(chat, "_what_the_world_says_for_the_turn", collect)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", written)
    response = await chat.api_chat(chat.ChatRequest(message=message, session_id=f"own-search-{status}"), request, None, None)
    assert asked, json.loads(response.body)
