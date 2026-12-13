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


def _read_as(chat, monkeypatch, effect: str) -> None:
    from core.runtime.what_this_turn_asks import Asked, hold

    async def read(said, **_):
        asked = Asked(said=said, effect=effect, decision="act", asking=0.9, sure=0.9,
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
