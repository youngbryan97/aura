"""A typed reply is shown in the window that asked for it as it is written, and nowhere else."""
from __future__ import annotations

import ast
import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.conversation.reply_stream import (
    ReplyStreamChannel,
    active_reply_stream,
    bind_reply_stream,
)
from interface.routes import chat_reply_as_it_forms as forms

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sent(monkeypatch):
    from interface.websocket_manager import ws_manager

    out: list[dict] = []
    monkeypatch.setattr(
        ws_manager, "reply_preview_sender",
        lambda channel: (
            lambda event: out.append({k: v for k, v in event.items() if k not in ("timestamp", "type")})
        ) if channel == "window" else None,
    )
    monkeypatch.setattr(forms, "SENT_EVERY_S", 0.0)
    return out


def _asked_from(monkeypatch, key: str | None):
    from core.runtime import chat_delivery_progress

    monkeypatch.setattr(chat_delivery_progress, "current_chat_delivery_identity", lambda: {"idempotency_key": key} if key else None)


def test_her_words_reach_the_window_that_asked_as_they_are_written(monkeypatch, sent):
    _asked_from(monkeypatch, "k1")

    async def turn():
        with forms.reply_as_it_forms("window"):
            forms.tell_the_window(doing="Listening")
            channel = active_reply_stream()
            channel.publish_threadsafe("Yes. ")
            await asyncio.to_thread(channel.publish_threadsafe, "She/her.")
            await asyncio.sleep(0.01)
        assert active_reply_stream() is None

    asyncio.run(turn())
    assert sent == [{"key": "k1", "doing": "Listening"}, {"key": "k1", "text": "Yes. "}, {"key": "k1", "text": "Yes. She/her."}, {"key": "k1", "done": True}]
    forms.tell_the_window(doing="Thinking")
    assert len(sent) == 4, "outside a turn there is no window to tell"


def test_a_turn_asked_from_no_window_or_already_spoken_is_left_as_it_was(monkeypatch, sent):
    _asked_from(monkeypatch, None)

    async def turn():
        with forms.reply_as_it_forms("window"):
            assert active_reply_stream() is None
        _asked_from(monkeypatch, "k2")
        with forms.reply_as_it_forms("disconnected-window"):
            assert active_reply_stream() is None
        spoken = ReplyStreamChannel()
        with bind_reply_stream(spoken), forms.reply_as_it_forms("window"):
            assert active_reply_stream() is spoken
            forms.tell_the_window(doing="Listening")

    asyncio.run(turn())
    assert sent == []


@pytest.mark.asyncio
async def test_a_child_with_copied_context_cannot_announce_work_after_the_reply_closed(monkeypatch, sent):
    _asked_from(monkeypatch, "k1")
    turn_finished = asyncio.Event()

    async def delayed_status():
        await turn_finished.wait()
        forms.tell_the_window(doing="Looking into it")

    with forms.reply_as_it_forms("window"):
        child = asyncio.create_task(delayed_status())
    turn_finished.set()
    await child

    assert sent == [{"key": "k1", "done": True}]


def test_nothing_waits_in_a_stream_nobody_takes_from(monkeypatch, sent):
    _asked_from(monkeypatch, "k3")
    monkeypatch.setattr(forms, "SENT_EVERY_S", 3600.0)

    async def turn():
        with forms.reply_as_it_forms("window"):
            channel = active_reply_stream()
            for n in range(400):
                channel.publish(f"w{n} ")
            assert channel.backlog() == 0

    asyncio.run(turn())
    assert sent[-2]["text"].endswith("w399 ") and sent[-1] == {"key": "k3", "done": True}, "the last of it is sent however often it is sent"


def test_every_kind_of_request_has_something_she_is_said_to_be_doing():
    from core.understanding.effects import BY_NAME

    assert set(forms.DOING) >= set(BY_NAME)


@pytest.mark.asyncio
async def test_reply_preview_is_sent_to_one_socket_and_is_revoked_on_disconnect():
    from interface.websocket_manager import WebSocketManager

    class Window:
        def __init__(self):
            self.state = SimpleNamespace()
            self.messages = asyncio.Queue()

        async def send_text(self, payload):
            self.messages.put_nowait(json.loads(payload))

    manager = WebSocketManager(task_spawner=lambda coro, name: asyncio.create_task(coro, name=name))
    asking, another, paired = Window(), Window(), Window()
    try:
        ticket = await manager.connect(asking, accepted=True, reply_previews=True)
        another_ticket = await manager.connect(another, accepted=True, reply_previews=True)
        assert ticket and another_ticket and ticket != another_ticket
        assert not await manager.connect(paired, accepted=True, scope="conversation", reply_previews=True)
        send = manager.reply_preview_sender(ticket)
        assert send is not None
        event = {"type": "aura_turn", "key": "same-request-key", "text": "Only the asking window sees this draft."}
        send(event)
        assert await asyncio.wait_for(asking.messages.get(), timeout=1) == event
        assert another.messages.empty() and paired.messages.empty()

        await manager.disconnect(asking)
        assert manager.reply_preview_sender(ticket) is None
        send({**event, "done": True})
        assert asking.messages.empty()
    finally:
        for window in (asking, another, paired):
            await manager.disconnect(window)


def test_the_window_shows_only_the_turn_it_asked_and_puts_the_whole_reply_in_its_place():
    script = (ROOT / "interface/static/aura.js").read_text()
    assert "data.key !== item.idempotencyKey" in script and "type === 'aura_turn'" in script and "formed.remove()" in script
    chat = ast.parse((ROOT / "interface/routes/chat.py").read_text())
    opened = [item.context_expr.func.id for node in ast.walk(chat) if isinstance(node, (ast.With, ast.AsyncWith))
              for item in node.items if isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name)]
    assert "reply_as_it_forms" in opened, "a typed turn is answered inside reply_as_it_forms(), alone or beside others"
    if shutil.which("node"):
        assert subprocess.run(["node", "--check", str(ROOT / "interface/static/aura.js")], check=False, capture_output=True).returncode == 0
