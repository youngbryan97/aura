"""A reply as it forms, shown in the window it was asked from: what she took a message for as soon as it is read, and her
words as they are written, a checked sentence at a time.

LIVE 24 November 2026, over 43 turns of a day, the median reply took 111 s and was shown when the last of it was written. Its
first words were ready some thirty seconds in. The voice has streamed them since November (core/conversation/reply_stream.py);
this gives a typed turn the same stream, to the one window that asked, by the key it asked with.

What is shown is what has passed the checks each sentence passes alone. The whole reply is checked as it was, and takes the
place of what was shown.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from core.conversation.reply_stream import (
    ReplyStreamChannel,
    active_reply_stream,
    bind_reply_stream,
)
__all__ = ["reply_as_it_forms", "tell_the_window"]

#: How often what is written is sent, in seconds: as often as is seen as one movement.
SENT_EVERY_S = 0.08
#: The window the turn running here was asked from, by the key it asked with.
_TELL: ContextVar[Callable[..., None] | None] = ContextVar("aura_window_of_this_turn", default=None)

#: What she is doing about a message, by what it was read as asking for, as a person would say it.
DOING = {"talk": "Listening", "known": "Thinking it over", "computed": "Working it out", "found": "Looking into it", "program": "Getting started on it",
         "program_changed": "Getting started on it", "document_read": "Reading it", "written": "Writing", "status": "Checking how it's going", "resume": "Picking it back up",
         "on_machine": "Getting to it", "sent": "Getting it ready", "kept": "Making a note of it"}


def tell_the_window(**facts: Any) -> None:
    """Tell the window this turn was asked from something of it; nothing where it was asked from no window."""
    tell = _TELL.get()
    if tell is not None:
        tell(**facts)


class _ToTheWindow(ReplyStreamChannel):
    """A turn's reply, sent to its window as it forms. Nobody takes from it, so nothing waits in it."""

    __slots__ = ("_tell", "_sent_at", "_sent")

    def __init__(self, tell: Callable[..., None]) -> None:
        super().__init__()
        self._tell, self._sent_at, self._sent = tell, 0.0, ""

    def publish(self, chunk: str) -> None:
        text = str(chunk or "")
        if not text or self._closed:
            return
        self._published.append(text)
        now = time.monotonic()
        if now - self._sent_at >= SENT_EVERY_S:
            self._sent_at, self._sent = now, self.published_text()
            self._tell(text=self._sent)

    def close(self) -> None:
        if not self._closed and self._published and self.published_text() != self._sent:
            self._tell(text=self.published_text())
        super().close()


@contextmanager
def reply_as_it_forms(channel: str = "") -> Iterator[None]:
    """For the turn running here: shown as it forms to the window that asked for it, where one did and nothing has its words already."""
    from core.runtime.chat_delivery_progress import current_chat_delivery_identity
    from interface.websocket_manager import ws_manager

    identity = current_chat_delivery_identity()
    key = str((identity or {}).get("idempotency_key") or "")
    send = ws_manager.reply_preview_sender(channel) if channel and key else None
    if send is None or active_reply_stream() is not None:
        yield
        return

    closed = False

    def tell(**facts: Any) -> None:
        if not closed:
            send({"timestamp": time.time(), "type": "aura_turn", "key": key, **facts})

    token = _TELL.set(tell)
    try:
        with bind_reply_stream(_ToTheWindow(tell)):
            yield
    finally:
        # A child task can still carry this turn's context after the reply ends.
        closed = True
        _TELL.reset(token)
        send({"timestamp": time.time(), "type": "aura_turn", "key": key, "done": True})
