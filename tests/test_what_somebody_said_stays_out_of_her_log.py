"""What she thinks about in a conversation is hers to think with, and is not written to her log or her stream.

Turning to a part of herself logged what she was thinking about, and so did her plan. In a conversation that is
somebody's words. Every sentence here is made up.
"""
from __future__ import annotations

import asyncio
import json
import logging

import pytest

from core.cognition import a_decision_asked_of_her_mind as mind
from core.cognition import invoking_herself as invoking
from core.cognition.invoking_herself import AWay, Concern

pytestmark = pytest.mark.unit

SAID, FOUND = "my neighbour repainted the blue gate", "the blue gate was repainted in spring"


@pytest.fixture
def turned_to(monkeypatch):
    """What each way was given, and everything put into her stream, where her mind turns to the one way there is."""
    given: list[str] = []
    stream: list[dict] = []

    async def look(concern):
        given.append(concern.what)
        return FOUND

    way = AWay("look", "look something up", look)

    async def considered(concern, offered=(), **_how):
        return way, None

    monkeypatch.setattr(invoking, "considered", considered)
    monkeypatch.setattr(invoking, "_note_took", lambda *_a, **_how: None)
    monkeypatch.setattr(mind, "_publish", lambda source, payload, reason: stream.append({"source": source, "reason": reason, **payload}))
    return given, stream


def test_a_concern_in_a_conversation_is_thought_with_whole_and_never_written_down(turned_to, caplog):
    given, stream = turned_to
    with caplog.at_level(logging.DEBUG):
        came = asyncio.run(invoking.invoked(Concern(SAID, "something somebody said", "the conversation", private=True)))
    assert given == [SAID] and came.found == FOUND, "she thinks with all of it"
    written = caplog.text + json.dumps(stream)
    assert "blue gate" not in written
    assert "something somebody said" in caplog.text and stream[0]["way"] == "look", "that she turned to it is still told"


def test_a_concern_of_her_own_is_written_as_before(turned_to, caplog):
    _given, stream = turned_to
    with caplog.at_level(logging.INFO):
        asyncio.run(invoking.invoked(Concern("which way the gears turn", "a surprise", "a machine")))
    assert "which way the gears turn" in caplog.text
    assert stream[0]["what"] == "which way the gears turn" and stream[0]["found"] == FOUND


def test_a_plan_of_a_conversation_is_not_written_down():
    import inspect

    from core.cognition import how_she_goes_about_it as plans

    source = inspect.getsource(plans.think_over)
    private, rest = source.split("if concern.private:", 1)[1].split("else:", 1)
    assert "said" not in private and "_publish" not in private
    assert "said[:600]" in rest and "_publish(plan)" in rest
