"""A request that comes seconds before its reader is fitted waits for the fit.

27 December 2026: she had been up for 32 seconds when she was asked to play a game at an address. The reader of
requests was fitted six seconds after her turn looked for it. The turn went on without a reading, fetched the address
as a web page, was refused, and she answered in words.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from core.runtime import what_this_turn_asks as turn
from core.understanding import what_is_asked
from core.understanding.fitted_on_her_model import FittedOnHerModel
from interface.routes import chat_what_is_asked as chat

DECLARED = [(kind, f"{kind} {i}") for kind in ("talk", "program") for i in range(6)]


class Client:
    """Her model, as far as this reader needs it. It counts what it is given to read."""

    def __init__(self):
        self.read = []

    def turn_state_basis(self):
        return "artifact:hers"

    async def states_at_turn(self, transcripts, *, in_a_turn):
        self.read.extend(transcripts)
        return [np.full((2, 4), (1.0 if text.startswith("program") else -1.0) + len(text) / 512, np.float32)
                for text in transcripts]


@pytest.fixture(autouse=True)
def a_fresh_turn():
    turn.clear()
    yield
    turn.clear()


def a_reader(root) -> FittedOnHerModel:
    return FittedOnHerModel("asked", lambda: DECLARED, kind_of_nothing="talk", root=root)


def slowly(reader, monkeypatch, seconds):
    """The fit takes ``seconds``, as it does at her start."""
    import time

    fit_over = reader.fit_over
    monkeypatch.setattr(reader, "fit_over", lambda *given: (time.sleep(seconds), fit_over(*given))[1])


def test_it_is_read_once_the_fit_is_made(tmp_path, monkeypatch):
    asyncio.run(a_reader(tmp_path).learn(Client()))
    after, client = a_reader(tmp_path), Client()
    slowly(after, monkeypatch, 0.4)

    async def go():
        learning = asyncio.create_task(after.learn(client, waiting=lambda: True))
        return await after.ready_with_what_is_kept(client, learning)

    assert asyncio.run(go()) and after.ready(client)
    assert client.read == [], "every example was read before, so nothing of hers is asked while a person waits"


def test_it_waits_for_a_fit_that_began_before_the_turn(tmp_path, monkeypatch):
    asyncio.run(a_reader(tmp_path).learn(Client()))
    after, client = a_reader(tmp_path), Client()
    slowly(after, monkeypatch, 0.4)

    async def go():
        first, fitting = asyncio.create_task(after.learn(client)), asyncio.Event()
        load, loop = after._load, asyncio.get_running_loop()
        monkeypatch.setattr(after, "_load", lambda model: (loop.call_soon_threadsafe(fitting.set), load(model))[1])
        await fitting.wait()
        own = asyncio.create_task(after.learn(client))  # finds the first at work, and ends at once
        await own
        return await after.ready_with_what_is_kept(client, own), await first

    assert asyncio.run(go()) == (True, True)


def test_it_does_not_wait_where_her_model_has_examples_to_read(tmp_path):
    """Those are read while nobody is waiting, and somebody is. Waiting for them would wait for itself."""
    reader, client = a_reader(tmp_path), Client()

    async def go():
        learning = asyncio.create_task(reader.learn(client, waiting=lambda: True))
        got = await asyncio.wait_for(reader.ready_with_what_is_kept(client, learning), 5)
        learning.cancel()
        return got

    assert asyncio.run(go()) is False
    assert client.read == []


def test_it_does_not_wait_where_nothing_is_being_learned(tmp_path):
    reader = a_reader(tmp_path)
    assert asyncio.run(asyncio.wait_for(reader.ready_with_what_is_kept(Client(), None), 5)) is False


def test_a_turn_that_came_too_early_is_read(tmp_path, monkeypatch):
    """The whole way: her turn finds no reader, waits for the fit, and has the request read."""
    from core.language import what_she_is_asked_to_do

    asyncio.run(a_reader(tmp_path).learn(Client()))
    after, client, words = a_reader(tmp_path), Client(), []
    slowly(after, monkeypatch, 0.4)

    async def read(text, beside, *, client):
        words.append(text)

    after.read = read
    monkeypatch.setattr(what_she_is_asked_to_do, "the_acts_asked_of_her", lambda _: ["Water the plants"])
    monkeypatch.setattr(chat, "her_client", lambda: client)
    monkeypatch.setattr(what_is_asked, "get_what_is_asked", lambda: after)
    monkeypatch.setattr(chat, "begin_reading_what_is_asked", lambda: asyncio.create_task(after.learn(client)))

    async def beside(said, session_id):
        return []

    monkeypatch.setattr(chat, "_beside", beside)
    asyncio.run(chat.read_what_this_turn_asks("Water the plants.", session_id="s"))
    assert words == ["Water the plants"]


def test_a_fit_that_ends_between_two_looks_is_seen(tmp_path):
    """The fit is over just after she was found not ready. She is ready then, and the request is read."""
    asyncio.run(a_reader(tmp_path).learn(Client()))
    reader, client = a_reader(tmp_path), Client()
    ready = reader.ready

    async def turn():
        learning = asyncio.Event()

        async def fit():
            await learning.wait()

        task = asyncio.create_task(fit())
        looks = []

        def look(asked_of):
            looks.append(asked_of)
            if len(looks) == 1:  # not ready, and over before anybody can ask whether it is still under way
                found = ready(asked_of)
                loop.call_soon_threadsafe(learning.set)
                asyncio.run_coroutine_threadsafe(reader.learn(asked_of), loop).result(10)
                while not task.done():
                    pass
                return found
            return ready(asked_of)

        loop = asyncio.get_running_loop()
        reader.ready = look
        return await reader.ready_with_what_is_kept(client, task)

    assert asyncio.run(turn()) is True
