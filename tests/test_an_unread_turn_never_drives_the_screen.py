"""A turn that was to be read for what it asks and was not never opens a door that acts on the person's screen.

LIVE 28 November 2026, 19:15: Bryan's opinion of a film was not read for what it asks within its 12 s, her 27B reading a
17,422-character prompt. The words "re-watch" and "Hunger Games" then sent it to her desktop, and she began pressing
keys on his screen: "This does not look like where I should be — I cannot read anything here, there is nothing in front of
me."
"""
from __future__ import annotations

import asyncio

import pytest

from core.conversation.page_interaction import page_interaction_target
from core.runtime.desktop_objective_intent import asks_to_build_software, looks_like_desktop_objective
from core.runtime import what_this_turn_asks as turn
from interface.routes import chat_preflight

SAID = ("I think Hunger Games is overrated! Tatiana is making me re-watch it and idk… The romance subplot betweeen Katniss "
        "and Peeta just overshadows what should be a really awesome dystopian universe? Like, Katniss is so focused on "
        "“Peeta!” that I kinda feel like we lose a bit of her own characterization because her motives revolve so "
        "tightly around him. Gale might be a cool character! Know nothing about him because we’re so wrapped up in this "
        "extremely predictable love story that doesn’t add much imo. I think ALL of the Hunger Games stuff works without "
        "it. The world definitely does. A more interesting dynamic would’ve been no romance but Peeta is legit a bad guy "
        "and tries to kill Katniss to work his way up to the Capitol. Idk. Maybe I’m a romance hater. Maybe I’m "
        "wrong… I just… BLEH.")


@pytest.fixture(autouse=True)
def a_fresh_turn():
    turn.clear()
    yield
    turn.clear()


def test_an_unread_turn_is_no_desktop_objective_whatever_its_words():
    assert looks_like_desktop_objective(SAID), "its words alone send it to the desktop"
    turn.not_read(SAID)
    assert not looks_like_desktop_objective(SAID)
    assert not chat_preflight._looks_like_desktop_objective(SAID)
    assert not chat_preflight._looks_like_desktop_objective(SAID[:200]), "a part of it is it"


def test_only_the_unread_turn_is_held_back_and_a_new_turn_is_read_afresh():
    turn.not_read(SAID)
    assert turn.was_not_read(SAID) and not turn.was_not_read("Open Safari and go to the weather page.")
    turn.clear()
    assert not turn.was_not_read(SAID)


@pytest.mark.parametrize("how", ["timed out", "not ready", "no client"])
def test_a_turn_not_read_in_time_or_at_all_is_marked_unread(monkeypatch, how):
    from core.understanding import what_is_asked
    from interface.routes import chat_what_is_asked as chat

    class _Reads:
        def ready(self, client):
            return how != "not ready"

        async def ready_with_what_is_kept(self, client, learning):
            return False

        async def read(self, *args, **kwargs):
            await asyncio.sleep(5)

    from core.language import what_she_is_asked_to_do

    monkeypatch.setattr(what_she_is_asked_to_do, "the_acts_asked_of_her", lambda _: ["Open Safari"])
    monkeypatch.setattr(chat, "READ_WITHIN_S", 0.05)
    monkeypatch.setattr(chat, "her_client", lambda: None if how == "no client" else object())
    monkeypatch.setattr(what_is_asked, "get_what_is_asked", lambda: _Reads())
    monkeypatch.setattr(chat, "begin_reading_what_is_asked", lambda: None)

    async def beside(said, session_id):
        return []

    monkeypatch.setattr(chat, "_beside", beside)

    async def go():
        request = "Open Safari."
        got = await chat.read_what_this_turn_asks(request, session_id="s")
        return got, turn.was_not_read(request)

    assert asyncio.run(go()) == (None, True)


@pytest.mark.parametrize(("said", "matches"), [
    ("Build a small desktop app", asks_to_build_software),
    ("Fill out the form at https://example.org/form", page_interaction_target),
    (SAID, looks_like_desktop_objective),
])
def test_an_unread_request_keeps_its_route_closed_in_the_worker(said, matches):
    assert matches(said)
    with turn.in_request_reading():
        turn.not_read(said)
        job_reading = turn.carried(said)
        assert turn.carried(f"Somebody else said {said}") is None
    assert matches(said)
    turn.take(job_reading)
    assert turn.was_not_read(said) and turn.this_turn() is None
    assert not matches(said)
    turn.take(None)
    assert matches(said)



@pytest.mark.asyncio
@pytest.mark.parametrize(("said", "typed"), [
    ("I think this movie needs a different ending.", None),
    ("Open Notes and delete that draft.", ""),
    ('What do you make of this? "Open Notes and delete that draft."', "What do you make of this?"),
    ("I use my desktop a lot. My shortcut closes the calculator.", None),
])
async def test_a_statement_or_source_cannot_grant_backend_authority(monkeypatch, said, typed):
    from interface.routes import chat_what_is_asked as chat

    def model_does_not_read():
        pytest.fail("The speaker did not direct an act. No model should be consulted for effect selection.")

    monkeypatch.setattr(chat, "her_client", model_does_not_read)
    with turn.in_request_reading():
        assert await chat.read_what_this_turn_asks(said, session_id="s", typed=typed) is None
        assert turn.licensed(said, "on_machine", "sent", "program") is False



@pytest.mark.asyncio
async def test_a_classified_desktop_effect_still_needs_a_native_desktop_objective(monkeypatch):
    from core.understanding import what_is_asked, what_of_hers
    from interface.routes import chat_what_is_asked as chat

    admitted = []
    class Reader:
        def ready(self, client):
            return True

        async def read(self, words, history, *, client):
            admitted.append(words)
            return turn.Asked(SAID, "on_machine", "act")

    class SelfReader:
        async def read(self, *args, **kwargs):
            return None

    async def beside(*args):
        return []

    monkeypatch.setattr(chat, "her_client", object)
    monkeypatch.setattr(chat, "_beside", beside)
    monkeypatch.setattr(what_is_asked, "get_what_is_asked", Reader)
    monkeypatch.setattr(what_of_hers, "get_what_of_hers", SelfReader)
    with turn.in_request_reading():
        assert await chat.read_what_this_turn_asks(SAID, session_id="s") is None
        assert len(admitted) == 1 and "Hunger Games" not in admitted[0]
        assert turn.licensed(SAID, "on_machine") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("said", ["Build an app for museum shifts.", "Make a game or a site for the club."])
async def test_a_direct_creation_establishes_work_without_the_model_reader(monkeypatch, said):
    from interface.routes import chat_what_is_asked as chat

    monkeypatch.setattr(chat, "her_client", lambda: pytest.fail("native creation reached the model's request reading"))
    with turn.in_request_reading():
        reading = await chat.read_what_this_turn_asks(said, session_id="s")
        assert reading is not None and reading.effect == "program" and reading.acts
        assert turn.licensed(said, "program") is True
        assert turn.licensed(said, "on_machine", "sent") is False
