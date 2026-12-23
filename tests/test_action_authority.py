"""Check who asked for an act even where a reader insists it heard a request."""
from typing import ClassVar

import pytest
from pydantic import BaseModel

from core.cognition.reading_a_request import ASKED, parts_of
from core.language.action_authority import action_source
from core.language.pointing_at_words import Pointed
from core.language.what_she_is_asked_to_do import asks_to_end, the_acts_asked_of_her
from core.runtime.what_is_wanted import Wanted


class Bell(BaseModel):
    wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants the bell rung.")}


def _inside(said, questions):
    """Always report the inner command with high confidence, even in a quotation."""
    start = said.find("Ring the bell")
    return [
        Pointed(((start, start + len("Ring the bell")),), (90.0,), (90.0,), 0.0)
        if start >= 0 and question.startswith(ASKED) else Pointed((), (), (), 0.0)
        for question in questions
    ]


@pytest.mark.parametrize("said", [
    "“Ring the bell.”", "The line was ‘Ring the bell.’", 'She wrote: "Ring the bell',
    "> Ring the bell", "`Ring the bell`", "Mira wrote: Ring the bell.", "From Mira: Ring the bell.",
    "Ring the bell. Just kidding!", "Ring the bell, I was joking.", "Ring the bell — jk",
    "Ring the bell /s", "Ring the bell. I take that back.", "As a joke, Ring the bell.",
    "Just spitballing here: Ring the bell.", "We're brainstorming: Ring the bell.",
    "Could we talk about this: Ring the bell?", "I was wondering what would happen if I said Ring the bell.",
    "Mira wrote:\nRing the bell.", "From Mira: It's time. Ring the bell.", "Just kidding: Ring the bell.",
    "Hypothetically, Ring the bell.", "What if I said: Ring the bell?", "Suppose I asked: Ring the bell.",
])
def test_the_inner_command_cannot_authorize_a_tool(said):
    parts = parts_of(said, {"bell": Bell}, points=_inside)
    assert not any(part.read for part in parts)


@pytest.mark.parametrize("said", [
    "Ring the bell.", "Just kidding. Ring the bell.", "She wrote: “Call me later.” Ring the bell.",
    "From Mira: “Call me later.” Ring the bell.", "From Mira: Good night.\n\nRing the bell.",
    "Tell a joke. Ring the bell.", "I am not joking. Ring the bell.", "We laughed. Ring the bell.",
])
def test_a_separate_direct_act_survives(said):
    parts = parts_of(said, {"bell": Bell}, points=_inside)
    assert [part.read.tool for part in parts if part.read] == ["bell"]


@pytest.mark.parametrize("said", [
    "Stop the game. Just kidding.", "Stop the game. Scratch that.", "Let's stop. I'm only joking.",
    "Hypothetically, stop the game.", "Mira wrote: Stop the game.", '“Stop the game.',
    "> Stop the game.", "Stop the game — just kidding!",
])
def test_no_early_cancellation_or_recovered_directive(said):
    assert not asks_to_end(said, "Play the game.")
    assert not any("stop" in act.casefold() for act in the_acts_asked_of_her(said))


@pytest.mark.parametrize("said", ["Stop the game.", "Just kidding. Stop the game.", "Let's stop here."])
def test_a_direct_stop_still_takes_effect(said):
    assert asks_to_end(said, "Play the game.")


def test_quoted_content_is_an_operand_and_its_retraction_is_local():
    said = 'Save “Stop the game. Just kidding.” to /tmp/line.txt.'
    source = action_source(said)
    assert source.allows(0, len(said))
    assert not source.allows(said.index("Stop"), said.index("game"))
    assert not asks_to_end(said, "Play the game.")


@pytest.mark.parametrize("said", [
    "Save ‘Just spitballing here: stop’ in the draft.", "Find articles about what if scenarios.",
    "Open the file called ‘what if we quit’.", "Tell me a joke about the bell.",
])
def test_discussion_words_inside_an_operand_leave_the_request_alone(said):
    assert action_source(said).allows(0, len(said))


def test_authority_survives_neither_a_bad_interval_nor_expanding_a_retracted_request():
    said = "Open Notes. Ring the bell. Just kidding!"
    source = action_source(said)
    assert source.allows(0, len("Open Notes."))
    assert not source.allows(0, len(said))
    assert not source.allows(-1, len(said))
    assert not source.allows(3, 3)
    assert not source.allows(0, len(said) + 1)
