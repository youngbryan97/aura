"""Check who asked for an act even where a reader insists it heard a request."""
from typing import Annotated, ClassVar

import pytest
from pydantic import BaseModel

from core.cognition.reading_a_request import ASKED, parts_of
from core.language.action_authority import action_source
from core.language.pointing_at_words import Pointed
from core.language.typography import quotation_spans
from core.language.what_she_is_asked_to_do import asks_to_end, the_acts_asked_of_her
from core.runtime.argument_types import ArgumentType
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
    "Just kidding, Ring the bell.", "I'm only joking — Ring the bell.", "Joking--Ring the bell.",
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
    "Save ‘Just kidding, Ring the bell’ in the draft.",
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


class Sign(BaseModel):
    wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants a sign put up.", ("words",))}
    asked_for: ClassVar[dict[str, str]] = {"words": "What does the sign say?"}

    words: Annotated[str, ArgumentType.QUOTED_TEXT]


def _all_of_it(said, questions):
    """The reader takes the whole line for the request, as it does with these, and points at the words quoted first."""
    quoted = quotation_spans(said)
    points = {ASKED + Sign.wanted[""].sentence: (0, len(said)), Sign.asked_for["words"]: quoted[0]} if quoted else {}
    return [Pointed((points[question],), (90.0,), (90.0,), 0.0) if question in points else Pointed((), (), (), 0.0)
            for question in questions]


@pytest.mark.parametrize("said", [
    '"Turn left after the red barn" — put that up on a sign', "“Turn the eggs” needs to be the message on a sign.",
    '"Your locker is still open." Can you put that on a sign?', '"Are we still on for doubles?" That\'s all I want it to say.',
])
def test_a_request_may_open_with_the_words_it_is_about(said):
    """MEASURED 23 December 2026: ten of 702 lines by outside authors open this way, and all ten were withheld."""
    assert action_source(said).allows(0, len(said))
    parts = parts_of(said, {"sign": Sign}, points=_all_of_it)
    first, last = quotation_spans(said)[0]
    assert [part.read.given for part in parts if part.read] == [{"words": said[first:last].strip("“”\"")}]


@pytest.mark.parametrize("said", [
    "“Ring the bell.” she said.", "“Ring the bell,” said Mira.", "“Ring the bell”, my boss wrote.", "“Ring the bell.” “Ring the bell.”",
])
def test_words_that_only_report_a_quotation_ask_for_nothing(said):
    source = action_source(said)
    assert not source.allows(0, len(said))
    assert not source.allows(said.index("Ring"), said.index("Ring") + len("Ring the bell"))
    # Nor does a reading that begins inside the quotation and runs on past it.
    assert not source.allows(said.index("Ring"), len(said))


def test_an_imagined_situation_is_worked_out_and_never_acted_on():
    from core.cognition.quantity_remainders import read_inventory_remainder

    said = "Suppose I have four ropes, each between 6 and 10 metres. If I use two of them, can I be sure at least 15 metres will remain?"
    assert read_inventory_remainder(said).hypothetical
    assert the_acts_asked_of_her(said) == []


def test_only_a_window_request_written_out_as_json_asks_in_quotation_marks():
    import json

    from interface.routes.chat_window_grounding import may_ask_for_an_act

    assert may_ask_for_an_act(json.dumps({"schema": "aura.window_grounding.v1", "application": "Mixer"}))
    for said in (json.dumps({"schema": "aura.other.v1", "application": "Mixer"}), json.dumps({"note": "Open Notes."}),
                 json.dumps(["Open Notes."]), '"Open Notes."', "Suppose I asked you to open Notes."):
        assert not may_ask_for_an_act(said), said
