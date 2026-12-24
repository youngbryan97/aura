"""A slash in a formula divides, and a figure somebody asked for is the reply itself.

24 December 2026: a problem in mathematics was answered with a request for a yes before a file was touched. The slash in its
formula was read as a path, and "find" as what to do with it.
"""
from __future__ import annotations

import pytest

from core.runtime import desktop_objective_intent as door
from core.runtime import what_this_turn_asks as reading

ENDING = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


@pytest.fixture
def read_as(grammars_loaded):
    def hold(said: str, effect: str) -> str:
        reading.hold(reading.Asked(said, effect, "act", 0.9, 0.9, {effect: 0.9}))
        return said

    yield hold
    reading.clear()


@pytest.mark.parametrize("text", [
    "Find (x+1)/n when x is 5.", "Find $\\sqrt{2}/x$.", "Show the triangle. [asy] draw(A--B); [/asy] Find its area.", "Find the closing tag: <b>note</b>.",
    "Find the speed in km /h.", "Find 1 /2 of 30.", "Find 1 /2/3 as a decimal.", "Find $5$~cm in inches.", "Check his /her answer.", "Find $\\angle A$/B.",
])
def test_a_slash_that_divides_names_no_path(text):
    assert not door._names_a_path(text) and not door._asks_about_a_concrete_path(text)


@pytest.mark.parametrize("text", [
    "list the files in ~/documents", "what's in /etc/hosts", "read (/etc/hosts) for me", 'open "/usr/local/notes.txt"', "count the files in /tmp", "read ~/plans.txt",
    "find a.txt in `/var/log/a.txt`", "copy it to --out=/usr/share/x", "show [/etc/hosts, /etc/paths]",
])
def test_a_path_is_still_a_path(text):
    assert door._names_a_path(text) and door._asks_about_a_concrete_path(text)


@pytest.mark.parametrize("problem", [
    "Find the volume of a cone with a radius of 3 inches and a height of 4 inches.",
    "In how many ways can two pawns be placed on the board so that no column of the board holds both?",
    "Triangle $ABC$ is shown. [asy] draw((0,0)--(4,0)--(0,3)--cycle); [/asy] Find the length of $BC$.",
    "Find the value of $(a+b)/c$ when $a=2$, $b=4$ and $c=3$.",
    "How many cubic inches are in the volume of a box that is 2 inches by 3 inches by 4 inches?",
])
def test_a_figure_asked_for_is_her_reply(read_as, problem):
    assert door.looks_like_desktop_objective(read_as(problem + ENDING, "computed")) is False


def test_the_reading_goes_with_the_sentences_that_ask(read_as):
    """Only some sentences of a long message ask, and joined they are no part of it that a reading is found by."""
    told = ("Close the brackets in this sequence. The app was slow that day. Open the list below and sort it: folder, window, tab. "
            "Ada shut the browser. Type the answer as one word.")
    from core.language.what_she_is_asked_to_do import the_sentences_that_ask_her

    asked = " ".join(the_sentences_that_ask_her(told))
    assert asked and asked != told and asked not in told
    assert door.looks_like_desktop_objective(read_as(told, "computed")) is False


@pytest.mark.parametrize("asked", [
    "Count how many .py files are in /usr/local/lib, then write that number into ~/Documents/count.txt.",
    "Read /etc/hosts and count the lines in it.",
    "Add up the numbers in the window that is open and put the total in TextEdit.",
    "Work out 14% of 260 and type it into the Calculator app.",
])
def test_a_figure_that_comes_from_or_goes_to_this_machine_is_work_on_it(read_as, asked):
    said = read_as(asked, "computed")
    assert door.looks_like_desktop_objective(said) or door.looks_like_filesystem_observation(said)
