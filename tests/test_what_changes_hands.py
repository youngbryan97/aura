"""Things are followed from hand to hand in the order a text tells it, and a sentence that was not read leaves the question alone."""
from __future__ import annotations

import asyncio

import pytest

from core.cognition.settled_from_the_words import (
    CHANGED_HANDS,
    asks_nothing_else,
    settled_parts,
)
from core.language.options_offered import options_offered
from core.reasoning.what_changes_hands import CannotBeError, after_the_changes, is_a_change

HELD = "Three friends each bring a kite: Ines has the red kite, Omar has the blue kite, and Petra has the green kite. "


def _answers(request):
    return [part.answer for part in settled_parts(request, [CHANGED_HANDS])]


@pytest.mark.parametrize(("told", "answer"), [
    ("Ines and Omar swap kites. Then Omar and Petra swap kites. At the end, who has the red kite?", "Petra has the red kite."),
    ("Ines trades kites with Petra. What does Petra have now?", "Petra has the red kite."),
    ("Ines gives Omar her kite. At the end, who has the red kite?", "Omar has the red kite."),
    ("Omar hands the blue kite to Petra. At the end, does Omar have the blue kite?", "Omar does not have the blue kite."),
    ("Omar borrows the green kite from Petra. At the end, who has the green kite?", "Omar has the green kite."),
    ("Ines and Omar swap kites. Then Ines and Petra talk about the wind. At the end, who has the blue kite?", "Ines has the blue kite."),
    ("Ines and Omar swap kites (let's call it Move 1). Omar and Petra swap kites. Then Move 1 repeats. At the end, who has the red kite?",
     "Petra has the red kite."),
    ("As the afternoon goes on, the friends trade kites. Ines and Omar swap kites. At the start, who had the blue kite?",
     "Omar has the blue kite."),
])
def test_each_change_is_followed_in_order(told, answer):
    assert _answers(HELD + told) == [answer]


@pytest.mark.parametrize(("question", "answer"), [
    ("Before Dock Swap, who has the red kite?", "Ines has the red kite."),
    ("Who has the red kite after Dock Swap?", "Omar has the red kite."),
    ("After the Pier Swap, who has the red kite?", "Petra has the red kite."),
])
def test_an_observed_story_can_be_replayed_to_a_named_point(question, answer):
    story = ("Ines and Omar swap kites (this is Dock Swap). "
             "Omar and Petra swap kites (this is Pier Swap). ")
    assert _answers(HELD + story + question) == [answer]


def test_duplicate_or_missing_names_do_not_choose_a_checkpoint():
    story = ("Ines and Omar swap kites (this is Dock Swap). "
             "Omar and Petra swap kites (this is Dock Swap). ")
    assert _answers(HELD + story + "After Dock Swap, who has the red kite?") == []
    assert _answers(HELD + story + "After Pier Swap, who has the red kite?") == []


def test_the_checked_native_result_retains_the_named_checkpoint():
    from core.cognition.native_problem import work_out_native_directive

    story = HELD + ("Ines and Omar swap kites (this is Checkpoint A). "
                    "Omar and Petra swap kites. After Checkpoint A, who has the red kite?")
    result = asyncio.run(work_out_native_directive(story, within_s=20.0))
    assert result.complete and result.receipt["answer"] == "Omar"
    assert result.receipt["inputs"]["asked"][0]["when"] == 1


@pytest.mark.parametrize("told", [
    "As the afternoon goes on, everyone passes their kite to the left. Ines and Omar swap kites. At the end, who has the red kite?",
    "Ines and Omar swap kites. If it rains, Omar and Petra swap kites. At the end, who has the red kite?",
    "Ines and Omar almost swap kites. At the end, who has the red kite?",
    "Ines and Omar did not swap kites. At the end, who has the red kite?",
    "Ines and Omar swap phone numbers. At the end, who has the red kite?",
    "Ines and Omar swap kites twice. At the end, who has the red kite?",
    "Ines tells Omar to swap kites with Petra. At the end, who has the red kite?",
    "Ines promises to give Omar her kite. At the end, who has the red kite?",
    "Ines offers Omar her kite. At the end, who has the red kite?",
    "Ines and Omar swap kites. Petra loses her kite. At the end, who has the green kite?",
    "Ines, Omar and Petra swap kites. At the end, who has the red kite?",
    "Ines and Omar swap kites. The wind takes a kite. At the end, who has the red kite?",
    "Ines and Omar swap kites. At noon, who has the red kite?",
    "Ines and Omar swap kites. At the end, who has the red kite? Omar and Petra had swapped before that.",
    "Ines and Omar swap kites. Before that, Omar and Petra swap kites. At the end, who has the red kite?",
    "Move 4 repeats. Ines and Omar swap kites. At the end, who has the red kite?",
    "Ines gives Omar her kite. Ines gives Petra her kite. At the end, who has the red kite?",
])
def test_what_was_not_read_whole_is_left(told):
    assert _answers(HELD + told) == []


def test_the_answer_names_the_option_that_says_it():
    request = (HELD + "Ines and Petra swap kites. At the end, Omar has the\nOptions:\n(A) red kite\n(B) blue kite\n(C) green kite\n")
    part, = settled_parts(request, [CHANGED_HANDS])
    assert part.answer == "Omar has the blue kite, which is option (B)."
    assert asks_nothing_else(request, [part])
    assert not asks_nothing_else(request + "Write me a poem about the sea.", [part])


def test_options_are_read_as_one_list_in_order():
    offered = options_offered("Which one?\nOptions:\n(A) the red one\n(B) a blue one\n")
    assert offered is not None and [one.label for one in offered.options] == ["A", "B"]
    assert offered.that_says("Red one").label == "A" and offered.that_says("green one") is None
    assert options_offered("(A) only one\n") is None
    assert options_offered("1. first\n2. second\nand then\n1. again\n2. more\n") is None


def test_what_cannot_have_happened_is_refused():
    held = [{"who": "a", "what": ["x"]}, {"who": "b", "what": ["y"]}]
    assert after_the_changes(held, [["give", "a", "b", ""], ["give", "b", "a", "y"], ["again", 1]][:2]) == {"a": ["y"], "b": ["x"]}
    for changes in ([["give", "a", "b", "y"]], [["swap", "a", "a"]], [["swap", "a", "c"]], [["again", 0]], [["give", "a", "b", ""]] * 2):
        with pytest.raises(CannotBeError):
            after_the_changes(held, changes)
    assert after_the_changes(held, [["swap", "a", "b"], ["again", 0], ["again", 1]]) == {"a": ["y"], "b": ["x"]}
    assert is_a_change(["again", 0]) and not is_a_change(["again", True]) and not is_a_change(["swap", "a"]) and not is_a_change([])


def test_a_task_of_hers_reaches_it_by_its_registered_way():
    from core.cognition.invoking_herself import Concern, available_ways
    from core.cognition.native_problem import work_out_native_directive

    goal = HELD + "Ines and Omar swap kites. At the end, who has the red kite?"
    ready, _ = available_ways(Concern(goal, "something to work out", task="laying out the workshop"))
    assert CHANGED_HANDS.producer in {way.name for way in ready}
    came_to = asyncio.run(work_out_native_directive(goal, within_s=20.0))
    assert came_to.complete and came_to.receipt["answer"] == "Omar" and came_to.receipt["way"] == CHANGED_HANDS.producer
