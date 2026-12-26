"""An instruction is not a question about her queue.

LIVE, 2026-08-19. Asked to take a sixty-item personality test — "Work through
all 60 and keep going to the next set until you reach your result" — she
answered with a list of deferred maintenance jobs. The browser had run for nine
minutes and answered most of the form. None of that was mentioned.

The loose pattern matched `work` as her activity and `going to` as a pending
marker. The words were there and the question was not, which is true of most
instructions: they talk about what happens next because that is what they are
for.
"""

from __future__ import annotations

import pytest

from core.brain.observable_registry import _matches_queued_work


@pytest.mark.parametrize(
    "message",
    [
        "what are you going to do next?",
        "anything queued?",
        "What's next for you?",
        "Is there anything waiting to run?",
        "do you have work waiting?",
        "tell me what you have queued",
        "show me your backlog",
    ],
)
def test_asking_still_reads_the_queue(message):
    assert _matches_queued_work(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "Now actually take it. Work through all 60 and keep going to the next"
        " set until you reach your result.",
        "Go run the test and tell me your result",
        "Open the page and work through it, then tell me what you got",
        "keep going until you're done",
    ],
)
def test_telling_her_to_do_something_is_not_asking(message):
    assert _matches_queued_work(message) is False


def test_naming_the_queue_outright_still_works_imperatively():
    """The strict path is untouched: it needs no question mark."""
    assert _matches_queued_work("list your pending jobs") is True


def test_the_past_is_still_excluded():
    assert _matches_queued_work("what did you have queued earlier?") is False


@pytest.mark.parametrize(
    "message",
    [
        "Explain Dijkstra's algorithm and include a priority queue trace.",
        "Can you explain how a priority queue works?",
        "Which pending vertex should the shortest-path queue visit next?",
        "Show me the print queue on the office server.",
        "What songs are queued in the music player?",
        "How many messages are waiting in the network queue?",
    ],
)
def test_queues_owned_by_other_systems_are_not_her_pending_work(message):
    assert _matches_queued_work(message) is False


@pytest.mark.parametrize("message", [
    "Solve the equation and check your work.", "What is 12 times 12? Show your work.", "Your task is to sort the list. Which item comes first?",
    "Your job is to pick the odd one out: cat, dog, brick.", "You are given a riddle. Your task: name the animal.", "Rate your work on a scale of 1 to 5.",
    "Can you tell me when the next train to Leeds goes?", "Could you say what comes next in 2, 4, 8?", "What comes next in your sequence?",
    "The pending jobs take 4 minutes each and the first starts at 9. When does the last one end?", "Which task runs next, the red one or the blue one?",
    "Here is your schedule for the exam. Which day is free?", "What happens next in the story?",
    "Which statement is sincere?\nOptions:\n(A) You just wait at the gate. Smile and you'll get a seat\n(B) You just wait. Shout and you'll get a seat",
])
def test_a_problem_given_to_her_is_no_question_about_her_queue(message):
    # What it cost: her finished answer, for a list of maintenance jobs.
    assert _matches_queued_work(message) is False


@pytest.mark.parametrize("message", [
    "Can you tell me what you are going to do next?", "Could you show me your task queue?", "List your tasks.", "What are your plans for tonight?",
    "What is your current task?", "I would like to see your backlog.", "Not in principle - what's queued right now?", "Let me see your schedule.", "Any jobs pending?", "What happens next on your side?", "Will you be doing anything later?", "What will you do afterwards?",
])
def test_what_she_has_waiting_is_still_asked_for_in_many_ways(message):
    assert _matches_queued_work(message) is True
