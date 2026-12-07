"""A loop whose only moves are inside the task can only press harder.

Live, she played 2048 to a stall and kept pressing keys that changed nothing.
Nothing was wrong with the keys; the position was lost. What a person does
there is either start again knowing what the attempt taught, or play it out
on purpose because the ending is where the evidence is.

The runtime's remedy vocabulary had NUDGE, FORCE_NEW_STRATEGY and ASK_HUMAN —
escalations of "try harder" and then "give up". Neither of the two real ways
out was in it.

Both are moves about the task rather than inside it, both are offered only
once the in-task moves have demonstrably stopped working, and both are chosen
through the ordinary deliberation so they are decisions with reasons rather
than things that happen to her.
"""
from __future__ import annotations

import pytest
from screen_pursuit_support import patch_pursuit

from core.runtime.stuck_detector import Remedy
from core.skills import screen_pursuit as sp
from core.skills.screen_pursuit import SEE_IT_THROUGH, START_OVER, restart_control, ways_out


class _Store:
    def __init__(self):
        self.episodes = []
        self.resolved = []
        self.outcomes = []

    def record(self, episode):
        self.episodes.append(episode)
        return f"ep_{len(self.episodes)}"

    def resolve(self, episode_id, outcome):
        # Recorded rather than dropped: a double at a decision point that
        # forgets it was called cannot be asserted against, and a body of
        # `pass` reads as unfinished work to anything that scans for it.
        self.resolved.append((episode_id, outcome))

    def query_consequences(self, action, params=None):
        return []

    def record_outcome(self, action, context, outcome, success):
        self.outcomes.append((action, outcome, success))


BOARD = {
    "ok": True,
    "text": "2048 SCORE 744 New Game 2 4 8",
    "bounds": [],
    "layout": [
        {"text": "New Game", "center_x": 0.75, "center_y": 0.18},
        {"text": "2 4 8", "center_x": 0.5, "center_y": 0.5},
    ],
}


def test_the_vocabulary_has_both_ways_out():
    assert Remedy.START_OVER.value == "start_over"
    assert Remedy.SEE_IT_THROUGH.value == "see_it_through"


def test_a_restart_control_is_found_by_what_it_says():
    label, x, y = restart_control(BOARD)
    assert label == "New Game"
    assert (x, y) == (0.75, 0.18)


def test_a_screen_with_no_restart_control_offers_none():
    assert restart_control({"layout": [{"text": "2 4 8", "center_x": 0.5, "center_y": 0.5}]}) is None


def test_both_ways_out_are_offered_when_one_is_available():
    names = [option.name for option in ways_out(BOARD)]
    assert names == [START_OVER, SEE_IT_THROUGH]


def test_playing_it_out_is_offered_even_with_nothing_to_click():
    names = [option.name for option in ways_out({"layout": []})]
    assert names == [SEE_IT_THROUGH]


@pytest.fixture
def screen(monkeypatch):
    state = {"pressed": [], "clicked": [], "text": "2048 SCORE 744 New Game 2 4 8"}

    async def read(app_name="", over=None):
        return dict(BOARD, text=state["text"])

    async def press(key, *, expect_app=""):
        state["pressed"].append(key)
        return True

    async def click(x, y, *, expect_app="", bounds=None):
        state["clicked"].append((x, y))
        state["text"] = "2048 SCORE 0 New Game 2"
        return True

    async def frontmost(_app):
        return True

    async def identity():
        return {"url": "https://play2048.co/", "title": "2048", "error": ""}

    async def there_is_a_screen(_ends_at, **_of_what):
        return True

    # The fixture IS the screen, so the gate that asks whether there is one has
    # to say yes. It consults the real capture-admission policy, which denies
    # under test because no permission snapshot has ever been taken, and
    # `pursue_on_screen` returns before thinking once — so `think.seen` stayed
    # None and the assertion failed on a list that was never built.
    patch_pursuit(monkeypatch, "wait_for_a_screen_to_look_at", there_is_a_screen)
    patch_pursuit(monkeypatch, "read_screen", read)
    patch_pursuit(monkeypatch, "press", press)
    patch_pursuit(monkeypatch, "click_normalized", click)
    patch_pursuit(monkeypatch, "_ensure_frontmost", frontmost)
    patch_pursuit(monkeypatch, "current_page_identity", identity)
    return state


def _thinks(*replies):
    queue = list(replies)

    async def think(objective, evidence):
        think.seen = list(evidence)
        return queue.pop(0) if queue else replies[-1]

    # Nothing seen yet, rather than None. A run that never asks has offered
    # nothing, which is a true answer to "was a restart offered" and used to
    # raise TypeError on the list comprehension that asked.
    think.seen = []
    return think


@pytest.mark.asyncio
async def test_an_ordinary_run_is_never_offered_a_restart(screen, monkeypatch):
    """Nothing gets restarted casually."""
    from core.agency import task_knowledge as tk

    monkeypatch.setattr(tk, "learn_about", _no_learning)
    think = _thinks("up")
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=think,
        max_cycles=1,
        max_seconds=5.0,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    # The run has to have happened. An ordinary move is often decided without
    # words at all -- `worth_a_pass` says a fresh board is not worth one -- so
    # "the thinker was never offered a restart" is true of a run that pressed a
    # key and never spoke, and false of a run that did nothing. Only the second
    # would make this assertion empty.
    assert screen["pressed"], "no move was made, so nothing was under test"
    offered = [line for line in think.seen if line.startswith("Available move")]
    assert not any(START_OVER in line for line in offered)


@pytest.mark.asyncio
async def test_when_nothing_works_she_can_begin_again(screen, monkeypatch):
    from core.agency import task_knowledge as tk

    monkeypatch.setattr(tk, "learn_about", _no_learning)
    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("up", "up", "up", "start over"),
        # Enough cycles for the words to be reached. She plays the routine
        # moves without asking for any — a cycle that does not think does not
        # take a reply off this queue — so "start over" is the fourth reply
        # she asks for rather than the fourth move she makes.
        max_cycles=9,
        # Enough clock for the cycles this needs. A move whose verification
        # fails is retried with a growing backoff, which is the executor
        # working, and six of those do not fit in ten seconds — so the run
        # ended `out_of_time` after three cycles and never reached the
        # decision being tested. The budget was gating the thing under test.
        max_seconds=40.0,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert screen["clicked"], "she never took the way out"
    assert result["restarts"] >= 1
    assert result["restarted_because"]


@pytest.mark.asyncio
async def test_she_can_decide_to_play_it_out_instead(screen, monkeypatch):
    from core.agency import task_knowledge as tk

    monkeypatch.setattr(tk, "learn_about", _no_learning)

    # Stuck, and not ended: a notification sits over the board and will not close, so nothing she presses answers
    # while the game under it is still going. Until 5 December 2026 this test read what was on top from the real
    # desktop, and passed where some window of the machine's was over the board; with no windows, every key doing
    # nothing reads as a finished game, which has nothing to see through.
    async def a_notification_on_top(*_args, **_kwargs):
        return "a notification"

    async def it_will_not_close(*_args, **_kwargs):
        return False

    patch_pursuit(monkeypatch, "_whats_on_top", a_notification_on_top)
    patch_pursuit(monkeypatch, "clear_what_is_in_front", it_will_not_close)
    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("up", "up", "up", "see it through", "up"),
        max_cycles=7,
        max_seconds=45.0,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert result.get("played_out_because") is not None
    assert not screen["clicked"], "playing it out is not restarting"
    assert screen["pressed"], "she stopped playing instead of playing on"


async def _no_learning(goal, **kw):
    from core.agency.task_knowledge import TaskKnowledge

    return TaskKnowledge(goal=goal)
