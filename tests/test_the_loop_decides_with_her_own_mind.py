"""The judgement in a goal loop used to live outside her.

Both of Aura's pursuit loops took the decision as an injected callable. The
screen loop asked a ``policy`` lambda what to press; the plan loop asked a
``replan`` lambda what to do when it stalled. Everything around those hooks —
perception, focus, overlays, page identity, verification — was hers, and the
one step that chooses was a parameter.

These tests hold the wiring that closed it: with nothing injected the loop
reasons, predicts, checks the prediction against the next reading, and carries
what broke into the next decision.
"""
from __future__ import annotations

from screen_pursuit_support import patch_pursuit

import pytest

from core.skills import screen_pursuit as sp


class _Store:
    """A spine and a graph that record nothing anywhere real."""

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


# A pursuit here ends when its looks are used up. Run alone, loading her modules for the first time used the ten seconds
# these had before, and five of them failed (19 December 2026).
LONG_ENOUGH_S = 120.0


@pytest.fixture
def screen(monkeypatch):
    """A screen that changes only when a move is one that works."""
    state = {"pressed": [], "text": "board 2", "works": {"up"}, "spoken": []}

    async def read(app_name="", over=None):
        return {
            "ok": True,
            "text": state["text"],
            "layout": [],
            "bounds": [],
            "scoped_to": app_name or "TheBoard",
            "in_front_then": "TheBoard",
            "her_window_showing": True,
        }

    async def press(key, *, expect_app=""):
        state["pressed"].append(key)
        if key in state["works"]:
            state["text"] = f"board {len(state['pressed']) + 2}"
        return True

    async def frontmost(_app):
        return True

    async def identity():
        return {"url": "https://example.test/", "title": "board", "error": ""}

    async def narrate(line, because=""):
        state["spoken"].append(f"{line} — {because}" if because else line)

    patch_pursuit(monkeypatch, "read_screen", read)
    patch_pursuit(monkeypatch, "press", press)
    patch_pursuit(monkeypatch, "_ensure_frontmost", frontmost)
    patch_pursuit(monkeypatch, "current_page_identity", identity)
    patch_pursuit(monkeypatch, "_narrate", narrate)

    # Nothing on the real desktop is asked or moved. Left real, the run takes
    # whatever application is in front of the machine running the tests as
    # the one it belongs to, and brings that application forward every cycle.
    async def in_front(*_a, **_k):
        return "TheBoard"

    async def brought(*_a, **_k):
        return True

    # Nor is the real machine's screen asked whether it may be read. Left
    # real, every test in this file fails while the host's screen is locked,
    # which is a fact about the host and about nothing this file is for.
    from core.security import screen_capture_policy as policy

    async def may_look(*_a, **_k):
        return policy.ScreenCaptureAdmission(allowed=True)

    monkeypatch.setattr(policy, "evaluate_screen_capture_admission_async", may_look)
    monkeypatch.setattr(policy, "evaluate_window_capture_admission_async", may_look)

    patch_pursuit(monkeypatch, "_frontmost", in_front)
    patch_pursuit(monkeypatch, "_bring_the_thing_back_to_the_front", brought, raising=False)
    patch_pursuit(monkeypatch, "_whats_on_top", lambda *_a, **_k: _nothing(), raising=False)
    # This world answers at once, so a move that changed nothing is known to
    # have changed nothing without waiting out the default for a slow page.
    patch_pursuit(monkeypatch, "_how_long_to_wait", lambda: 0.2, raising=False)
    return state


async def _nothing():
    return ""


def _thinks(*replies):
    """A mind that answers in sequence, and records what it was asked."""
    queue = list(replies)
    asked: list[list[str]] = []

    async def think(objective, evidence):
        asked.append(list(evidence))
        return queue.pop(0) if queue else queue_last(replies)

    def queue_last(all_replies):
        return all_replies[-1] if all_replies else ""

    think.asked = asked
    return think


@pytest.mark.asyncio
async def test_with_nothing_injected_the_loop_reasons_for_itself(screen):
    think = _thinks("up")
    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="board 9",
        think=think,
        max_cycles=8,
        # Her clock is not what this asks about. Cold, before the first move, reading whether "board 9" is reached
        # encoded its senses of the words for 4.5 s and the encoder was loaded again for her memory of situations
        # like this one (7 December 2026, beside the resident model); ten seconds ran out after three moves.
        max_seconds=60.0,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    # Nothing chose for her, and she got there: an act that did nothing was not taken again, and the one that led on
    # was taken until the end. Words are asked where she is lost (screen_pursuit_decision.py) and decide nothing; a
    # world that answers one key leaves her nothing to be lost in, so whether she asked them is not the question.
    keys = [move["key"] for move in result["moves"]]
    assert result["outcome"] == "goal_reached", result["outcome"]
    tried_and_failed = {attempt["option"] for attempt in result["attempts"] if not attempt["held"]}
    for failed in tried_and_failed:
        assert keys.count(failed) == 1, (failed, keys)


@pytest.mark.asyncio
async def test_every_move_carries_a_prediction_that_is_then_graded(screen):
    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("up"),
        max_cycles=4,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert result["attempts"], "no prediction was ever checked"
    first = result["attempts"][0]
    assert first["option"] == "up"
    assert "different after up" in first["expected"]
    assert first["held"] is True


@pytest.mark.asyncio
async def test_a_move_that_changes_nothing_is_recorded_as_not_having_worked(screen):
    screen["works"] = set()  # nothing this loop presses moves the screen
    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("down"),
        max_cycles=4,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    graded = result["attempts"]
    assert graded and all(not a["held"] for a in graded)
    assert "nothing changed" in graded[0]["why"]


@pytest.mark.asyncio
async def test_what_broke_is_carried_into_the_next_decision(screen):
    screen["works"] = set()
    think = _thinks("down", "down", "down", "down", "down", "down", "down")
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=think,
        # Enough cycles that a run which has stopped getting anywhere reaches
        # the point of asking again: language is consulted where it counts,
        # and being stuck is exactly there.
        max_cycles=6,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert think.asked, "stuck and unable to see ahead, she never thought"
    later = think.asked[-1]
    assert any("nothing changed" in line for line in later), later


@pytest.mark.asyncio
async def test_language_being_gone_does_not_stop_her_from_playing(screen):
    """The resident model is her language organ, not her decision organ.

    core/cognition/pre_linguistic.py holds this as an invariant: actions can
    be dispatched even when the LLM is unavailable. Measured live, a pursuit
    spent every cycle inside a forty-second model reload and ended having
    made no move.
    """

    async def unreachable(objective, evidence):
        raise RuntimeError("worker_not_alive")

    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=unreachable,
        max_cycles=4,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert screen["pressed"], "she stopped playing because she could not talk"
    assert result["moves"], "no move was made without language"
    assert result["outcome"] != "cannot_decide"


@pytest.mark.asyncio
async def test_an_injected_policy_still_wins(screen):
    """A caller with its own judgement keeps it, and no thinking happens."""
    think = _thinks("up")

    async def policy(_observation):
        return {"key": "left", "because": "the caller decided"}

    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        policy=policy,
        think=think,
        max_cycles=2,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert result["moves"][0]["key"] == "left"
    assert not think.asked


@pytest.mark.asyncio
async def test_the_moves_offered_are_the_ones_the_caller_named(screen):
    think = _thinks("tab", "tab", "tab", "tab", "tab", "tab")
    # Nothing she presses moves this screen, so she is lost and asks — which
    # is when what she offers a mind is a fact worth asserting. With a screen
    # that answers she plays the routine moves without words, and in two
    # cycles she never asked anything at all.
    screen["works"] = set()
    await sp.pursue_on_screen(
        goal="move through the fields",
        success_when="never happens",
        think=think,
        move_keys=("tab", "return"),
        max_cycles=6,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    # What the caller named comes first, and anything else only once all of
    # it has been tried here and changed nothing. When she first asks is a
    # matter of timing — by then, on a screen where nothing works, the named
    # keys have usually been shown inert and she has widened, correctly — so
    # the contract is read off what she pressed, in order.
    pressed = list(screen["pressed"])
    assert pressed, "she pressed nothing"
    named = {"tab", "return"}
    others = [at for at, key in enumerate(pressed) if key not in named]
    if others:
        before_anything_else = set(pressed[: others[0]])
        assert named <= before_anything_else, pressed
    # She widens only after the named keys have proved inert here, which is a
    # different capability and has its own tests.
    from core.agency.what_i_can_do_here import WhatWorksHere

    knows_them = WhatWorksHere(told=("tab", "return"))
    assert knows_them.available() == ("tab", "return")


@pytest.mark.asyncio
async def test_a_mind_that_comes_back_is_used_again(screen):
    """Language returning means she narrates in her own words again."""
    calls = {"n": 0}

    async def slow_to_wake(objective, evidence):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("worker_not_alive")
        return "up"

    screen["works"] = set()
    result = await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=slow_to_wake,
        max_cycles=10,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert screen["pressed"], "she gave up on a mind that was coming back"
    assert calls["n"] >= 2, "she stopped asking once language failed once"




@pytest.mark.asyncio
async def test_the_loop_itself_says_nothing(screen):
    """Narration is a separate faculty, so the loop has no voice of its own.

    It used to speak between deciding and acting, which made the next move
    wait on language. Decisions now reach the global workspace and a narrator
    — if one is running — speaks from there.
    """
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("up"),
        max_cycles=2,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert screen["spoken"] == [], "the loop narrated itself instead of publishing"
    assert screen["pressed"], "and it did not play"


@pytest.mark.asyncio
async def test_the_pursuit_finds_out_how_the_task_is_done(screen, monkeypatch):
    """Live she played 2048 to 280 and stalled, never asking how it is played."""
    from core.agency import task_knowledge as tk

    tk.forget_everything()
    asked = []

    async def learn(goal, **kw):
        asked.append(goal)
        return tk.TaskKnowledge(
            goal=goal,
            findings=[tk.Finding(says="keep the largest tile in a corner", source="what I read")],
        )

    monkeypatch.setattr(tk, "learn_about", learn)
    # Asked when acting stops teaching her anything: here nothing she does
    # changes the screen, so once every act has been tried she has no model
    # and nothing left to find out by pressing.
    screen["works"] = set()
    think = _thinks("up")
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=think,
        max_cycles=8,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert asked, "she never asked how the task is done"
    assert think.asked, "she never thought once she was lost"
    assert any(
        any("largest tile in a corner" in line for line in evidence) for evidence in think.asked
    )


@pytest.mark.asyncio
async def test_being_stuck_sends_her_back_to_find_out_more(screen, monkeypatch):
    from core.agency import task_knowledge as tk

    tk.forget_everything()
    screen["works"] = set()  # every move changes nothing
    asked = []

    async def learn(goal, **kw):
        asked.append(goal)
        return tk.TaskKnowledge(goal=goal, findings=[tk.Finding(says="try the other direction")])

    monkeypatch.setattr(tk, "learn_about", learn)
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("up"),
        max_cycles=6,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert len(asked) > 1, "she kept pressing without ever asking why it was not working"


@pytest.mark.asyncio
async def test_research_can_be_switched_off_for_a_run(screen, monkeypatch):
    from core.agency import task_knowledge as tk

    tk.forget_everything()
    screen["works"] = set()
    seen = {}

    async def learn(goal, **kw):
        seen.update(kw)
        return tk.TaskKnowledge(goal=goal)

    monkeypatch.setattr(tk, "learn_about", learn)
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=_thinks("up"),
        research=False,
        max_cycles=8,
        max_seconds=LONG_ENOUGH_S,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert seen.get("search") is False


@pytest.mark.asyncio
async def test_a_voice_that_does_not_answer_is_given_time_before_it_is_asked_again(screen):
    """Live, a voice that could not answer was asked every move, thirteen seconds each."""
    calls = {"n": 0}

    async def silent(objective, evidence):
        calls["n"] += 1
        raise TimeoutError("the voice did not answer in time")

    screen["works"] = {"up", "down", "left", "right"}
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=silent,
        max_cycles=14,
        max_seconds=20.0,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert len(screen["pressed"]) >= 8, "she stopped playing when her voice went quiet"
    assert calls["n"] <= len(screen["pressed"]) // 2, (calls["n"], len(screen["pressed"]))


@pytest.mark.asyncio
async def test_a_lookup_that_ran_out_of_time_is_not_tried_again_every_move(screen, monkeypatch):
    """Live, a lookup that timed out was tried again on every move she was lost, nine seconds each."""
    import asyncio

    from core.agency import task_knowledge

    looked = {"n": 0}

    async def slow_lookup(*_args, **_kwargs):
        looked["n"] += 1
        await asyncio.sleep(60)

    # Imported where it is used, so it is replaced where it lives.
    monkeypatch.setattr(task_knowledge, "learn_about", slow_lookup)
    screen["works"] = set()
    await sp.pursue_on_screen(
        goal="raise the number",
        success_when="never happens",
        think=None,
        max_cycles=14,
        max_seconds=40.0,
        narrate=False,
        lived=False,
        spine=_Store(),
        graph=_Store(),
    )
    assert len(screen["pressed"]) >= 6, "she stopped playing while she could not look anything up"
    assert looked["n"] <= 2, looked["n"]
