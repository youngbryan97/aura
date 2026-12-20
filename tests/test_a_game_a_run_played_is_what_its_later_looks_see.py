"""A game a run of her pursuit handed to its own player, once it has ended in any way, is what every later look of that
run sees: the run does not take it up again.

LIVE 8 December 2026 a practice game of hers was gone on with from move 6, and kept at the end of her time 15 moves in.
The run's next two looks took it up again; each time it ended at once with no move made. The run reported the last of
those, as if nothing had been moved since the game was taken up, so the call counted as safe to make again and was made
again from the start, until its time bound cut it off.
"""
from __future__ import annotations

import json

import pytest
from screen_pursuit_support import patch_pursuit

from core.skills import screen_pursuit as sp
from core.skills import screen_pursuit_board_of_pieces as board_of_pieces


class _Store:
    def __init__(self):
        self.episodes = []

    def record(self, episode):
        self.episodes.append(episode)
        return f"ep_{len(self.episodes)}"

    def resolve(self, episode_id, outcome):
        self.episodes.append((episode_id, outcome))

    def query_consequences(self, action, params=None):
        return []

    def record_outcome(self, action, context, outcome, success):
        self.episodes.append((action, outcome, success))


@pytest.fixture
def kept_game(monkeypatch):
    """A kept game on a window: the first time it is taken up it is played on from move 6 to move 15 and kept at the end
    of her time; any later time, it ends at once where it was left."""
    calls: list[int] = []

    async def read(app_name="", over=None):
        return {"ok": True, "text": "a board", "layout": [], "bounds": [], "scoped_to": "TheBoard",
                "in_front_then": "TheBoard", "her_window_showing": True}

    async def yes(*_a, **_k):
        return True

    async def in_front(*_a, **_k):
        return "TheBoard"

    async def identity():
        return {"url": "", "title": "", "error": ""}

    async def a_board(target_app, ends_at, keep, seen=None, resume=False, finishes_at=0.0, **_asked):
        calls.append(len(calls))
        before = 6 if len(calls) == 1 else 15
        return {"ended": "out of time", "moves": 15, "theirs": 15, "on_a_clock": False,
                "moves_before_resume": before, "acts": {"done": 15, "refused": [], "unsettled": []}}

    from core.security import screen_capture_policy as policy

    async def may_look(*_a, **_k):
        return policy.ScreenCaptureAdmission(allowed=True)

    monkeypatch.setattr(policy, "evaluate_screen_capture_admission_async", may_look)
    monkeypatch.setattr(policy, "evaluate_window_capture_admission_async", may_look)
    monkeypatch.setattr(board_of_pieces, "played_a_board_of_pieces", a_board)
    patch_pursuit(monkeypatch, "read_screen", read)
    patch_pursuit(monkeypatch, "press", yes)
    patch_pursuit(monkeypatch, "_ensure_frontmost", yes)
    patch_pursuit(monkeypatch, "current_page_identity", identity)
    patch_pursuit(monkeypatch, "_frontmost", in_front)
    patch_pursuit(monkeypatch, "_bring_the_thing_back_to_the_front", yes, raising=False)
    patch_pursuit(monkeypatch, "_how_long_to_wait", lambda: 0.05, raising=False)
    return calls


async def _go_on_with_it() -> dict:
    async def think(objective, evidence):
        return ""

    return await sp.pursue_on_screen(goal="go on with the game on TheBoard", target_app="TheBoard",
                                     success_when="never happens", think=think, max_cycles=8, max_seconds=20.0,
                                     narrate=False, lived=False, spine=_Store(), graph=_Store(), resume=True)


@pytest.mark.asyncio
async def test_a_game_kept_at_the_end_of_her_time_is_taken_up_once_in_a_run(kept_game):
    result = await _go_on_with_it()
    assert len(kept_game) == 1, f"the kept game was taken up {len(kept_game)} times in one run"
    assert result["handed_over"]["moves_before_resume"] == 6 and result["handed_over"]["moves"] == 15


@pytest.mark.asyncio
async def test_a_run_that_moved_in_a_game_is_not_made_again_from_the_start(kept_game, monkeypatch):
    """What the run reports is the game it moved in, so the call says it is not to be made again."""
    from core.skills.computer_use import ComputerUseSkill

    result = await _go_on_with_it()

    async def pursue_on_screen(**_kwargs):
        return result

    monkeypatch.setattr("core.skills.screen_pursuit.pursue_on_screen", pursue_on_screen)
    said = await ComputerUseSkill()._pursue_on_screen(json.dumps({"goal": "go on with the game on TheBoard"}))
    assert said["retryable"] is False and said["input_dispatched"] is True


@pytest.mark.asyncio
async def test_play_during_the_first_look_is_kept_as_completed(kept_game, monkeypatch):
    from core.skills.computer_use import ComputerUseSkill
    from core.skills.desktop_task import DesktopTaskSkill, DesktopTaskStep

    async def already_visible(*_args):
        return 0

    async def play(*_args, **_kwargs):
        return {"ended": "drawn", "moves": 12, "theirs": 12, "closed": True,
                "acts": {"done": 12}, "read_from_the_window": "Draw",
                "ending_appraisal": {"ended": "drawn", "event_id": "game-1", "goal_change": 0.2}}

    monkeypatch.setattr(sp, "_bring_it_into_view", already_visible)
    monkeypatch.setattr(board_of_pieces, "played_a_board_of_pieces", play)
    result = await sp.pursue_on_screen(goal="Play the position on TheBoard", target_app="TheBoard",
                                      success_when="the game has ended", max_cycles=8, max_seconds=20.0,
                                      narrate=False, lived=False, spine=_Store(), graph=_Store())

    async def pursue(**_kwargs):
        return result

    monkeypatch.setattr(sp, "pursue_on_screen", pursue)
    target = json.dumps({"goal": "Play the position on TheBoard"})
    report = await ComputerUseSkill()._pursue_on_screen(target)
    step = DesktopTaskStep(action="pursue_on_screen", target=target, reason="asked")
    assert result["completed"] is True and result["outcome"] == "goal_reached"
    assert "already_true_at_the_start" not in result
    assert report["action_account"]["outcome"] == "draw"
    assert report["action_account"]["appraisal_event_id"] == "game-1"
    assert report["action_account"]["reaction"] == ["The result was better than my last recorded estimate for this game."]
    assert report["retryable"] is False
    assert DesktopTaskSkill._verify_step_effect(step, report)[0] is True
