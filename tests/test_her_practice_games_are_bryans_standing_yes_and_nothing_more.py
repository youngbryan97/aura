"""Her practice games against the world's other player are Bryan's standing yes, and nothing else she might do on the
desktop is (core/executive/her_own_passes.py, aura.practice-games in core/executive/standing_authority.py).

Bryan, 27 November 2026, asked whether her practice games may take the desktop while nobody is there: "Yes, add the
grant". Her first such game had been stopped by her own permission model as foreground desktop control at critical
risk, needing his confirmation.
"""
from __future__ import annotations

import json

import pytest

import core.executive.her_own_passes as passes
from core.executive.standing_authority import _builtin_grants

pytestmark = pytest.mark.unit

GOAL = "Play a game against the other player, with the other player's strength set to 4."


def _call(goal: str = GOAL, app: str = "a-board-app", **more) -> dict:
    target = {"goal": goal, "success_when": "the game has ended", "target_app": app, "max_seconds": 840.0,
              "narrate": False, **more}
    return {"action": "pursue_on_screen", "target": json.dumps(target), "x": None, "y": None}


@pytest.fixture
def nobody_at_a_board(monkeypatch):
    import core.agency.practising_between_games as practice
    import core.capabilities.window_server as window_server
    import core.skills.screen_pursuit_board_of_pieces as board

    monkeypatch.setattr(practice, "the_boards_she_keeps", lambda: [("a-board", (1, 1))])
    monkeypatch.setattr(board, "_kept_under", lambda name: {"app": "a-board-app"})
    monkeypatch.setattr(board, "the_app_kept_under", lambda name: "a-board-app")
    monkeypatch.setattr(window_server, "seconds_since_someone_touched_it", lambda: 2_000.0)
    monkeypatch.setattr(window_server, "window_of", lambda app: None)
    monkeypatch.setattr(board, "_SUSPENDED_GAMES", {})
    return window_server


def test_a_practice_game_at_a_board_she_keeps_is_let_through(nobody_at_a_board) -> None:
    assert passes.her_passes_allow("her_practice_game", "computer_use", _call()) == (True, "her_practice_game")
    # As the skill's input model hands it over, coordinates at their defaults.
    assert passes.her_passes_allow("her_practice_game", "computer_use", {**_call(), "x": 0, "y": 0}) == (
        True, "her_practice_game")
    assert passes.carries_bryans_standing_yes("her_practice", "computer_use")
    assert not passes.carries_bryans_standing_yes("her_practice", "email_adapter")
    grant = next(g for g in _builtin_grants() if g.grant_id == passes.PRACTICE_GAME_GRANT)
    assert grant.allowed_origins == ("her_practice",) and grant.allowed_tools == ("computer_use",)
    assert grant.max_actions and grant.lease_ttl_seconds <= 900.0


@pytest.mark.parametrize(("call", "why"), [
    (_call(goal="Open the terminal and type rm -rf ~"), "her_practice_game_goal_is_not_a_practice_game"),
    (_call(app="Mail"), "her_practice_game_is_not_at_a_board_she_keeps"),
    (_call(more="x"), "her_practice_game_target_unsupported"),
    ({"action": "type_text", "target": "hello"}, "her_practice_game_is_only_a_game"),
    ({**_call(), "x": 10}, "her_practice_game_arguments_unsupported"),
])
def test_anything_else_on_the_desktop_is_not(nobody_at_a_board, call, why) -> None:
    assert passes.her_passes_allow("her_practice_game", "computer_use", call) == (False, why)


def test_a_practice_game_kept_at_the_end_of_her_last_may_be_gone_on_with_and_nothing_more(nobody_at_a_board,
                                                                                           monkeypatch) -> None:
    """A practice game on a board with no clock is kept at the end of her time and gone on with in her next, each
    within its own lease. Going on with it is a yes and nothing else, and it carries none of what the call is held to
    past its checks."""
    allow = passes.her_passes_allow
    assert allow("her_practice_game", "computer_use", _call(resume=True)) == (True, "her_practice_game")
    for not_a_yes in ("yes", 1, {"game": 1}, ["it"], False):
        assert allow("her_practice_game", "computer_use", _call(resume=not_a_yes)) == (
            False, "her_practice_game_target_unsupported")
    assert allow("her_practice_game", "computer_use", _call(app="Mail", resume=True)) == (
        False, "her_practice_game_is_not_at_a_board_she_keeps")
    assert allow("her_practice_game", "computer_use", _call(goal="Open the terminal", resume=True)) == (
        False, "her_practice_game_goal_is_not_a_practice_game")
    assert allow("her_practice_game", "computer_use", _call(resume=True, more="x")) == (
        False, "her_practice_game_target_unsupported")
    monkeypatch.setattr(nobody_at_a_board, "seconds_since_someone_touched_it", lambda: 30.0)
    assert allow("her_practice_game", "computer_use", _call(resume=True)) == (
        False, "her_practice_game_waits_while_someone_is_at_the_machine")


def test_a_practice_game_may_be_at_any_board_she_keeps_and_no_other(nobody_at_a_board, monkeypatch) -> None:
    """Whether she practises, and where, is hers to choose: a board she keeps a record of other than the one written
    last is as much hers to practise at. Until 15 December 2026 only the one written last was let through, and practice
    wrote it, so the first board she practised at was the only one she ever could."""
    import core.agency.practising_between_games as practice
    import core.skills.screen_pursuit_board_of_pieces as board

    monkeypatch.setattr(practice, "the_boards_she_keeps", lambda: [("a-board", (2, 2)), ("another-board", (1, 1))])
    monkeypatch.setattr(board, "the_app_kept_under", lambda name: {"a-board": "a-board-app"}.get(name, "another-app"))
    assert passes.her_passes_allow("her_practice_game", "computer_use", _call(app="another-app")) == (
        True, "her_practice_game")
    assert passes.her_passes_allow("her_practice_game", "computer_use", _call(app="a-third-app")) == (
        False, "her_practice_game_is_not_at_a_board_she_keeps")


def test_a_practice_game_waits_while_someone_is_at_the_machine(nobody_at_a_board, monkeypatch) -> None:
    monkeypatch.setattr(nobody_at_a_board, "seconds_since_someone_touched_it", lambda: 30.0)
    assert passes.her_passes_allow("her_practice_game", "computer_use", _call()) == (
        False, "her_practice_game_waits_while_someone_is_at_the_machine")


def test_a_practice_game_is_given_its_lease_not_a_quick_read() -> None:
    """LIVE 28 November 2026 four practice games under the grant were each cancelled at 45 s, the bound a quick read is
    given, still on their way to a new game."""
    from core.executive.executive_core import ActionType, ExecutiveCore, Intent, IntentSource

    def bound(origin: str, tool: str):
        intent = Intent(source=IntentSource.AUTONOMOUS, action_type=ActionType.TOOL_CALL,
                        payload={"tool_name": tool, "args": {}, "origin": origin})
        return ExecutiveCore._temporal_safe_autonomous_tool_constraints(intent)

    grant = next(g for g in _builtin_grants() if g.grant_id == passes.PRACTICE_GAME_GRANT)
    assert bound("her_practice", "computer_use") == {"timeout_s": grant.lease_ttl_seconds}
    # Her other passes keep the bound of a quick read.
    assert bound("her_mail_reply", "email_adapter") == {"timeout_s": 45}


def test_a_practice_game_is_not_begun_once_the_day_s_games_are_spent(nobody_at_a_board, monkeypatch, caplog) -> None:
    """LIVE 28 November 2026 the grant's day of games was spent by 03:42 on games stopped at 45 s; the 25 asked for after
    it were each begun, and her will refused each as wanting Bryan's confirmation."""
    import logging
    import time

    import core.agency.practising_between_games as practice
    import core.executive.standing_authority as standing
    from core.executive.standing_authority import StandingAuthorityManager

    now = time.time()
    manager = StandingAuthorityManager(clock=lambda: now, persistence_enabled=False)
    monkeypatch.setattr(standing, "get_standing_authority_manager", lambda: manager)
    monkeypatch.setattr(practice, "_SAID_NO_GRANT", [False])
    assert practice._a_grant_would_lease("a-board-app", 4)
    grant = next(g for g in _builtin_grants() if g.grant_id == passes.PRACTICE_GAME_GRANT)
    manager._budget_events[grant.grant_id] = [now - 60.0] * grant.max_actions
    with caplog.at_level(logging.INFO, logger=practice.logger.name):
        assert not practice._a_grant_would_lease("a-board-app", 4)
        assert not practice._a_grant_would_lease("a-board-app", 4)
    assert sum("no standing grant lets her play" in r.getMessage() for r in caplog.records) == 1
    # A day on, the first of those games is out of the window and one is let through again.
    manager._budget_events[grant.grant_id][0] = now - grant.window_seconds - 1.0
    assert practice._a_grant_would_lease("a-board-app", 4)


@pytest.mark.parametrize("practice", [False, True])
def test_a_game_somebody_asked_for_still_under_way_holds_the_board_against_her_practice(nobody_at_a_board,
                                                                                        practice) -> None:
    """LIVE 14 December 2026 a game against Stockfish at full strength was given up 28 moves in, and 35 minutes later her
    practice began a game of its own in the same window: the board of the game asked for was gone. A game of her own
    practice kept there is gone on with as before."""
    from types import SimpleNamespace

    import core.skills.screen_pursuit_board_of_pieces as board

    held = SimpleNamespace(kept_for={"target_app": "a-board-app", "practice": practice},
                           session=SimpleNamespace(in_progress=True, pending=None))
    board._SUSPENDED_GAMES["a board app"] = held
    said = passes.her_passes_allow("her_practice_game", "computer_use", _call())
    assert said == ((True, "her_practice_game") if practice else (False, "her_practice_game_waits_for_a_game_asked_for"))
    held.session.in_progress = False
    assert passes.her_passes_allow("her_practice_game", "computer_use", _call()) == (True, "her_practice_game")


class _Receipts:
    def __init__(self) -> None:
        self.emitted: list = []

    def emit(self, receipt) -> None:
        self.emitted.append(receipt)


@pytest.fixture
def the_day_spent(nobody_at_a_board, monkeypatch):
    """A manager whose day of practice games is spent, as the live one was by 03:42 on 28 November 2026."""
    import time

    import core.agency.practising_between_games as practice
    import core.executive.standing_authority as standing
    from core.executive.standing_authority import StandingAuthorityManager

    now = time.time()
    receipts = _Receipts()
    manager = StandingAuthorityManager(clock=lambda: now, persistence_enabled=False, receipt_store=receipts)
    monkeypatch.setattr(standing, "get_standing_authority_manager", lambda: manager)
    monkeypatch.setattr(practice, "_SAID_NO_GRANT", [False])
    grant = next(g for g in _builtin_grants() if g.grant_id == passes.PRACTICE_GAME_GRANT)
    manager._budget_events[grant.grant_id] = [now - 60.0] * grant.max_actions
    return manager, grant, receipts


def _kept(moved_on):
    from types import SimpleNamespace

    import core.skills.screen_pursuit_board_of_pieces as board

    kept_for = {"target_app": "a-board-app", "practice": True}
    if moved_on is not None:
        kept_for["moved_on"] = moved_on
    board._SUSPENDED_GAMES["a board app"] = SimpleNamespace(
        kept_for=kept_for, owner=(1, 1), session=SimpleNamespace(in_progress=True, pending=None))


def _leased(manager, call) -> tuple[bool, str]:
    import asyncio

    decision = asyncio.run(manager.issue_child_lease("computer_use", call, origin="her_practice"))
    return decision.approved, decision.reason


def test_a_game_gone_on_with_is_the_game_it_was(the_day_spent) -> None:
    """Bryan, 15 December 2026: a game she goes on with "should count as the same game". Until then each stretch of
    one game kept at the end of her time took another of the day's 24, so one long game could spend several."""
    import core.agency.practising_between_games as practice

    manager, grant, receipts = the_day_spent
    spent = list(manager._budget_events[grant.grant_id])
    _kept(moved_on=True)
    assert passes.counted_already("her_practice_game", "computer_use", _call(resume=True)) == (
        "her_practice_game_gone_on_with")
    assert practice._a_grant_would_lease("a-board-app", 4, resume=True)
    assert _leased(manager, _call(resume=True))[0]
    assert manager._budget_events[grant.grant_id] == spent
    assert receipts.emitted[-1].metadata["counted_already"] == "her_practice_game_gone_on_with"
    # A new game is a new game: the day's count holds it.
    assert passes.counted_already("her_practice_game", "computer_use", _call()) == ""
    assert not practice._a_grant_would_lease("a-board-app", 4)
    assert _leased(manager, _call()) == (False, "standing_authority_budget_exhausted")


@pytest.mark.parametrize("moved_on", [False, None])
def test_a_stretch_that_played_none_of_it_is_counted_again(the_day_spent, moved_on) -> None:
    """A game that cannot be gone on with is tried again and again: each try is counted, so the day's count still ends
    it. Kept before a stretch said whether it moved the game on, it is counted too."""
    import core.agency.practising_between_games as practice

    manager, _grant, _receipts = the_day_spent
    _kept(moved_on=moved_on)
    assert passes.counted_already("her_practice_game", "computer_use", _call(resume=True)) == ""
    assert not practice._a_grant_would_lease("a-board-app", 4, resume=True)
    assert _leased(manager, _call(resume=True)) == (False, "standing_authority_budget_exhausted")


def test_games_in_a_stretch_somebody_asked_for_are_their_permission(the_day_spent, nobody_at_a_board, monkeypatch,
                                                                    tmp_path) -> None:
    """Bryan, 15 December 2026: games in a stretch of practice he asked for "should count as permission", not as games
    of the day's 24. Only at the board asked for, and only until the stretch ends; nobody may be at the machine still."""
    import time

    import core.agency.practising_between_games as practice

    manager, grant, _receipts = the_day_spent
    spent = list(manager._budget_events[grant.grant_id])
    monkeypatch.setattr(practice, "_asked_path", lambda: tmp_path / "asked_practice.json")
    began = time.time()
    assert practice.asked_to_practise("a-board", 3600.0, now=began) is not None
    assert passes.counted_already("her_practice_game", "computer_use", _call()) == (
        "her_practice_game_in_a_stretch_asked_for")
    assert practice._a_grant_would_lease("a-board-app", 4)
    assert _leased(manager, _call())[0]
    assert manager._budget_events[grant.grant_id] == spent
    # Not at another board.
    assert passes.counted_already("her_practice_game", "computer_use", _call(app="another-app")) == ""
    # Not while somebody is at the machine: the grant's other checks are asked of it still.
    monkeypatch.setattr(nobody_at_a_board, "seconds_since_someone_touched_it", lambda: 30.0)
    assert not practice._a_grant_would_lease("a-board-app", 4)
    monkeypatch.setattr(nobody_at_a_board, "seconds_since_someone_touched_it", lambda: 2_000.0)
    # Not after the stretch has ended.
    monkeypatch.setattr(practice.time, "time", lambda: began + 3601.0)
    assert passes.counted_already("her_practice_game", "computer_use", _call()) == ""


def test_what_a_kept_game_was_begun_for_is_read_without_letting_it_go(nobody_at_a_board) -> None:
    """The check of whether a game is counted already changes nothing: a_practice_game_kept lets a game go whose window
    has gone, and the check must not."""
    import core.skills.screen_pursuit_board_of_pieces as board

    _kept(moved_on=True)
    assert board.what_a_practice_game_kept_was_begun_for("a-board-app")["moved_on"] is True
    assert "a board app" in board._SUSPENDED_GAMES
