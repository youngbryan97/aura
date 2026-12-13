"""She plays another player at the setting of its strength where her results vary, and what her practice keeps answers
to her games there (core/agency/where_her_results_vary.py).

LIVE 26-27 November 2026 everything built from her own search preferred weights that a stronger outside player beat
more easily, and that player at full strength beat her every game, so her results against it taught her nothing.
"""
from __future__ import annotations

import asyncio
import math
import random

import pytest

from core.agency.where_her_results_vary import GAMES_A_TRIAL, KeepOnTrial, Ladder

pytestmark = pytest.mark.unit


def test_with_no_games_she_begins_between_the_weakest_and_the_strongest_or_at_the_weakest() -> None:
    assert Ladder().next_setting(1.0, 64.0) == pytest.approx(8.0)
    assert Ladder().next_setting(1.0) == 1.0


def test_after_games_all_lost_she_halves_it_and_after_games_all_won_she_doubles_it() -> None:
    lost, won = Ladder(), Ladder()
    for _ in range(3):
        lost.came(16.0, 0.0)
        won.came(4.0, 1.0)
    assert lost.next_setting(1.0, 64.0) == 8.0
    assert won.next_setting(1.0, 64.0) == 8.0
    assert Ladder(results={1.0: [0.0, 0.0]}).next_setting(1.0, 64.0) == 1.0


def test_games_all_one_way_step_past_the_furthest_setting_she_has_played() -> None:
    """Games come a batch at a time: after four won at one and two at two, the setting played most is one, and the
    next is twice the strongest, not twice the setting played most."""
    assert Ladder(results={1.0: [1.0] * 4, 2.0: [1.0] * 2}).next_setting(1.0) == 4.0
    assert Ladder(results={16.0: [0.0] * 4, 8.0: [0.0] * 2}).next_setting(1.0) == 4.0


def test_a_draw_among_wins_is_not_yet_where_her_results_vary() -> None:
    """Fitted to one setting's games, a curve says nothing of where it crosses a half: a draw among wins at the
    weakest setting once kept the ladder there, where she won nearly every game."""
    ladder = Ladder(results={1.0: [1.0, 1.0, 0.5, 1.0]})
    assert not ladder.varies() and ladder.next_setting(1.0) == 2.0
    ladder.came(2.0, 0.0)
    ladder.came(2.0, 0.5)
    assert ladder.varies()
    assert Ladder(results={4.0: [1.0, 0.0]}).varies()


def test_where_her_games_went_both_ways_she_plays_where_she_would_score_even() -> None:
    rng = random.Random(3)
    ladder = Ladder()
    even_at = 10.0
    for setting in (2.0, 4.0, 8.0, 16.0, 32.0):
        for _ in range(40):
            chance = 1.0 / (1.0 + math.exp(2.0 * (math.log(setting) - math.log(even_at))))
            ladder.came(setting, 1.0 if rng.random() < chance else 0.0)
    assert ladder.next_setting(1.0, 64.0) == pytest.approx(even_at, rel=0.25)


def test_a_ladder_comes_back_as_it_was_kept() -> None:
    ladder = Ladder(results={8.0: [1.0, 0.5], 16.0: [0.0]})
    assert Ladder.from_dict(ladder.as_dict()) == ladder


def test_a_keep_that_cost_her_much_is_put_back_and_one_that_did_not_is_kept() -> None:
    rng = random.Random(5)
    before = [rng.choice((0.0, 0.5, 1.0)) for _ in range(GAMES_A_TRIAL)]
    worse = KeepOnTrial(setting=8.0, before=list(before), weights_before={"worth": {"a": 1.0}})
    said = None
    for _ in range(GAMES_A_TRIAL):
        said = worse.came(0.0)
        if said:
            break
    assert said == "put back"
    alike = KeepOnTrial(setting=8.0, before=list(before), weights_before={})
    said = None
    for points in before:
        said = alike.came(points)
        if said:
            break
    assert said == "kept"
    assert KeepOnTrial.from_dict(worse.as_dict()) == worse


def _a_rehearsal():
    from core.agency.searching_by_kind import first_weights
    from core.agency.what_a_kind_is_worth import Rehearsal
    from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

    return Rehearsal(weights=first_weights(NOBODYS_GAME))


def test_her_practice_games_go_where_her_results_vary_and_a_trial_holds_them_at_its_setting() -> None:
    from core.agency.where_her_results_vary import (
        came_from_a_game,
        open_a_trial,
        the_setting_to_play,
    )

    rehearsal = _a_rehearsal()
    assert the_setting_to_play(rehearsal) == 1
    came_from_a_game(rehearsal, 1, 1.0)
    assert the_setting_to_play(rehearsal) == 2
    assert not open_a_trial(rehearsal, rehearsal.weights)
    for points in (1.0, 0.0, 0.5, 0.0, 1.0):
        came_from_a_game(rehearsal, 4, points)
    assert open_a_trial(rehearsal, rehearsal.weights)
    assert the_setting_to_play(rehearsal) == 4
    assert not open_a_trial(rehearsal, rehearsal.weights)


def test_a_keep_whose_games_go_worse_is_put_back() -> None:
    from dataclasses import replace

    from core.agency.where_her_results_vary import came_from_a_game, open_a_trial

    rehearsal = _a_rehearsal()
    before = rehearsal.weights
    for points in [1.0, 0.0, 0.5, 1.0] * 10:
        came_from_a_game(rehearsal, 6, points)
    assert open_a_trial(rehearsal, before)
    rehearsal.weights = replace(before, tempo=before.tempo + 99.0)
    said = None
    for _ in range(GAMES_A_TRIAL):
        said = came_from_a_game(rehearsal, 6, 0.0)
        if said:
            break
    assert said == "put back"
    assert rehearsal.weights == before and rehearsal.on_trial is None


def test_a_practice_game_is_due_only_when_nobody_is_at_the_machine_and_never_under_a_test(monkeypatch) -> None:
    import core.agency.practising_between_games as practice
    import core.capabilities.window_server as window_server
    import core.runtime.proof_policy as proof_policy

    rehearsal = _a_rehearsal()
    rehearsal.rounds = 3
    monkeypatch.setattr(practice, "_held", lambda name, written: {"app": "A Board App"})
    monkeypatch.setattr(practice, "_HELD", {"kept": {"app": "A Board App"}, "rehearsal": rehearsal})
    monkeypatch.setattr(practice, "_GAME_AFTER_ROUND", [-1])
    monkeypatch.setattr(window_server, "seconds_since_someone_touched_it", lambda: 10_000.0)
    monkeypatch.setattr(practice, "_a_grant_would_lease", lambda app, setting: True)
    monkeypatch.setattr(proof_policy, "proof_run_active", lambda origin=None: True)
    assert practice._a_practice_game_due(("a-board", (1, 1))) is None
    monkeypatch.setattr(proof_policy, "proof_run_active", lambda origin=None: False)
    assert practice._a_practice_game_due(("a-board", (1, 1))) == ("a-board", "A Board App", 1)
    monkeypatch.setattr(window_server, "seconds_since_someone_touched_it", lambda: 30.0)
    assert practice._a_practice_game_due(("a-board", (1, 1))) is None


def test_a_practice_game_waits_while_the_screen_is_locked(monkeypatch) -> None:
    """LIVE 29 November 2026 a practice game began on a locked screen, waited 14 minutes to be able to look, came to
    nothing, and spent one of the day's games of the grant."""
    import core.agency.practising_between_games as practice
    import core.capabilities.window_server as window_server
    import core.perception.ambient_presence as ambient_presence
    import core.runtime.proof_policy as proof_policy

    rehearsal = _a_rehearsal()
    rehearsal.rounds = 3
    monkeypatch.setattr(practice, "_held", lambda name, written: {"app": "A Board App"})
    monkeypatch.setattr(practice, "_HELD", {"kept": {"app": "A Board App"}, "rehearsal": rehearsal})
    monkeypatch.setattr(practice, "_GAME_AFTER_ROUND", [-1])
    monkeypatch.setattr(window_server, "seconds_since_someone_touched_it", lambda: 10_000.0)
    asked_for_a_grant = []
    monkeypatch.setattr(practice, "_a_grant_would_lease", lambda app, setting: asked_for_a_grant.append(app) or True)
    monkeypatch.setattr(proof_policy, "proof_run_active", lambda origin=None: False)
    monkeypatch.setattr(ambient_presence, "the_screen_is_locked", lambda: True)
    assert practice._a_practice_game_due(("a-board", (1, 1))) is None and asked_for_a_grant == []
    monkeypatch.setattr(ambient_presence, "the_screen_is_locked", lambda: False)
    assert practice._a_practice_game_due(("a-board", (1, 1))) == ("a-board", "A Board App", 1)


def test_a_practice_game_waits_while_the_screen_may_not_be_read(monkeypatch) -> None:
    """LIVE 8 December 2026 four practice games overnight each waited their 14 minutes to look while something private
    was on the screen, and came to nothing. A screen she may not read, for whatever reason the capture policy gives,
    has no game on it to play."""
    import core.agency.practising_between_games as practice
    import core.capabilities.window_server as window_server
    import core.perception.ambient_presence as ambient_presence
    import core.runtime.proof_policy as proof_policy

    rehearsal = _a_rehearsal()
    rehearsal.rounds = 3
    monkeypatch.setattr(practice, "_held", lambda name, written: {"app": "A Board App"})
    monkeypatch.setattr(practice, "_HELD", {"kept": {"app": "A Board App"}, "rehearsal": rehearsal})
    monkeypatch.setattr(practice, "_GAME_AFTER_ROUND", [-1])
    monkeypatch.setattr(window_server, "seconds_since_someone_touched_it", lambda: 10_000.0)
    asked_for_a_grant = []
    monkeypatch.setattr(practice, "_a_grant_would_lease", lambda app, setting: asked_for_a_grant.append(app) or True)
    monkeypatch.setattr(proof_policy, "proof_run_active", lambda origin=None: False)
    monkeypatch.setattr(practice, "_WAITING", "")
    monkeypatch.setattr(ambient_presence, "why_the_screen_cannot_be_read", lambda: "private_visible")
    assert practice._a_practice_game_due(("a-board", (1, 1))) is None and asked_for_a_grant == []
    assert "private_visible" in practice._WAITING
    monkeypatch.setattr(ambient_presence, "why_the_screen_cannot_be_read", lambda: "")
    assert practice._a_practice_game_due(("a-board", (1, 1))) == ("a-board", "A Board App", 1)


@pytest.mark.host_observation
def test_why_the_screen_cannot_be_read_is_the_capture_policy_s_reason(monkeypatch) -> None:
    import core.perception.ambient_presence as ambient_presence
    import core.security.screen_capture_policy as policy

    refused = policy.ScreenCaptureAdmission(allowed=False, reason=policy.ScreenCaptureDenial.PRIVATE_VISIBLE)
    monkeypatch.setattr(policy, "evaluate_screen_capture_admission", lambda: refused)
    assert ambient_presence.why_the_screen_cannot_be_read() == "private_visible"
    monkeypatch.setattr(policy, "evaluate_screen_capture_admission", lambda: policy.ScreenCaptureAdmission(allowed=True))
    assert ambient_presence.why_the_screen_cannot_be_read() == ""


def test_a_practice_game_s_points_are_kept_at_the_setting_it_was_played_at(monkeypatch) -> None:
    import json

    import core.agency.practising_between_games as practice
    import core.skills.screen_pursuit_board_of_pieces as board
    from core.container import ServiceContainer

    rehearsal = _a_rehearsal()
    asked = []

    class _Engine:
        """Her capability engine: where her will decides on an act of hers on the desktop, and it runs governed."""

        async def execute(self, skill, params, context=None):
            from core.skills.screen_pursuit_a_setting import FOR_HER_PRACTICE

            # What a practice game changes is marked to be put back.
            assert FOR_HER_PRACTICE.get()
            assert skill == "computer_use" and params["action"] == "pursue_on_screen"
            assert context["origin"] == "her_practice"
            asked.append(json.loads(params["target"])["goal"])
            return {"handed_over": {"ended": "won", "settings_set": {"the other player's strength": "4"}}}

    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get",
                        lambda name, default=None: _Engine() if name == "capability_engine" else real_get(name, default))
    monkeypatch.setattr(board, "_keep_what_she_learned", lambda *args, **kwargs: None)
    monkeypatch.setattr(practice, "_written_now", lambda name: (1, 1))
    monkeypatch.setattr(practice, "_held", lambda name, written: {"app": "A Board App"})
    monkeypatch.setattr(practice, "_the_board_she_last_played", lambda: ("a-board", (1, 2)))
    monkeypatch.setattr(practice, "_HELD", {"kept": {"app": "A Board App", "looks": None, "rules": None},
                                            "rehearsal": rehearsal})
    came = asyncio.run(practice._a_practice_game("a-board", "A Board App", 4))
    assert asked == ["Play a game against the other player, with the other player's strength set to 4."]
    assert came == {"practice game": 4.0, "points": 1.0, "trial": None}
    assert rehearsal.results_vary == {"4.0": [1.0]}


def test_a_practice_game_kept_at_the_end_of_her_last_is_gone_on_with_at_its_own_setting(monkeypatch) -> None:
    """A practice game on a board with no clock is kept at the end of her time rather than hurried to it
    (core/skills/screen_pursuit_board_of_pieces.py): her next practice game goes on with it, at the setting it was
    begun at, and counts what it comes to there. One that cannot be gone on with is let go."""
    import json

    import core.agency.practising_between_games as practice
    import core.capabilities.window_server as window_server
    import core.runtime.proof_policy as proof_policy
    import core.skills.screen_pursuit_board_of_pieces as board
    from core.container import ServiceContainer

    rehearsal = _a_rehearsal()
    rehearsal.rounds = 3
    kept = {"target_app": "A Board App", "practice": True, "settings_set": {"the other player's strength": "6"}}
    held = [dict(kept)]
    let_go: list[str] = []
    monkeypatch.setattr(board, "a_practice_game_kept", lambda app: held[0] if app == "A Board App" else None)
    monkeypatch.setattr(board, "let_a_practice_game_go", lambda app, app_key="": let_go.append(app) or held.clear()
                        or held.append(None))
    monkeypatch.setattr(practice, "_held", lambda name, written: {"app": "A Board App"})
    monkeypatch.setattr(practice, "_HELD", {"kept": {"app": "A Board App", "looks": None, "rules": None},
                                            "rehearsal": rehearsal})
    monkeypatch.setattr(practice, "_GAME_AFTER_ROUND", [-1])
    monkeypatch.setattr(window_server, "seconds_since_someone_touched_it", lambda: 10_000.0)
    monkeypatch.setattr(practice, "_a_grant_would_lease", lambda app, setting: True)
    monkeypatch.setattr(proof_policy, "proof_run_active", lambda origin=None: False)
    # Due at the setting the kept game was begun at, not the one her results would choose now.
    assert practice._a_practice_game_due(("a-board", (1, 1))) == ("a-board", "A Board App", 6)

    asked: list[dict] = []
    comes = [{"ended": "out of time", "moves": 30, "on_a_clock": False}]

    class _Engine:
        async def execute(self, skill, params, context=None):
            asked.append(json.loads(params["target"]))
            return {"handed_over": comes[0]}

    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get",
                        lambda name, default=None: _Engine() if name == "capability_engine" else real_get(name, default))
    monkeypatch.setattr(board, "_keep_what_she_learned", lambda *args, **kwargs: None)
    monkeypatch.setattr(practice, "_written_now", lambda name: (1, 1))
    monkeypatch.setattr(practice, "_the_board_she_last_played", lambda: ("a-board", (1, 2)))
    # Kept again at the end of this one: nothing counted yet, and nothing let go.
    assert asyncio.run(practice._a_practice_game("a-board", "A Board App", 6)) is None
    assert asked[-1]["resume"] is True and asked[-1]["goal"].endswith("set to 6.") and let_go == []
    # Ended in the next: counted at the setting it was begun at.
    comes[0] = {"ended": "won", "moves": 41, "settings_set": {"the other player's strength": "6"}}
    assert asyncio.run(practice._a_practice_game("a-board", "A Board App", 6)) == {
        "practice game": 6.0, "points": 1.0, "trial": None}
    # Nothing there to go on with: let go, so the next practice game begins afresh, and is asked for as a new game.
    comes[0] = {"ended": "resume unavailable", "moves": 0, "theirs": 0}
    assert asyncio.run(practice._a_practice_game("a-board", "A Board App", 6)) is None
    assert let_go == ["A Board App"]
    asyncio.run(practice._a_practice_game("a-board", "A Board App", 4))
    assert "resume" not in asked[-1]


@pytest.mark.parametrize(("game", "at"), [
    ({"settings_set": {"the other player's strength": "4"}, "settings_played_at": {"the other player's strength": "24"}},
     4.0),
    ({"settings_set": {}, "settings_played_at": {"the other player's strength": "24"}}, 24.0),
    ({"settings_set": {"the number of threads": "2"}, "settings_shown": {"the other player's strength": "24"}}, 24.0),
    ({"settings_set": {"the number of threads": "2"}}, None),
    ({"settings_played_at": {"the other player's strength": "as it is"}}, None),
    ({}, None),
])
def test_a_game_was_played_at_the_strength_she_set_or_else_the_one_its_form_showed(game, at) -> None:
    """LIVE 13 December 2026 she was level with Stockfish after fifty moves of a practice game whose strength no press
    of hers had set, and nothing it came to would have counted at any strength."""
    import core.agency.practising_between_games as practice

    assert practice._the_strength_it_was_at(game) == at


def test_what_a_form_shows_a_setting_at_is_read_by_the_control_her_memory_knows_sets_it() -> None:
    """LIVE 29 November 2026 she won a game whose strength nothing she did had set: she had typed 24 into her own rating,
    and nothing kept what the game was played at."""
    from core.cognition.a_decision_asked_of_her_mind import KEPT
    from core.runtime.what_she_learned import remember
    from core.skills.screen_pursuit_a_setting import (
        WHICH_CONTROL,
        note_a_way_on_pressed,
        settings_shown,
    )

    remember(KEPT, {WHICH_CONTROL: {"situations": {
        "A Board App|the other player's strength": {"Depth": [3, 3], "Unknown ELO": [0, 3]}}}})
    form = {"layout": [{"text": "Unknown ELO", "center_x": 0.2, "center_y": 0.2},
                       {"text": "1500", "center_x": 0.4, "center_y": 0.2},
                       {"text": "Depth", "center_x": 0.6, "center_y": 0.4},
                       {"text": "24", "center_x": 0.8, "center_y": 0.4}]}
    assert settings_shown("A Board App", form) == {"the other player's strength": "24"}
    assert settings_shown("Another App", form) == {}
    keep: dict = {}
    note_a_way_on_pressed(keep, form, "A Board App")
    # A later screen that shows none of it leaves what the form showed.
    note_a_way_on_pressed(keep, {"layout": [{"text": "Moves", "center_x": 0.5, "center_y": 0.5}]}, "A Board App")
    assert keep["settings_shown"] == {"the other player's strength": "24"}


def test_a_game_somebody_asked_for_counts_where_her_results_vary_at_the_strength_it_was_played_at() -> None:
    """LIVE 29 November 2026 Bryan's games, one won and two lost at full strength, left the record that judges what her
    practice keeps with no game in it."""
    from types import SimpleNamespace

    from core.skills.screen_pursuit_board_of_pieces import _counted_where_her_results_vary

    rehearsal = SimpleNamespace(results_vary={}, on_trial=None)
    strength = {"the other player's strength": "24"}
    assert _counted_where_her_results_vary(rehearsal, "lost", strength) is None
    assert _counted_where_her_results_vary(rehearsal, "lost", strength) is None
    # Not counted: an ending not read, or a strength nothing read.
    assert _counted_where_her_results_vary(rehearsal, "result unconfirmed", strength) is None
    assert _counted_where_her_results_vary(rehearsal, "won", {}) is None
    assert Ladder.from_dict(rehearsal.results_vary).results == {24.0: [0.0, 0.0]}
    assert Ladder.from_dict(rehearsal.results_vary).next_setting(1.0) == 12.0
