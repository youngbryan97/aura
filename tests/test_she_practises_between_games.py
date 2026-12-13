"""Between games, when she is idle, she rehearses the last board she played and keeps what the round earns.

A game gives her rehearsal a round or two, while the other side thinks; how the pieces stand together needs tens of
thousands of positions her longer look has searched. Practice between games is the same rehearsal, run when no one
has spoken to her for a while and nothing of hers is at a board.
"""
from __future__ import annotations

import asyncio

import core.agency.practising_between_games as practice
import core.agency.what_a_kind_is_worth as worth
import core.skills.screen_pursuit_board_of_pieces as pursuit
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.perception.pieces_by_their_look import Looks
from tests.fixtures.a_game_of_pieces_to_learn import CHESS


def _a_board_she_played(app: str) -> None:
    rules = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, CHESS.start)
    position = CHESS.the_start()
    family = rules.family()
    for square, (side, _kind) in position.cells.items():
        if side == 0:
            from core.agency.pieces_by_their_kind import moves

            rules.offered(position, square, {m.end for m in moves(CHESS, position) if m.start == square}, family=family)
    # Fitted to the game as she holds it: practice begins again where the kinds or the one kept safe differ.
    rehearsal = worth.a_first_rehearsal(rules.family())
    rehearsal.earned = ["worth"]
    pursuit._keep_what_she_learned(app, Looks(), rules, rehearsal)


def _rounds_run(monkeypatch) -> list[int]:
    ran: list[int] = []

    def a_round(family, start, rehearsal, **options):
        rehearsal.rounds += 1
        rehearsal.last = {"kept": False, "tried": "moves"}
        ran.append(rehearsal.rounds)
        return rehearsal

    monkeypatch.setattr(worth, "rehearse", a_round)
    # Every round here is a round of rehearsal: preparing, looking into losses, trying how she looks and practice games
    # have tests of their own.
    import core.agency.how_she_looks_set_by_trying as trying

    monkeypatch.setattr(trying, "wants_a_round", lambda rehearsal: False)
    # Nor a practice game against the world's other player, which would take the screen.
    monkeypatch.setattr(practice, "_a_practice_game_due", lambda board: None)
    monkeypatch.setattr(practice, "_prepare_some", lambda name: (0, 0.0))
    monkeypatch.setattr(practice, "_investigate_some", lambda name, written: 0)
    monkeypatch.setattr(practice, "_HELD", {})
    monkeypatch.setattr(practice, "_RUNNING", None)
    monkeypatch.setattr(practice, "_on_mains", lambda: True)
    return ran


def _practise(orch=None) -> bool:
    async def go() -> bool:
        begun = practice.practise_when_idle(orch)
        if practice._RUNNING is not None:
            await practice._RUNNING
        return begun

    return asyncio.run(go())


def test_idle_she_plays_a_round_of_the_last_board_and_keeps_it(monkeypatch) -> None:
    import core.runtime.background_policy as policy

    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    assert _practise()
    assert ran == [1]
    assert pursuit._what_she_kept("A Practice Board")["rehearsal"].rounds == 1
    # The next round carries on the rehearsal she holds.
    assert _practise()
    assert ran == [1, 2]


def test_a_round_that_found_something_to_do_is_followed_by_the_next_at_once(monkeypatch) -> None:
    """MEASURED 12 December 2026: looking once a minute left 53 seconds between rounds with nothing to hold one up."""
    import core.runtime.background_policy as policy

    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    monkeypatch.setattr(practice, "_ANOTHER_AT_ONCE", False)
    # What a round says as it ends, with nothing begun on it.
    monkeypatch.setattr(practice, "_then_another", lambda *_a: lambda _round: None)
    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    assert _practise() and practice.another_round_at_once()
    # Not begun, for someone has spoken to her: it is looked to again when she next would, not over and over.
    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "user active 4s ago")
    assert not _practise() and not practice.another_round_at_once()
    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    monkeypatch.setattr(practice, "_one_round", lambda *_board: None)
    assert _practise() and not practice.another_round_at_once(), "a round that found nothing to do is not run again"

    # While one is under way it is not forgotten that the last one ended.
    async def under_way() -> None:
        practice._RUNNING = asyncio.ensure_future(asyncio.sleep(0.01))
        practice._ANOTHER_AT_ONCE = True
        assert not practice.practise_when_idle(None) and practice.another_round_at_once()
        await practice._RUNNING

    asyncio.run(under_way())


def test_the_next_round_begins_as_the_last_ends_with_nobody_asking_again(monkeypatch) -> None:
    """MEASURED 13 December 2026: whether another could follow at once was asked only by a pulse that came once a
    minute, so the gap between rounds was still 49 seconds in the middle case."""
    import core.runtime.background_policy as policy

    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    monkeypatch.setattr(practice, "_ANOTHER_AT_ONCE", False)
    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    came, ran = [{"kept": True}, {"kept": False}, None, {"kept": True}], []

    def a_round(*_board):
        ran.append(len(ran))
        return came[len(ran) - 1]

    monkeypatch.setattr(practice, "_one_round", a_round)

    async def asked_once(held_off) -> None:
        assert practice.practise_when_idle(None, held_off=held_off)
        while practice._RUNNING is not None and not practice._RUNNING.done():
            await asyncio.wait([practice._RUNNING])
            await asyncio.sleep(0)  # what the round does as it ends

    asyncio.run(asyncio.wait_for(asked_once(lambda: False), 10.0))
    assert ran == [0, 1, 2], "three rounds for one asking, and none after the one that found nothing to do"
    # Where heavy work is to wait, or nobody said how to ask, the next waits for the pulse.
    for held_off in (lambda: True, None):
        ran.clear()
        asyncio.run(asyncio.wait_for(asked_once(held_off), 10.0))
        assert ran == [0] and practice.another_round_at_once()


def test_a_round_that_could_play_no_pair_gives_its_turn_to_another_kind(monkeypatch) -> None:
    import core.agency.how_she_looks_set_by_trying as trying

    kept = {"rules": type("R", (), {"family": lambda self: CHESS})(), "looks": None}
    monkeypatch.setattr(practice, "_held", lambda *a: {"held": True})
    monkeypatch.setattr(practice, "_HELD", {"kept": kept, "rehearsal": None, "round_s": 5.0})
    monkeypatch.setattr(trying, "wants_a_round", lambda _rehearsal: True)
    monkeypatch.setattr(practice, "_another_to_try_against", lambda *a: (False, None))
    monkeypatch.setattr(trying, "a_round_of_trying", lambda *a, **k: {"tried": "how she looks", "pairs": 0})
    assert practice._tries_how_she_looks("A Practice Board", (1, 1)) is None


def test_a_game_played_since_is_what_practice_carries_on_from(monkeypatch) -> None:
    import core.runtime.background_policy as policy

    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    assert _practise()
    # A game writes its own record: its rehearsal, not the one in hand, is the next round's.
    _a_board_she_played("A Practice Board")
    assert _practise()
    assert ran == [1, 1]


def test_not_at_a_board_nor_when_she_is_not_idle_nor_on_battery(monkeypatch) -> None:
    import core.runtime.background_policy as policy

    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    with practice.at_a_board():
        assert not _practise()
    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "user active 4s ago")
    assert not _practise()
    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    monkeypatch.setattr(practice, "_on_mains", lambda: False)
    assert not _practise()
    assert ran == []


def test_she_practises_though_no_one_has_spoken_to_her_since_she_woke(monkeypatch) -> None:
    import core.runtime.background_policy as policy

    asked: list[dict] = []

    def reason(*args, **options):
        asked.append(options)
        return "" if options.get("allow_no_user_anchor") else "no_user_anchor"

    monkeypatch.setattr(policy, "background_activity_reason", reason)
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    assert _practise()
    assert ran == [1] and asked[-1]["allow_no_user_anchor"] is True


def test_a_round_that_ends_during_a_game_leaves_the_record_to_the_game(monkeypatch) -> None:
    import core.runtime.background_policy as policy

    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    monkeypatch.setattr(practice, "_HELD", {})
    monkeypatch.setattr(practice, "_RUNNING", None)
    monkeypatch.setattr(practice, "_on_mains", lambda: True)
    _a_board_she_played("A Practice Board")

    def a_round_that_a_game_interrupts(family, start, rehearsal, **options):
        practice._PLAYING += 1  # a game sits down while the round runs
        rehearsal.rounds += 1
        rehearsal.last = {"kept": False}
        return rehearsal

    monkeypatch.setattr(worth, "rehearse", a_round_that_a_game_interrupts)
    monkeypatch.setattr(practice, "_prepare_some", lambda name: (0, 0.0))
    monkeypatch.setattr(practice, "_investigate_some", lambda name, written: 0)
    try:
        assert _practise()
    finally:
        practice._PLAYING = 0
    assert pursuit._what_she_kept("A Practice Board")["rehearsal"].rounds == 0


def test_her_points_against_the_other_player_are_kept_before_a_fresh_rehearsal_earns_anything() -> None:
    """A rehearsal begun again (a change in which kind is kept safe) has earned nothing, so the weights kept stand; a game
    against the world's other player counted on it must not be lost with it."""
    from core.agency.how_the_pieces_move import HowThePiecesMove

    _a_board_she_played("A Kept Board")
    kept = pursuit._what_she_kept("A Kept Board")
    fresh = worth.a_first_rehearsal(kept["rules"].family())
    fresh.results_vary = {"12.0": [0.0]}
    assert not fresh.earned
    pursuit._keep_what_she_learned("A Kept Board", kept["looks"], kept["rules"], fresh)
    again = pursuit._what_she_kept("A Kept Board")["rehearsal"]
    assert again.results_vary == {"12.0": [0.0]} and again.earned == ["worth"]
    assert isinstance(kept["rules"], HowThePiecesMove)


def test_practice_thinks_with_half_as_many_cores_for_each_level_of_heat(monkeypatch):
    """Bryan, 29 November 2026: "how can we computationally get same output for less thermal". At "fair", her model wrote what
    somebody had asked for at 2.5 tokens a second where it writes 11, and practice had used every free core."""
    import core.agency.playing_pieces_by_kind as playing
    import core.runtime.thermal as thermal
    from core.agency import practising_between_games as practice

    monkeypatch.setattr(playing, "_cores_free", lambda: 16)
    for level, cores in ((0, 16), (1, 8), (2, 4), (3, 2)):
        monkeypatch.setattr(thermal, "thermal_state", lambda level=level: thermal.ThermalReading(level, "nsprocessinfo"))
        assert practice._cores_to_practise_with() == cores
    monkeypatch.setattr(playing, "_cores_free", lambda: 1)
    assert practice._cores_to_practise_with() == 1


def test_each_round_of_learning_from_a_better_one_is_seeded_by_how_many_she_has_had(monkeypatch):
    """A seed from the clock came round again every 27.8 hours, and a round on a seed played before, with a judgement
    unchanged since, plays the same games again and teaches her nothing new."""
    import core.agency.learning_from_a_better_one_at_a_board as board
    import core.skills.a_judge_her_world_keeps as judges

    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    seeds: list[int] = []

    def a_round(family, rehearsal, better, asked, *, seed, threads, seconds, **_more):
        seeds.append(seed)
        better.rounds += 1
        return {"seed": seed}

    monkeypatch.setattr(board, "a_round", a_round)
    monkeypatch.setattr(judges, "judges_her_world_keeps", lambda *a, **k: ({"outside": lambda place: 0.0}, lambda: None))
    for _ in range(3):
        name, written = practice._the_board_she_last_played()
        assert practice._learn_from_a_better_one(name, written) is not None
    assert seeds == [0, 1, 2]
    assert pursuit._what_she_kept("A Practice Board")["rehearsal"].better_one.rounds == 3


def test_the_programs_her_world_keeps_are_played_in_every_round_and_closed_with_it(monkeypatch):
    """The programs are opened as players, named as the judges are, in every round: what she learned is tested by
    games against them, and her lessons come also from her games against them. They are closed with the round; a game
    in the world calls the round's games off."""
    import core.agency.learning_from_a_better_one_at_a_board as board
    import core.skills.a_judge_her_world_keeps as judges
    from core.cognition.learning_from_a_better_one import ChoicesJudged

    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    opened, closed, given = [], [], []
    player = object()

    def players(*_a, **k):
        opened.append(k["named_at"])
        return {"outside": player}, lambda: closed.append(True)

    def a_round(family, rehearsal, better, asked, *, players, called_away, **_more):
        given.append((dict(players), called_away()))
        # As a fit would: what she learned goes on test.
        better.learning.testing = {"outside": ChoicesJudged()}
        better.rounds += 1
        return {}

    monkeypatch.setattr(board, "a_round", a_round)
    monkeypatch.setattr(judges, "judges_her_world_keeps", lambda *a, **k: ({"outside": lambda place: 0.0}, lambda: None))
    monkeypatch.setattr(judges, "players_her_world_keeps", players)
    for _ in range(2):
        name, written = practice._the_board_she_last_played()
        practice._learn_from_a_better_one(name, written)
    assert given == [({"outside": player}, False), ({"outside": player}, False)]
    # Named at each look a judge is asked at, so that the examiner her record shows best is found at either.
    assert opened == [board.JUDGES_LOOK_AT] * 2 and closed == [True] * 2
    monkeypatch.setattr(practice, "_PLAYING", 1)
    name, written = practice._the_board_she_last_played()
    practice._learn_from_a_better_one(name, written)
    assert given[-1][1] is True


def test_whether_a_practice_game_is_due_is_not_asked_on_her_loop(monkeypatch) -> None:
    """Asking reads her record of the board back whole where it was written since. LIVE 5 December 2026 at 14:35 UTC
    that held her event loop 5.4 s."""
    import threading

    import core.runtime.background_policy as policy

    monkeypatch.setattr(policy, "background_activity_reason", lambda *a, **k: "")
    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    asked_in: list[int] = []

    def due(board):
        asked_in.append(threading.get_ident())

    monkeypatch.setattr(practice, "_a_practice_game_due", due)
    assert _practise()
    assert asked_in and asked_in[0] != threading.get_ident()


def test_the_app_of_a_board_is_read_without_the_rest_of_it() -> None:
    _a_board_she_played("A Practice Board")
    name = pursuit._her_record("A Practice Board")
    assert pursuit.the_app_kept_under(name) == pursuit._kept_under(name)["app"] == "A Practice Board"
