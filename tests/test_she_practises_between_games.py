"""Between games she may take a turn of practice at a board she keeps, rehearsing it and keeping what the round earns.

A game gives her rehearsal a round or two, while the other side thinks; how the pieces stand together needs tens of
thousands of positions her longer look has searched. Practice between games is the same rehearsal, taken as a turn
she chooses on her own time, when nothing of hers is at a board.
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import core.agency.practising_between_games as practice
import core.agency.what_a_kind_is_worth as worth
import core.skills.screen_pursuit_board_of_pieces as pursuit
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.what_she_does_next import CameOf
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
    monkeypatch.setattr(practice, "_PAYS", {})
    monkeypatch.setattr(practice, "_on_mains", lambda: True)
    return ran


def _practise() -> bool:
    """A round of practice at the board kept last, where one may begin now: whether one ran."""
    async def go() -> bool:
        board = practice._the_board_she_last_played()
        if board is None or practice._why_not_now():
            return False
        await practice._practise(board)
        return True

    return asyncio.run(go())


def _the_board() -> str:
    board = practice._the_board_she_last_played()
    assert board is not None
    return board[0]


def test_a_round_of_practice_at_a_board_is_kept_with_it(monkeypatch) -> None:
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    assert _practise()
    assert ran == [1]
    assert pursuit._what_she_kept("A Practice Board")["rehearsal"].rounds == 1
    # The next round carries on the rehearsal she holds.
    assert _practise()
    assert ran == [1, 2]


def test_a_turn_goes_on_round_after_round_while_they_find_something_to_do(monkeypatch) -> None:
    """MEASURED 13 December 2026: rounds begun by a pulse once a minute left 49 seconds between them in the middle case.
    A turn of practice runs them one after another, and ends at a round that finds nothing to do."""
    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    came, ran = [{"kept": True}, {"kept": False}, None, {"kept": True}], []

    def a_round(*_board):
        ran.append(len(ran))
        return came[len(ran) - 1]

    monkeypatch.setattr(practice, "_one_round", a_round)
    done = asyncio.run(practice.a_turn_of_practice(_the_board()))
    assert ran == [0, 1, 2], "three rounds in the turn, and none after the one that found nothing to do"
    assert done.got == 0.0 and not done.advanced and "2 rounds" in done.what


def test_a_turn_comes_to_how_far_it_changed_what_she_will_do(monkeypatch) -> None:
    """A turn whose rounds changed what she does in a game is worth as much as they changed it, all of it at one of her
    turns in a game or more; one whose rounds wait on a test still to come has advanced, and comes to nothing yet."""
    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    name = _the_board()
    paid = iter([0.25, 0.25, None])

    def a_round(*_board):
        pays = practice._where_it_pays(name)
        try:
            pays.came_to("rehearses", next(paid))
        except StopIteration:
            return None
        return {"kept": True}

    monkeypatch.setattr(practice, "_one_round", a_round)
    done = asyncio.run(practice.a_turn_of_practice(name))
    assert done.got == 0.5 and done.advanced, "half a turn changed, and a round gathered for a test still to come"
    assert done.reward(60.0) > CameOf(got=0.0).reward(60.0)


def test_where_heavy_work_is_held_off_no_turn_is_offered_and_none_goes_on(monkeypatch) -> None:
    """LIVE 13 December 2026 rounds that followed one another went on while allostasis was protecting her memory."""
    from core.container import ServiceContainer

    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")

    class Held:
        def should_defer_heavy_work(self):
            return True, "protecting"

    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *a, **k: Held() if name == "allostasis_engine"
                        else real_get(name, *a, **k))
    assert practice.practice_she_could_do() == []
    done = asyncio.run(practice.a_turn_of_practice(_the_board()))
    assert ran == [] and done.got == 0.0


def test_a_turn_of_practice_is_offered_at_every_board_she_keeps_not_only_the_last(monkeypatch) -> None:
    """Until 15 December 2026 she practised only at the board whose record was written last; practice writes it, so the
    first board she practised at was the only one she ever would."""
    _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    _a_board_she_played("Another Practice Board")
    offered = practice.practice_she_could_do()
    assert len(offered) == 2 and {option.kind for option in offered} == {"practise"}
    assert {option.id for option in offered} == {f"practise:{name}" for name, _ in practice.the_boards_she_keeps()}
    assert all(callable(option.does) and set(option.known) == {"paying", "changed"} for option in offered)


def test_a_game_where_one_is_due_is_the_turn(monkeypatch) -> None:
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    name = _the_board()
    monkeypatch.setattr(practice, "_a_practice_game_due", lambda board: (board[0], "A Practice Board", 4))

    async def a_game(*_due):
        return {"practice game": 4, "points": 0.5}

    monkeypatch.setattr(practice, "_a_practice_game", a_game)
    done = asyncio.run(practice.a_turn_of_practice(name))
    assert ran == [] and done.got == 1.0 and "counted" in done.what

    async def not_counted(*_due):
        return None

    monkeypatch.setattr(practice, "_a_practice_game", not_counted)
    done = asyncio.run(practice.a_turn_of_practice(name))
    assert done.got == 0.0 and done.advanced, "kept at the end of her time to go on with in her next turn"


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
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    assert _practise()
    # A game writes its own record: its rehearsal, not the one in hand, is the next round's.
    _a_board_she_played("A Practice Board")
    assert _practise()
    assert ran == [1, 1]


def test_not_at_a_board_nor_on_battery(monkeypatch) -> None:
    ran = _rounds_run(monkeypatch)
    _a_board_she_played("A Practice Board")
    with practice.at_a_board():
        assert not _practise() and practice.practice_she_could_do() == []
    monkeypatch.setattr(practice, "_on_mains", lambda: False)
    assert not _practise() and practice.practice_she_could_do() == []
    assert ran == []


def test_a_round_whose_turn_was_cut_off_keeps_another_from_beginning_until_it_ends(monkeypatch) -> None:
    """Her own time cuts a turn off at its limit, and the round the turn began goes on in its thread: until it ends no
    other round begins and no turn is offered, for a second round would do the same work beside the first."""
    monkeypatch.setattr(practice, "_HELD", {})
    monkeypatch.setattr(practice, "_PAYS", {})
    monkeypatch.setattr(practice, "_on_mains", lambda: True)
    _a_board_she_played("A Practice Board")
    began, ends, ran = threading.Event(), threading.Event(), []

    def a_long_round(name, written):
        from core.runtime.lockdep import assert_no_locks_held

        assert not assert_no_locks_held("persisting a round", strict=True)
        ran.append(name)
        began.set()
        ends.wait(timeout=30)
        return {"kept": False}

    monkeypatch.setattr(practice, "_one_round_of", a_long_round)
    monkeypatch.setattr(practice, "_a_practice_game_due", lambda board: None)

    async def cut_off() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(practice.a_turn_of_practice(_the_board()), timeout=5.0)

    loop, threads = asyncio.new_event_loop(), ThreadPoolExecutor(2)
    loop.set_default_executor(threads)
    try:
        loop.run_until_complete(cut_off())
    finally:
        loop.close()
    try:
        assert began.wait(timeout=10)
        assert "still going" in practice._why_not_now()
        assert practice._one_round(*practice._the_board_she_last_played()) is None
        assert practice.practice_she_could_do() == [] and not _practise()
    finally:
        ends.set()
        threads.shutdown(wait=True)
    assert practice._why_not_now() == "" and practice.practice_she_could_do()
    assert len(ran) == 1


def test_a_round_that_ends_during_a_game_leaves_the_record_to_the_game(monkeypatch) -> None:
    monkeypatch.setattr(practice, "_HELD", {})
    monkeypatch.setattr(practice, "_PAYS", {})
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
