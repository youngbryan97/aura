from __future__ import annotations

import asyncio
import os
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.agency.her_judgement_as_it_goes import HerJudgement
from core.agency.in_the_middle_of_something import return_to_the_undertaking
from core.agency.pieces_by_their_kind import SECOND, moves
from core.cognition import how_she_goes_about_it
from core.resilience.cognitive_governor import CognitiveGovernor
from core.skills import a_game_of_hers_under_way as under_way
from core.skills import retained_board_session as checkpoints
from core.skills import screen_pursuit as pursuit
from core.skills import screen_pursuit_board_of_pieces as boards
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME
from tests.test_she_learns_a_game_of_pieces import _learned_by_playing


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("asked", [True, False])
async def test_a_stopped_turn_resumes_only_on_the_same_observed_board(monkeypatch, tmp_path, restarted, asked) -> None:
    """``asked``: whether she is asked to resume it, or only asked for a game in the window. A game of hers under way
    there is carried on either way (LIVE 14 December 2026: asked to continue a game given up 28 moves in, she looked for
    a board at its start and stopped)."""
    app = BoardApplication(NOBODYS_GAME, seed=5)
    rules = _learned_by_playing(NOBODYS_GAME, plies=180, seed=1)
    window = SimpleNamespace(owner="Fixture Board", pid=os.getpid(), number=50, bounds=(0, 0, app.wide, app.tall))
    monkeypatch.setattr(checkpoints, "state_root", lambda: tmp_path)
    monkeypatch.setattr(boards, "_SUSPENDED_GAMES", {})
    monkeypatch.setattr(boards, "_ACTIVE_GAMES", set())
    monkeypatch.setattr(boards, "_what_she_kept", lambda _app: {"rules": rules})
    kept: list[tuple] = []
    monkeypatch.setattr(boards, "_keep_what_she_learned", lambda *args: kept.append(args))
    monkeypatch.setattr(boards, "_KEPT_BY_HER_GAMES", {})
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.25)
    monkeypatch.setattr(playing, "_the_most_a_look_may_take", lambda *_args: 0.25)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda *args: None)
    monkeypatch.setattr("core.capabilities.window_server.window_of", lambda _app: window)

    async def pixels(_window):
        return await app.look()

    async def click(x, y, **_kwargs):
        return await app.click(x, y)

    async def ready(*_args):
        return None

    async def words(_app):
        return "Fixture board / 0-0"

    held_against: list[list[str]] = []

    async def no_result(*_args, as_it_went=(), **_kwargs):
        held_against.append(list(as_it_went))
        return "", ""

    monkeypatch.setattr("core.perception.what_the_pixels_show._the_pixels_of", pixels)
    monkeypatch.setattr("core.skills.screen_pursuit_surface.click_normalized", click)
    monkeypatch.setattr("core.capabilities.host_automation.get_host_automation",
                        lambda: SimpleNamespace(_ensure_input_target=ready))
    monkeypatch.setattr(boards, "_her_clock", ready)
    monkeypatch.setattr(boards, "the_words_in", words)
    monkeypatch.setattr(boards, "what_the_window_says_of_the_end", no_result)

    confirmed = asyncio.Event()
    recovery = asyncio.Event()
    simulating_recovery = False
    lose_next_read = False
    elapsed = 0.0
    monotonic = playing.monotonic_time
    seen_still = playing._seen_still
    monkeypatch.setattr(playing, "monotonic_time", lambda: monotonic() + elapsed)

    async def transient_capture_loss(*args, **kwargs):
        nonlocal lose_next_read
        if lose_next_read:
            lose_next_read = False
            recovery.set()
            return None
        return await seen_still(*args, **kwargs)

    monkeypatch.setattr(playing, "_seen_still", transient_capture_loss)

    def tell(line, **_kwargs):
        nonlocal elapsed, lose_next_read
        if line.startswith("I played"):
            if simulating_recovery and not recovery.is_set():
                elapsed += playing.NO_ANSWER_AFTER_S + 1
                lose_next_read = True
                return
            confirmed.set()

    monkeypatch.setattr(pursuit, "_tell", tell)
    governor = CognitiveGovernor()

    async def interrupt_after_a_move(*, resume: bool = False):
        async def play():
            return await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 150, {}, resume=resume)

        async def desktop_step():
            return await governor.execute_safely("computer use", play)

        confirmed.clear()
        turn = asyncio.create_task(governor.execute_safely("desktop task", desktop_step))
        witness = asyncio.create_task(confirmed.wait())
        try:
            done, _ = await asyncio.wait((turn, witness), timeout=12, return_when=asyncio.FIRST_COMPLETED)
            assert witness in done, turn.result() if turn.done() else app.made
        finally:
            witness.cancel()
            turn.cancel()
            await asyncio.gather(turn, witness, return_exceptions=True)

    await interrupt_after_a_move()
    retained = boards._SUSPENDED_GAMES[window.owner.casefold()].session.game
    # The stretch played some of it, so going on with it is the game it was (core/executive/her_own_passes.py).
    assert boards._SUSPENDED_GAMES[window.owner.casefold()].kept_for["moved_on"] is True
    assert boards._ACTIVE_GAMES == set()
    assert retained.made == 1 and len(retained.played) == 1 and retained.believed.turn == SECOND
    assert retained.did.as_record()["done"] == 1
    # What it had shown her by then is kept, though it was stopped before any end.
    [(world, _looks, learned, _rehearsal, went_wrong, they_answered, held_so, *_worked_out)] = kept
    assert world == window.owner and learned is retained.learned and held_so is retained.held
    assert went_wrong is retained.went_wrong and they_answered is retained.they_answered
    # And the keep went through to its end: what went wrong in it would not be seen here, the turn being a stopped one.
    assert list(boards._KEPT_BY_HER_GAMES) == [boards._her_record(window.owner)]
    if restarted:
        assert checkpoints._path(window.owner.casefold()).is_file()
        boards._SUSPENDED_GAMES.clear()

    clicks = app.clicks
    from core.runtime import process_identity

    started = process_identity.capture_identity(window).create_time
    with monkeypatch.context() as patched:
        patched.setattr(process_identity, "_create_time", lambda _pid: started + 1)
        assert await boards.played_a_board_of_pieces(
            window.owner, time.monotonic() + 3, {}, resume=True, resume_window=(window.pid, window.number),
        ) is None
        assert app.clicks == clicks
    assert await boards.played_a_board_of_pieces(
        window.owner, time.monotonic() + 3, {}, resume=True, resume_window=(window.pid, window.number + 1),
    ) is None
    assert app.clicks == clicks
    window.number += 1
    assert await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {}, resume=True) is None
    window.number -= 1
    held = app.position
    app.position = app.family.the_start()
    rejected = await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {}, resume=True)
    assert rejected["ended"] == "resume unavailable" and app.clicks == clicks
    if restarted:
        boards._SUSPENDED_GAMES.clear()

    app.position = held
    app.make(moves(app.family, app.position)[0])
    simulating_recovery = True
    # Supply the opponent's reply after the capture gap. The original
    # session should continue far enough to record another physical act.
    async def answer_after_gap():
        await recovery.wait()
        if app.position.turn == SECOND:
            app.make(moves(app.family, app.position)[0])

    answering = asyncio.create_task(answer_after_gap())
    try:
        await interrupt_after_a_move(resume=asked)
    finally:
        answering.cancel()
        await asyncio.gather(answering, return_exceptions=True)
    resumed = boards._SUSPENDED_GAMES[window.owner.casefold()].session.game
    assert boards._SUSPENDED_GAMES[window.owner.casefold()].kept_for["moved_on"] is True
    assert (resumed is not retained) == restarted
    assert resumed.instance == retained.instance
    assert recovery.is_set()
    assert resumed.made == 3 and resumed.theirs == 2
    assert len(resumed.played) == len(app.made) == 5
    assert resumed.did.as_record()["done"] == 3
    # Back at the game, what the window says of its end is held against what it showed up to when she left.
    assert held_against[0] == ["Fixture board", "0-0"]
    if not asked:
        # Taken up unasked, a game the board no longer shows is let go, so that the next look begins the one shown.
        app.position = app.family.the_start()
        clicks = app.clicks
        assert await boards.played_a_board_of_pieces(window.owner, time.monotonic() + 3, {}) is None
        assert window.owner.casefold() not in boards._SUSPENDED_GAMES and app.clicks == clicks
        from core.runtime.process_identity import capture_identity

        started = capture_identity(window).create_time
        assert checkpoints.load(window.owner.casefold(), (window.pid, window.number), started) is None


@pytest.mark.parametrize(("begun_in_practice", "practising", "carried_on"), [
    (False, False, True), (True, True, True), (True, False, True), (False, True, False)])
def test_a_game_asked_for_carries_on_her_practice_game_and_her_practice_leaves_an_asked_one(begun_in_practice,
                                                                                            practising, carried_on):
    """LIVE 14 December 2026, asked for a new game against Stockfish at full strength, she found a game her practice had
    begun in the same window against it at full strength, five moves in, and asked for a person."""
    held = SimpleNamespace(owner=(1, 2), kept_for={"target_app": "a-board", "practice": begun_in_practice},
                           session=SimpleNamespace(in_progress=True, pending=None, game=SimpleNamespace(made=5)))
    assert under_way.taken_up(held, (1, 2), practising, "a-board") is carried_on
    assert held.kept_for["practice"] is (begun_in_practice and practising)
    assert held.kept_for["target_app"] == "a-board"
    assert under_way.taken_up(held, (1, 3), practising, "a-board") is False
    held.session.in_progress = False
    assert under_way.taken_up(held, (1, 2), practising, "a-board") is False
    assert under_way.taken_up(None, (1, 2), practising, "a-board") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [False, True])
async def test_an_interrupted_dispatch_can_advance_the_board_without_inventing_custody(tmp_path, monkeypatch,
                                                                                      acknowledged):
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat = playing.a_board_of_two_sides_at_its_start(await app.look())
    names = {kind: seat.start[square][1] for square, (_, kind) in app.position.cells.items()}
    observed_family = replace(app.family, start=seat.start, kinds={
        names[kind]: replace(piece, letter=names[kind]) for kind, piece in app.family.kinds.items()
    })
    rules = _learned_by_playing(observed_family, plies=180, seed=1)
    game = playing._Game(rules, observed_family.the_start(), instance="same-game")
    game.judgement = HerJudgement(playing.PLAYING, game.instance)
    game.judgement.read(12, 3)
    game.judgement.read(8, 2)
    move = moves(app.family, app.position)[0]
    act = game.did.proposed("the first move")
    game.did.attempted(act)
    if acknowledged:
        game.did.dispatched(act)
    undertaking = {"pauses": 2, "planned_at": 1, "awaiting_outcome": [],
                   "plan": {"task": playing.PLAYING, "after": "protect the options that are still open"}}
    window_game = checkpoints.WindowGame((1, 2), seat, playing.BoardSession(game=game, pending=(move, act),
                                                                            undertaking=undertaking),
                                         turn_weights=[0.1, 0.4])
    window_game.words.read(["12.", "0-0", "0-0"], began=4.0, ended=4.5)
    window_game.words.went_on()
    window_game.words.read(["12.", "0-0", "13."], began=90.0, ended=90.5)
    monkeypatch.setattr(checkpoints, "state_root", lambda: tmp_path)
    await checkpoints.save("fixture board", window_game.owner, 1000.0, window_game)
    assert checkpoints.load("fixture board", window_game.owner, 1001.0) is None
    held = checkpoints.load("fixture board", window_game.owner, 1000.0)
    assert held.session.game.judgement.read(5, 1).fell == 3
    assert held.session.undertaking == undertaking
    assert held.turn_weights == [0.1, 0.4]
    assert (held.words.as_it_went, held.words.last_read) == (["12.", "0-0"], ["12.", "0-0", "13."])
    return_to_the_undertaking(playing.PLAYING, game.instance, held.session.undertaking)
    assert how_she_goes_about_it.plan_of(playing.PLAYING, game.instance).after == undertaking["plan"]["after"]
    how_she_goes_about_it.over(playing.PLAYING, game.instance)

    app.make(move)
    app.make(moves(app.family, app.position)[0])
    seen = held.seat.looks.read(await app.look(), held.seat.lattice, settled=True)
    assert await playing._reconcile_interrupted_move(held.seat, seen, held.session)
    assert held.session.game.believed.turn == SECOND
    assert held.session.game.did.as_record()["done"] == held.session.game.made == int(acknowledged)
    assert held.session.pending is None
    assert held.session.in_progress

    await checkpoints.save("fixture board", window_game.owner, 1000.0, None)
    assert checkpoints.load("fixture board", window_game.owner, 1000.0) is None


@pytest.mark.asyncio
async def test_recovery_corrects_a_displaced_grid_and_withdraws_a_false_move(monkeypatch):
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    app = BoardApplication(NOBODYS_GAME, seed=5)
    picture = await app.look()
    seat = playing.a_board_of_two_sides_at_its_start(picture)
    correct = seat.lattice
    seat.lattice = replace(correct, top=correct.top + correct.height)
    known = playing.Position(cells=seat.start, turn=playing.FIRST)
    extra = next((r, c) for r in range(seat.rows) for c in range(seat.columns) if (r, c) not in known.cells)
    bad = replace(known, cells={**known.cells, extra: (playing.FIRST, next(iter(known.cells.values()))[1])})
    learned = playing.HowThePiecesMove.from_the_start(seat.rows, seat.columns, seat.start)
    game = playing._Game(learned, bad, earlier=[known, bad, replace(bad, turn=SECOND)],
                         played=[playing.UNSEEN, playing.UNSEEN, "a false move", playing.UNSEEN], made=1)
    act = game.did.proposed("a false move")
    game.did.attempted(act)
    game.did.dispatched(act)
    game.did.settled(act, playing.ACCEPTED, known_by="a shifted picture")
    session = playing.BoardSession(game=game)

    before = seat.looks.read(picture, seat.lattice, settled=True)
    assert await playing._resume_from_the_visible_board(seat, app.look, (picture, before), session, lambda _: None)
    assert seat.lattice == correct and game.believed == known
    assert game.made == 0 and game.did.done() == [] and game.did.unsettled() == ["a false move"]
