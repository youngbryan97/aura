"""She takes up something already under way that she did not begin: held against how it begins, what stands now says
whether it is that thing at all, what has not moved, who opened it and whose move it is.

Bryan, 18 December 2026, asked whether taking up a game from a position of its own would be made for one game; the part
that reads what has gone on knows no board, and is tried here on other things first. The positions are openings published
for testing (official-stockfish/books, UHO_4060_v4, public domain), not ones chosen for her.

LIVE 18 December 2026 the other player took 33 seconds over a move, and a side that had not moved in six seconds was
taken to be waiting for her.
"""
from __future__ import annotations

import asyncio
import functools

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency import sitting_down_partway as partway
from core.agency.how_the_pieces_move import turned_round_from
from core.agency.pieces_by_their_kind import FIRST, SECOND, Position, after, moves
from core.cognition.taking_up_what_is_under_way import how_far_it_has_gone
from core.cognition.the_same_start_under_other_names import the_same_start
from core.perception.pieces_by_their_look import Looks
from core.skills import screen_pursuit_board_of_pieces as boards
from core.skills.screen_pursuit_a_setting import FOR_HER_PRACTICE
from core.skills.screen_pursuit_looking import MOVES_SAID
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen
from tests.test_she_learns_a_game_of_pieces import _learned_by_playing

#: The first four lines of the published set.
OPENINGS = (
    "r1bq1rk1/ppp2ppp/5n2/2bp4/2NPP3/2P5/PP3PPP/RNBQK2R w KQ - 0 9",
    "r2q1rk1/ppp1ppbp/2np1npB/8/2PP4/2N2P2/PP1Q1PPP/R3KB1R w KQ - 6 9",
    "rn1q1rk1/1bp1ppbp/p2p1np1/1p6/3PP3/2PB1N2/PP1NQPPP/R1B2RK1 w - - 0 9",
    "r1bqkb1r/5ppp/p1np1n2/1p2p3/4P3/2N1B1N1/PPP2PPP/R2QKB1R w KQkq - 0 9",
)


# What has gone on, read of things that are no board.

KITCHEN = {"hook": ("Ana", "pan"), "rack": ("Ana", "cup"), "shelf": ("Ana", "cup"), "bowl": ("Bo", "dough"),
           "tray": ("Bo", "cup")}


def test_what_has_moved_and_what_is_gone_is_read_of_anything_that_stands_in_places() -> None:
    now = {"hook": ("Ana", "pan"), "sink": ("Ana", "cup"), "tray": ("Bo", "cup"), "bowl": ("Bo", "dough")}
    gone_on = how_far_it_has_gone({"morning": KITCHEN}, now)
    assert gone_on is not None and gone_on.began_as == ("morning",)
    assert gone_on.as_they_began == {"hook", "tray", "bowl"}
    assert gone_on.away == {"Ana": 1, "Bo": 0} and gone_on.gone == {"Ana": 1, "Bo": 0}
    assert not gone_on.only_one_has_moved("Ana")


def test_the_same_thing_seen_from_elsewhere_is_gone_on_as_far() -> None:
    now = {"hook": ("Ana", "pan"), "sink": ("Ana", "cup"), "tray": ("Bo", "cup"), "bowl": ("Bo", "dough")}
    gone_on = how_far_it_has_gone({"morning": KITCHEN}, now).seen_otherwise(str.upper, {"Ana": "she", "Bo": "he"}.get)
    assert gone_on.as_they_began == {"HOOK", "TRAY", "BOWL"}
    assert gone_on.away == {"she": 1, "he": 0} and gone_on.gone == {"she": 1, "he": 0}


def test_one_thing_become_another_is_the_same_thing_gone_on_only_where_it_may_become_it() -> None:
    now = {**KITCHEN, "bowl": ("Bo", "bread")}
    assert how_far_it_has_gone({"morning": KITCHEN}, now) is None
    baked = how_far_it_has_gone({"morning": KITCHEN}, now,
                                may_become=lambda kind: {"dough": ["loaf"], "loaf": ["bread"]}.get(kind, ()))
    assert baked is not None and baked.away == {"Ana": 0, "Bo": 1}
    # One dough cannot have become two loaves.
    assert how_far_it_has_gone({"morning": KITCHEN}, {"bowl": ("Bo", "bread"), "tray": ("Bo", "bread")},
                               may_become=lambda kind: ["bread"] if kind == "dough" else ()) is None


def test_what_never_goes_being_gone_says_it_is_over_or_is_something_else() -> None:
    now = {place: held for place, held in KITCHEN.items() if place != "hook"}
    assert how_far_it_has_gone({"morning": KITCHEN}, now) is not None
    assert how_far_it_has_gone({"morning": KITCHEN}, now, never_gone=["pan"]) is None


def test_the_beginning_most_of_it_still_fits_is_the_one_it_had_and_a_tie_names_both() -> None:
    evening = {**KITCHEN, "hook": ("Ana", "cup"), "rack": ("Ana", "pan")}
    beginnings = {"morning": KITCHEN, "evening": evening}
    assert how_far_it_has_gone(beginnings, {**KITCHEN}).began_as == ("morning",)
    told_by_neither = {"shelf": ("Ana", "cup"), "bowl": ("Bo", "dough")}
    both = how_far_it_has_gone(beginnings, told_by_neither)
    assert set(both.began_as) == {"morning", "evening"} and both.as_they_began == {"shelf", "bowl"}


def test_something_where_nothing_stands_as_it_began_is_not_said_to_be_it() -> None:
    assert how_far_it_has_gone({"morning": KITCHEN}, {"floor": ("Ana", "cup")}) is None
    assert how_far_it_has_gone({"morning": KITCHEN}, {}) is None
    assert how_far_it_has_gone({"morning": KITCHEN}, {"hook": ("Cy", "pan")}) is None


# The same, at a board she has played before.


@functools.lru_cache(maxsize=1)
def _known():
    """Her looks and rules of a board she has sat at from the side that opens, under the names she gave its kinds."""
    app = BoardApplication(CHESS, seed=3)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    names = the_same_start(CHESS.start, seat.start)
    learned = _learned_by_playing(CHESS, plies=400, seed=1).under_other_names(names)
    learned.first_was_hers = True
    return seat.looks.as_memory(), learned.as_memory(), names


def _what_she_knows():
    from core.agency.how_the_pieces_move import HowThePiecesMove

    looks, learned, names = _known()
    return Looks.from_memory(looks), HowThePiecesMove.from_memory(learned), names


def _at(fen: str, *, she_opens: bool, **how) -> BoardApplication:
    """The application showing ``fen``, seen from the side that opens or turned round for the other."""
    app = BoardApplication(CHESS, seed=3, **how)
    app.position = from_fen(fen)
    if not she_opens:
        app.turns_round()
    return app


@pytest.mark.parametrize("she_opens", (True, False))
@pytest.mark.parametrize("fen", OPENINGS)
def test_a_game_under_way_is_read_as_it_stands_from_either_seat(fen: str, she_opens: bool) -> None:
    looks, learned, names = _what_she_knows()
    app = _at(fen, she_opens=she_opens)
    seat = partway.a_board_under_way(app.draw(), looks, learned)
    assert seat is not None
    assert seat.stands == {square: (side, names[kind]) for square, (side, kind) in app.position.cells.items()}
    assert seat.start == (learned.start if she_opens else turned_round_from(learned.start, 8, 8))
    assert seat.opens is she_opens
    assert partway.whose_move_it_is(seat) == (FIRST if she_opens else SECOND)
    # What may still be done only by what has not moved is kept, and nothing else is held to be unmoved.
    assert {sq for sq in app.position.unmoved if sq in seat.stands} <= seat.gone_on.as_they_began
    assert all(seat.start[sq] == seat.stands[sq] for sq in seat.gone_on.as_they_began)


def test_a_game_at_its_beginning_is_not_one_under_way() -> None:
    looks, learned, _names = _what_she_knows()
    assert partway.a_board_under_way(BoardApplication(CHESS, seed=3).draw(), looks, learned) is None


def test_a_board_that_could_not_have_come_of_her_game_is_not_taken_up() -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(OPENINGS[0], she_opens=True)
    app.position = Position(cells={**app.position.cells, (3, 0): (FIRST, "R"), (3, 1): (FIRST, "R")}, turn=FIRST)
    assert partway.a_board_under_way(app.draw(), looks, learned) is None


@pytest.mark.parametrize("she_opens", (True, False))
def test_one_move_into_the_game_it_is_the_other_sides(she_opens: bool) -> None:
    looks, learned, _names = _what_she_knows()
    seat = partway.a_board_under_way(
        _at("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", she_opens=she_opens).draw(), looks, learned)
    assert partway.whose_move_it_is(seat) == (SECOND if she_opens else FIRST)


def test_who_opens_is_not_said_where_her_record_cannot_say_it() -> None:
    _looks, learned, _names = _what_she_knows()
    last = partway.how_it_last_began(learned)
    turned = turned_round_from(learned.start, 8, 8)
    assert partway.who_opens(learned.start, last) is True and partway.who_opens(turned, last) is False
    learned.first_was_hers = None
    assert partway.who_opens(learned.start, partway.how_it_last_began(learned)) is None
    # A game that begins alike from either side does not say which side she sits at.
    alike = {(0, 0): (FIRST, "0"), (7, 7): (SECOND, "0")}
    assert partway.who_opens(alike, (alike, True, 8, 8)) is None


# Playing on from it.


def _played_on(monkeypatch, app: BoardApplication, seat, learned, *, seconds: float, they_wait_for=lambda: True,
               session=None):
    """The game played on from where she sits down, the other side moving only once ``they_wait_for`` is so."""
    if learned is not None:
        learned.start = dict(seat.start)
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.3)
    monkeypatch.setattr(playing, "_the_most_a_look_may_take", lambda *_args: 0.2)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda *args: None)
    said: list[str] = []
    sat_down_to = app.position

    async def run() -> dict:
        stop = asyncio.Event()

        async def slow_to_open() -> None:
            while not they_wait_for() and not stop.is_set():  # noqa: ASYNC110 - what is waited for is hers to do
                await asyncio.sleep(0.02)
            await app.answers(stop)

        answering = asyncio.create_task(slow_to_open())
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=seconds, say=said.append,
                                                     thinks_s=0.1, learned=learned, session=session)
        finally:
            stop.set()
            await answering

    came = asyncio.run(run())
    return came, sat_down_to, said


def _whose(app: BoardApplication, began: Position) -> list[int]:
    """Whose each move made was, played again from where she sat down."""
    position, turns = began, []
    for move in app.made:
        assert move in moves(CHESS, position), "every move made is one the game allows from where it stood"
        turns.append(position.turn)
        position = after(CHESS, position, move)
    return turns


@pytest.mark.parametrize("she_opens", (True, False))
def test_she_plays_on_from_where_it_stands(monkeypatch, she_opens: bool) -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(OPENINGS[3], she_opens=she_opens, leaves_it_going=True, keeps_early_moves=True)
    seat = partway.a_board_under_way(app.draw(), looks, learned)
    begins, session = dict(seat.start), playing.BoardSession()
    came, sat_down_to, said = _played_on(monkeypatch, app, seat, learned, seconds=12.0, session=session,
                                         they_wait_for=lambda: app.clicks > 1)
    # She began from the board as it stood, with what had not moved, and only that, still unmoved.
    first = session.game.earlier[0]
    assert first.cells == seat.stands and first.unmoved == seat.gone_on.as_they_began
    whose = _whose(app, sat_down_to)
    assert whose[0] == (FIRST if she_opens else SECOND) and came["moves"] >= 2, (came["ended"], said[-4:])
    assert whose == [whose[0] if i % 2 == 0 else 1 - whose[0] for i in range(len(whose))]
    # How the game begins is still how it begins, not where she sat down to it.
    assert came["learned"].start == begins and came["learned"].first_was_hers is she_opens


def test_a_side_slow_to_open_is_waited_for_and_no_move_is_left_for_later(monkeypatch) -> None:
    """The board takes a move made on their turn and plays it once it is hers."""
    looks, learned, _names = _what_she_knows()
    app = _at("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", she_opens=False, leaves_it_going=True,
              keeps_early_moves=True)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw(), looks)
    seat.opens = partway.who_opens(seat.start, partway.how_it_last_began(learned))
    assert seat.opens is False
    early: list = []
    keep = app._early

    def _watched(square):
        kept = keep(square)
        early.append(app.early)
        return kept

    monkeypatch.setattr(app, "_early", _watched)
    # They open only once she has picked two pieces up and put them down again: seconds do not say what she does.
    came, sat_down_to, _said = _played_on(monkeypatch, app, seat, learned, seconds=12.0,
                                          they_wait_for=lambda: len(early) >= 2 and app.picked is None)
    assert _whose(app, sat_down_to)[0] == SECOND and came["moves"] >= 1
    assert early and not any(early), "pieces were picked up to see that the game was on, and none was moved"


def test_their_move_made_as_she_picks_a_piece_up_is_seen_as_the_game_being_on(monkeypatch) -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(OPENINGS[0], she_opens=False, leaves_it_going=True, keeps_early_moves=True)
    seat = partway.a_board_under_way(app.draw(), looks, learned)
    theirs = next(move for move in moves(CHESS, app.position) if move.taken_at is None)
    touched: list = []

    def they_move_first(square):
        touched.append(square)
        app.make(theirs)
        return True

    monkeypatch.setattr(app, "_early", they_move_first)
    came, sat_down_to, said = _played_on(monkeypatch, app, seat, learned, seconds=12.0,
                                         they_wait_for=lambda: len(app.made) > 1)
    assert len(touched) == 1 and came["ended"] != "not taking moves", said[-3:]
    assert _whose(app, sat_down_to)[0] == SECOND and came["moves"] >= 1


def test_a_side_that_never_opens_is_not_waited_for_for_ever(monkeypatch) -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(OPENINGS[0], she_opens=False, keeps_early_moves=True)
    app.position = Position(cells=app.position.cells, turn=FIRST, unmoved=app.position.unmoved)
    seat = partway.a_board_under_way(app.draw(), looks, learned)
    assert partway.whose_move_it_is(seat) == SECOND, "by her record it is theirs, and the board says otherwise"
    monkeypatch.setattr(playing, "NO_ANSWER_AFTER_S", 1.0)
    came, sat_down_to, _said = _played_on(monkeypatch, app, seat, learned, seconds=12.0)
    assert _whose(app, sat_down_to)[0] == FIRST and came["moves"] >= 1


def test_where_it_is_theirs_and_the_board_answers_nothing_no_game_is_on(monkeypatch) -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(OPENINGS[0], she_opens=False)
    seat = partway.a_board_under_way(app.draw(), looks, learned)
    came, _sat_down_to, _said = _played_on(monkeypatch, app, seat, learned, seconds=12.0, they_wait_for=lambda: False)
    assert came["ended"] == "not taking moves" and not app.made


# The board turned round after she read it. LIVE 18 December 2026 it was, about a second after she pressed for a game to
# start: she took the other side's pieces for hers, and left a game that was on.

THE_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _seated(app: BoardApplication, looks, learned):
    seat = partway.a_board_under_way(app.draw(), looks, learned)
    if seat is None:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw(), looks)
        seat.opens = partway.who_opens(seat.start, partway.how_it_last_began(learned))
    return seat


@pytest.mark.parametrize("they_have_moved", (False, True))
@pytest.mark.parametrize("fen", (THE_START, *OPENINGS))
def test_her_seat_is_turned_with_the_board(fen: str, they_have_moved: bool) -> None:
    looks, learned, names = _what_she_knows()
    app = _at(fen, she_opens=True)
    seat = _seated(app, looks, learned)
    held = dict(seat.stands or seat.start)
    assert partway.turned_with_the_board(seat, held, looks.read(app.draw(), seat.lattice), learned.family()) is None
    assert seat.opens is True
    app.turns_round()
    stood = {square: (side, names[kind]) for square, (side, kind) in app.position.cells.items()}
    if they_have_moved:
        app.make(moves(CHESS, app.position)[0])
    turned = partway.turned_with_the_board(seat, held, looks.read(app.draw(), seat.lattice), learned.family())
    assert turned == stood
    # As she would have sat down to it had she read it after it was turned.
    looks, learned, _names = _what_she_knows()
    afresh = _seated(_at(fen, she_opens=False), looks, learned)
    assert (seat.her_seen_side, seat.start, seat.stands, seat.opens) == (
        afresh.her_seen_side, afresh.start, afresh.stands, afresh.opens)
    if afresh.gone_on is not None:
        assert (seat.gone_on.as_they_began, dict(seat.gone_on.away), dict(seat.gone_on.gone)) == (
            afresh.gone_on.as_they_began, dict(afresh.gone_on.away), dict(afresh.gone_on.gone))


def test_a_board_changed_some_other_way_does_not_turn_her_seat() -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(OPENINGS[0], she_opens=True)
    seat = _seated(app, looks, learned)
    held, was = dict(seat.stands), (seat.her_seen_side, dict(seat.start), seat.opens)
    app.position = from_fen(OPENINGS[1])
    assert partway.turned_with_the_board(seat, held, looks.read(app.draw(), seat.lattice), learned.family()) is None
    assert (seat.her_seen_side, seat.start, seat.opens) == was


@pytest.mark.parametrize("fen", (THE_START, OPENINGS[0]))
def test_she_plays_the_side_the_board_was_turned_to(monkeypatch, fen: str) -> None:
    looks, learned, _names = _what_she_knows()
    app = _at(fen, she_opens=True, leaves_it_going=True, keeps_early_moves=True)
    seat, session = _seated(app, looks, learned), playing.BoardSession()
    app.turns_round()
    began = turned_round_from(learned.start, 8, 8)
    came, sat_down_to, said = _played_on(monkeypatch, app, seat, learned, seconds=12.0, session=session,
                                         they_wait_for=lambda: app.clicks > 1)
    assert came["moves"] >= 1, (came["ended"], said[-4:])
    assert _whose(app, sat_down_to)[0] == SECOND
    assert came["learned"].start == began and came["learned"].first_was_hers is False


def test_a_board_never_met_before_is_learned_the_way_round_it_was_turned_to(monkeypatch) -> None:
    app = BoardApplication(CHESS, seed=3, leaves_it_going=True)
    seat, session = playing.a_board_of_two_sides_at_its_start(app.draw()), playing.BoardSession()
    began = turned_round_from(seat.start, 8, 8)
    app.turns_round()
    came, _sat_down_to, said = _played_on(monkeypatch, app, seat, None, seconds=8.0, session=session)
    assert session.game.learned.start == began and session.game.first_is_hers is False, (came["ended"], said[-4:])


# Whose game it is to take up.


def _taken_up(keep: dict, *, goal: str = "", practising: bool = False):
    looks, learned, _names = _what_she_knows()
    picture = _at(OPENINGS[0], she_opens=True).draw()
    said, hers = MOVES_SAID.set({"goal": goal}), FOR_HER_PRACTICE.set(practising)
    try:
        return asyncio.run(boards._a_game_gone_on("Fixture Board", keep, {"looks": looks}, learned, picture)), learned
    finally:
        MOVES_SAID.reset(said)
        FOR_HER_PRACTICE.reset(hers)


def test_a_game_her_own_press_led_to_is_hers_to_take_up() -> None:
    keep = {"ways_on_taken": ["Start game"]}
    seat, learned = _taken_up(keep, goal="play a game against the engine")
    assert seat is not None and learned.start == seat.start and keep["board_input"]["posted"] == 0


def test_a_game_she_is_asked_to_go_on_with_is_hers_to_take_up() -> None:
    assert _taken_up({}, goal="carry on with this game")[0] is not None


def test_somebody_elses_board_is_left_alone() -> None:
    """A half-played board on the screen may be somebody's own work."""
    assert _taken_up({}, goal="play a game against the engine")[0] is None


def test_her_practice_takes_up_no_game_she_did_not_begin() -> None:
    assert _taken_up({"ways_on_taken": ["Start game"]}, practising=True)[0] is None
