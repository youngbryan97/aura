"""A board of two sides of pieces, met in a window she is working in, played by search with rules she learns from it.

Her pursuit of a goal on screen reads words and presses keys and clicks labels. A board of pieces facing each other is
not met that way: it is a game whose rules she does not know, played a move at a time against someone. When the window
she is working in shows one at its start, the board is handed to core/agency/playing_pieces_by_kind.py, which learns
how the pieces move by picking them up and watching, and searches its moves. Her eyes there are the window's own
pixels and her hands are clicks at shares of the window, as everywhere else in her pursuit. A board that will not let
her pick anything up (a picture of a board on a screen that is still being set up) is handed back, and looked at again
a little later.

Nothing here knows a game or an application.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Iterable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from core.runtime.what_she_learned_still_holds import replays

from .screen_pursuit_names_for_her_kinds import names_for_her_kinds, object_names_on_the_board

if TYPE_CHECKING:
    from .retained_board_session import WindowGame

logger = logging.getLogger("Aura.ScreenPursuit.BoardOfPieces")

__all__ = ["played_a_board_of_pieces", "the_board_a_press_brought"]

#: How often the window is looked at for a board of pieces, in seconds.
LOOKED_FOR_EVERY_S = 4.0
#: How long a board that would not take a move is left before it is tried again.
LEFT_UNTIL_S = 8.0


# The live module can be replaced while a board is retained. Keep its ownership with the process.
_SUSPENDED_GAMES: dict[str, WindowGame] = globals().get("_SUSPENDED_GAMES", {})
_ACTIVE_GAMES: set[str] = globals().get("_ACTIVE_GAMES", set())
MAX_SUSPENDED_GAMES = 8
#: Which writing of each board's record a game of hers this sitting last kept (what_she_learned.which_writing): what
#: she has in hand from her games is her record only while nobody has written it since.
_KEPT_BY_HER_GAMES: dict[str, tuple[int, ...] | None] = globals().get("_KEPT_BY_HER_GAMES", {})


def _the_words_shown(seen: dict[str, Any] | None) -> tuple[str, ...]:
    """What a look read of a window, its words in order: the same words, with nothing pressed between, are the same
    screen."""
    return tuple(" ".join(str((region or {}).get("text") or "").split())
                 for region in ((seen or {}).get("layout") or []))


#: Where in each application a board has taken no move and where one has, by the words shown around it.
WHERE_BOARDS_TOOK_NO_MOVE = "where-boards-took-no-move"
#: Surfaces kept for one application, the latest last: room for every surface of an application that shows a board.
SURFACES_KEPT_AT_MOST = 40
#: How often a board among the same words is to have taken no move, and none taken one, before it is not sat down at
#: there: once may have been a screen caught as it changed; twice among the same words is the surface.
REFUSED_TO_BELIEVE = 2


def _among(words: tuple[str, ...] | list[str]) -> list[dict[str, str]]:
    return [{"text": word} for word in dict.fromkeys(words) if word]


def _what_boards_did_among(target_app: str, words: tuple[str, ...]) -> tuple[int, int]:
    """How often a board shown among words like these in ``target_app`` took no move, and how often one took moves."""
    from core.runtime.what_she_learned import recall

    from .screen_pursuit_a_way_on import _the_words_differ

    here = _among(words)
    refused = took = 0
    for surface in (recall(WHERE_BOARDS_TOOK_NO_MOVE).get(target_app.casefold().strip()) or []):
        there = _among(surface.get("words") or [])
        if here and there and not _the_words_differ(here, there):
            refused, took = refused + int(surface.get("refused", 0)), took + int(surface.get("took", 0))
    return refused, took


def _no_game_is_on_yet(target_app: str, words: tuple[str, ...], pressed: Iterable[str]) -> str:
    """The control that, by her record, leads on from a surface like this one, where the words here are ones a board has
    been shown among and taken no move; "" where they are not, or none here does, or each has been pressed already.

    Each word speaks by how often it stood round a board that took moves and round one that never did, so a surface
    she has not met in just these words is read by the words it shares with the ones she has. Judged as a whole, by
    more than two words in three alike, each new size of a window made a new surface of the same form, and a board on
    it was tried again. LIVE 20 and 21 December 2026 she clicked twelve times on the picture of a board on En
    Croissant's form before pressing "Start game", though 21 surfaces with those words on them had taken no move.
    MEASURED on the 40 surfaces kept of En Croissant, each read by the other 39: every surface of that form but one was
    told from the boards in play, and no board in play was taken for one."""
    from core.runtime.what_she_learned import recall

    from .screen_pursuit_what_a_control_led_to import transitions_known_here

    pressed = {text for done in pressed for text in str(done).split(" / ")}
    leads_on = next((label for label in transitions_known_here(target_app, words) if label not in pressed), "")
    if not leads_on:
        return ""
    kept = recall(WHERE_BOARDS_TOOK_NO_MOVE).get(target_app.casefold().strip()) or []
    never = [set(one.get("words") or []) for one in kept if not int(one.get("took", 0))]
    has = [set(one.get("words") or []) for one in kept if int(one.get("took", 0))]
    for_none = math.log((len(never) + 1) / (len(has) + 1))
    for word in dict.fromkeys(words):
        among_never, among_has = sum(word in one for one in never), sum(word in one for one in has)
        if among_never or among_has:
            for_none += math.log((among_never + 1) / (len(never) + 2)) - math.log((among_has + 1) / (len(has) + 2))
    return leads_on if for_none > 0 else ""


def _noted_what_the_board_did(target_app: str, words: tuple[str, ...], took: bool) -> None:
    """Whether a board shown among ``words`` in ``target_app`` took moves, kept with what boards among the same words
    did before."""
    from core.runtime.what_she_learned import change

    from .screen_pursuit_a_way_on import _the_words_differ

    key, here = target_app.casefold().strip(), list(dict.fromkeys(word for word in words if word))
    if not key or not here:
        return

    def counted(kept: dict[str, Any]) -> dict[str, Any]:
        surfaces = list(kept.get(key) or [])
        for at, surface in enumerate(surfaces):
            if not _the_words_differ(_among(here), _among(surface.get("words") or [])):
                count = "took" if took else "refused"
                surface = {**surface, count: int(surface.get(count, 0)) + 1}
                del surfaces[at]
                break
        else:
            surface = {"words": here, "refused": int(not took), "took": int(took)}
        kept[key] = [*surfaces, surface][-SURFACES_KEPT_AT_MOST:]
        return kept

    change(WHERE_BOARDS_TOOK_NO_MOVE, counted)


def _other_kinds_than_it_begins_with(start: dict, learned: Any) -> bool:
    """Whether a board read as two sides at their start names most of its pieces otherwise than her record's start
    names the pieces on those squares, as it stands or turned for the other side's seat. Everything she learned of a
    game is kept under the names of its kinds; read under other names, the board is not the start of the game she knows.
    LIVE 1 December 2026 every kind read one name up, and taken for the start it had her play her rook as a knight and
    keep her queen safe for her king. One piece misread among the rest is still the game she knows."""
    kept = getattr(learned, "start", None) or {}
    if not kept or not start:
        return False
    columns = 1 + max(column for _row, column in kept)

    def agreeing(turned: bool) -> int:
        return sum(1 for (row, column), (_side, kind) in start.items()
                   if (kept.get((row, columns - 1 - column) if turned else (row, column)) or (None, None))[1] == kind)

    return 2 * max(agreeing(False), agreeing(True)) < len(start)


def _kinds_met_again_under_new_looks(start: dict, learned: Any) -> dict[str, str]:
    """Each kind a board read at its start names that her record's start does not, that her rules have never seen move,
    and that stands on the very squares one kind of her record's start began on, where that kind is not read: the name
    her record keeps that kind under. What she learned of a game is kept under its kinds' names, and a look learned
    again that matched no look kept took a new name. LIVE 5 December 2026 her knight's look was learned again as a new
    kind, the start was written over under it, and how the knight moves and what it is worth stayed under the old name:
    learned again from too little, her knight was worth less than a pawn to her search, and she gave it for one."""
    kept = getattr(learned, "start", None) or {}
    if not kept or not start:
        return {}
    seen = getattr(learned, "seen", None) or {}
    columns = 1 + max(column for _row, column in kept)
    kept_kinds = {kind for _side, kind in kept.values()}
    read_kinds = {kind for _side, kind in start.values() if kind is not None}

    def where(board: dict, kind: str, turned: bool) -> frozenset:
        return frozenset((row, columns - 1 - column) if turned else (row, column)
                         for (row, column), (_side, named) in board.items() if named == kind)

    again: dict[str, str] = {}
    for new in sorted(read_kinds - kept_kinds):
        if seen.get(new):
            continue
        for turned in (False, True):
            stands = where(start, new, turned)
            was = [kind for kind in kept_kinds - read_kinds - set(again.values()) if where(kept, kind, False) == stands]
            if len(was) == 1:
                again[new] = was[0]
                break
    return again


def _kinds_drawn_another_way(start: dict, learned: Any, looks: Any) -> dict[str, str]:
    """Each kind a board read at its start names that her record's start does not, standing on some of the squares one
    kind of her record's start began on while that kind stands on the rest, and whose look is likest that kind's of all
    she keeps, as that kind's is likest it: the name of that kind, of which it is another drawing. A piece can show
    another outline in one side's colour than in the other's. LIVE 5 December 2026, after her knight's name was put back,
    the other side's knights read under a second look of the knight, a hair past the cut between alike and unlike; the
    start was written over with her knights as one kind and theirs as another, worth 131 to her search where hers were
    worth 280, and none of the 409 answers she had prepared stood at the start of a game any more."""
    from core.perception.pieces_by_their_look import _apart

    kept = getattr(learned, "start", None) or {}
    drawings = list(getattr(looks, "kinds", None) or [])
    if not kept or not start or len(drawings) < 2:
        return {}
    columns = 1 + max(column for _row, column in kept)
    kept_kinds = {kind for _side, kind in kept.values()}
    read_kinds = {kind for _side, kind in start.values() if kind is not None}

    def where(board: dict, kind: str, turned: bool) -> frozenset:
        return frozenset((row, columns - 1 - column) if turned else (row, column)
                         for (row, column), (_side, named) in board.items() if named == kind)

    def a_look(kind: str) -> int | None:
        return int(kind) if kind.isdecimal() and int(kind) < len(drawings) else None

    def likest(one: int) -> int:
        return min((_apart(drawings[one], drawings[other]), other) for other in range(len(drawings)) if other != one)[1]

    drawn: dict[str, str] = {}
    for new in sorted(read_kinds - kept_kinds):
        if a_look(new) is None:
            continue
        for turned in (False, True):
            stands = where(start, new, turned)
            was = [kind for kind in kept_kinds & read_kinds if a_look(kind) is not None
                   and stands < where(kept, kind, False) <= stands | where(start, kind, turned)]
            if len(was) == 1 and likest(int(new)) == int(was[0]) and likest(int(was[0])) == int(new):
                drawn[new] = was[0]
                break
    return drawn


def _two_sides_alike(start: dict, rows: int, columns: int) -> bool:
    """Whether the squares one side of a board stands on are the other side's, turned round: mirrored across the
    board's middle, or turned half about it. Two sides begin a game with the same pieces, set out facing each other; a
    board that is not so is one under way, or one where something that is no piece was read as one."""
    sides: dict[Any, set] = {}
    for square, (side, _kind) in start.items():
        sides.setdefault(side, set()).add(square)
    if len(sides) != 2:
        return False
    one, other = sides.values()
    return other in ({(rows - 1 - row, column) for row, column in one},
                     {(rows - 1 - row, columns - 1 - column) for row, column in one})


def _begins_with(learned: Any) -> dict:
    """What her record says this board's game begins with, where what it holds is a beginning (_two_sides_alike); {}
    where it holds none.

    LIVE 7 December 2026 her record's start was a board one move in, with the two squares a picked-up piece could go to
    read as two more pieces: 34, where the game begins with 32. Every game she began after that had fewer, was taken for
    one under way or over, and was not played."""
    kept = getattr(learned, "start", None) or {}
    if not kept or not _two_sides_alike(kept, int(getattr(learned, "rows", 0)), int(getattr(learned, "columns", 0))):
        return {}
    return kept


def _fewer_than_it_begins_with(start: dict, learned: Any) -> bool:
    """Whether a board read as two sides at their start holds fewer pieces than her record says this board's game
    begins with."""
    kept = _begins_with(learned)
    return bool(kept) and len(start) < len(kept)


def _kept_as_how_it_begins(start: dict, learned: Any) -> bool:
    """Whether a board she sits down to is kept in her record as how its game begins: where it is a beginning, or her
    record holds none. A board read one move in is played from as it stands, and her record keeps the start her
    prepared answers stand on."""
    return _two_sides_alike(start, int(learned.rows), int(learned.columns)) or not _begins_with(learned)


def _more_than_it_begins_with(start: dict, learned: Any) -> bool:
    """Whether a board read as two sides at their start holds more pieces than her record says this board's game
    begins with. A game begins with every piece it will have: more is something read as a piece that is none, such as
    the marks of where a picked-up piece may go."""
    kept = _begins_with(learned)
    return bool(kept) and len(start) > len(kept)


async def _a_game_gone_on(target_app: str, keep: dict[str, Any], kept: Mapping[str, Any], learned: Any,
                          picture: Any) -> Any:
    """Her seat at a game already gone on from how her record says it begins, where it is hers to take up
    (core/agency/sitting_down_partway.py); None where the board shows none, or it is not. Her own practice takes up
    none: a game she did not begin, on a machine nobody is at, is somebody's."""
    from core.agency.sitting_down_partway import a_board_under_way, may_take_up
    from core.perception.pieces_by_their_look import Looks

    from .screen_pursuit_a_setting import FOR_HER_PRACTICE
    from .screen_pursuit_looking import MOVES_SAID

    looks = kept.get("looks")
    if FOR_HER_PRACTICE.get() or looks is None or not _begins_with(learned):
        return None
    asked = str((MOVES_SAID.get() or {}).get("goal") or "")
    if not await asyncio.to_thread(may_take_up, asked, keep.get("ways_on_taken")):
        return None
    # Read with looks of their own: a board that is not one under way leaves hers as they were.
    lent = Looks.from_memory(kept.get("remembered_looks") or looks.as_memory())
    seat = await asyncio.to_thread(a_board_under_way, picture, lent, learned)
    if seat is None:
        return None
    logger.info("a game already under way in %r is hers to take up", target_app)
    learned.start = dict(seat.start)
    keep["board_input"] = _nothing_sent_yet()
    keep.pop("her_reading_refused", None)
    return seat


def _nothing_sent_yet() -> dict[str, Any]:
    return {"observed_board": True, "coordinate_source": "window_pixels", "input": "window_coordinate_click",
            "attempts": 0, "posted": 0, "outcome": ""}


async def _her_start_against_her_record(target_app: str, keep: dict[str, Any], kept: Mapping[str, Any], learned: Any,
                                        retained: Any, seat: Any, picture: Any, words: str) -> Any:
    """The two sides she sees, read against how her record says the game begins: read again on a fresh grid where
    they do not match it, kinds met again under new looks named as they were, and refused where they are not a game
    at its start. A start that is one is kept as how the game begins. The seat, or None."""
    from core.agency.playing_pieces_by_kind import a_start_known_again

    if retained is None and learned is not None and kept.get("looks") is not None and (
        seat is None or _fewer_than_it_begins_with(seat.start, learned) or
        _more_than_it_begins_with(seat.start, learned) or _other_kinds_than_it_begins_with(seat.start, learned)
    ):
        from core.perception.pieces_by_their_look import Looks

        remembered = Looks.from_memory(kept_looks) if (kept_looks := kept.get("remembered_looks")) else kept["looks"]
        fresh = await asyncio.to_thread(a_start_known_again, picture, remembered, learned)
        if fresh is not None:
            logger.info("%r opening matches the retained kinds on a refreshed grid at %s", target_app, fresh.lattice)
            seat = fresh
    if seat is None:
        return None
    keep["board_input"] = _nothing_sent_yet()
    if retained is None and learned is not None and kept.get("looks") is not None:
        for new, was in _kinds_met_again_under_new_looks(seat.start, learned).items():
            seat.looks.is_the_kind(int(new), int(was))
            seat.start = {square: (side, was if kind == new else kind) for square, (side, kind) in seat.start.items()}
            logger.warning("in %r a look read as a new kind %s stands where kind %s began, and is read as %s",
                           target_app, new, was, was)
        for drawn, kind in _kinds_drawn_another_way(seat.start, learned, seat.looks).items():
            seat.looks.also_drawn_as(int(drawn), int(kind))
            seat.start = {square: (side, kind if named == drawn else named) for square, (side, named) in seat.start.items()}
            logger.warning("in %r a look read as kind %s stands on some of the squares kind %s began on, and is another "
                           "drawing of it", target_app, drawn, kind)
    if retained is None and _fewer_than_it_begins_with(seat.start, learned):
        # A game begins with every piece it will have and loses them as it goes: a board of two sides with fewer is a
        # game under way or over. LIVE 25 November 2026 a finished game's board, its sides still apart, was taken for
        # one at its start; read as one, it taught her a look of a glow round a piece, and became her record's start.
        logger.info("two sides in %r with fewer pieces than its game begins with: a game under way or over",
                    target_app)
        return None
    if retained is None and _more_than_it_begins_with(seat.start, learned):
        logger.info("two sides in %r with more pieces than its game begins with: something read as a piece is none",
                    target_app)
        return None
    if retained is None and kept.get("looks") is not None and _other_kinds_than_it_begins_with(seat.start, learned):
        # Not taken for the board's start, where it would be kept as the start of what she knows of the game. Where her
        # record keeps no looks, the names it holds were never read from this board, and there is nothing to hold a
        # reading to.
        logger.warning("two sides in %r read under other names than the game she knows begins with: not played as it",
                       target_app)
        keep["board_would_not_take"] = True
        keep["board_refused_with_words"] = words
        keep["board_kinds_unresolved"] = True
        # What stopped her is her own reading, and the account of the run says so (screen_pursuit_steps).
        keep["her_reading_refused"] = ("she saw a board of two sides at their start, but read its pieces under other "
                                       "names than the game she knows begins with, and did not play it as that game")
        return None
    keep.pop("her_reading_refused", None)
    if retained is None and learned is not None and _kept_as_how_it_begins(seat.start, learned):
        learned.start = dict(seat.start)
    return seat


async def the_board_a_press_brought(target_app: str, ends_at: float, keep: dict[str, Any], fresh: dict[str, Any], *,
                                    finishes_at: float = 0.0) -> dict[str, Any] | None:
    """The board a press of hers may have brought, played from the look just taken of what it changed; None where
    there is none to play, or something is laid over it.

    It is looked for at once, not after the wait a board that would not take a move was left for. LIVE 20 November 2026
    she pressed "Start game", and in the eight seconds the setup's board was left for she pressed the up arrow at the
    game twice. LIVE 21 December 2026 the look taken after that press was set aside, and the window was read again from
    the beginning before she sat down: ten seconds went by with the game on the screen."""
    for left in ("board_left_until", "board_looked_for_at", "board_refused_with_words"):
        keep.pop(left, None)
    if fresh.get("laid_over"):
        return None
    return await played_a_board_of_pieces(target_app, ends_at, keep, fresh, finishes_at=finishes_at)


async def played_a_board_of_pieces(target_app: str, ends_at: float, keep: dict[str, Any],
                                   seen: dict[str, Any] | None = None, *, resume: bool = False,
                                   finishes_at: float = 0.0,
                                   resume_window: tuple[int, int] | None = None) -> dict[str, Any] | None:
    """Where ``target_app``'s window shows two sides of pieces at their start, play the game and say what came of it;
    None where it shows none, or it was looked at a moment ago.

    No game is begun at or after ``ends_at``; one begun before it is played until ``finishes_at``, when that is later.
    """
    from core.agency.playing_pieces_by_kind import (
        BoardSession,
        a_board_of_two_sides_at_its_start,
        play_pieces_by_kind,
    )
    from core.agency.sitting_down_partway import how_it_last_began, who_opens
    from core.agency.where_her_results_vary import the_strength_in
    from core.capabilities import window_server
    from core.capabilities.host_automation import get_host_automation
    from core.perception.what_the_pixels_show import _the_pixels_of
    from core.runtime.errors import record_degradation
    from core.runtime.process_identity import capture_identity
    from core.runtime.watched_goal import a_stretch_of_play_took, time_for_a_game

    from . import retained_board_session as checkpoints
    from .screen_pursuit import _tell
    from .screen_pursuit_a_setting import only_filled_in_since
    from .screen_pursuit_bearings import a_finished_board_is_showing
    from .screen_pursuit_on_a_page import on_her_page
    from .screen_pursuit_surface import click_normalized

    now = time.monotonic()
    if not target_app or now >= ends_at or now < float(keep.get("board_left_until", 0.0)):
        return None
    game_ends_at = max(ends_at, finishes_at)
    if seen is not None and not seen.get("window_number"):
        # Only behind a look at a window: a reading given any other way is all there is to see, and the desktop is not
        # looked at behind it (a test's reading named an application that was really running).
        return None
    if on_her_page() is not None:
        # Her own page is played by her page's own player (core/skills/screen_pursuit_as_it_happens.py), which has a
        # board of its own to hand over to; the desktop is not touched for it.
        return None
    if now - float(keep.get("board_looked_for_at", -1e9)) < LOOKED_FOR_EVERY_S:
        return None
    words = _the_words_shown(seen)
    if keep.get("board_would_not_take") and words and (
            words == keep.get("board_refused_with_words") or only_filled_in_since(keep)):
        # The board would not take a move, and nothing has been pressed or has changed on the screen since: it will
        # not now. Sitting down at it again cost twenty seconds a time: LIVE 26 November 2026 she tried a finished
        # game's board four times in two minutes before pressing "New Game". A number filled in beside it, or the form
        # scrolled to find where, changes the words and not whose board it is: LIVE 13 December 2026 she set "Depth"
        # on the form that sets up a game, sat down at the form's own picture of a board, and spent 17 s on it.
        return None
    if words:
        refused, took = await asyncio.to_thread(_what_boards_did_among, target_app, words)
        if refused >= REFUSED_TO_BELIEVE and not took:
            # Among these words a board has taken no move each time she sat down at it: a picture of a board, as a
            # form that sets up a game shows one. The way on is looked for instead. LIVE 5 December 2026 she spent
            # thirty seconds on En Croissant's setup board before every game, before pressing "Start game".
            logger.info("a board among these words in %r has taken no move %d time(s) and never taken one: the way "
                        "on is looked for instead", target_app, refused)
            keep["board_would_not_take"] = True
            keep["board_refused_with_words"] = words
            return None
        if not resume and (leads_on := await asyncio.to_thread(
                _no_game_is_on_yet, target_app, words,
                [*keep.get("ways_on_taken", []), *keep.get("ways_on_answered", [])])):
            logger.info("the board in %r stands among words no board has taken a move among, and %r leads on from "
                        "them: that comes first", target_app, leads_on)
            # The controls round it are the way on (screen_pursuit.nothing_has_answered). Once this one is pressed the
            # board is met afresh, whatever came of the press.
            keep["board_would_not_take"] = True
            return None
    if seen is not None and a_finished_board_is_showing(seen):
        # The result belongs to the board that was already open. A fresh
        # pursuit must reach the setup controls before it can take a seat.
        keep["board_would_not_take"] = True
        keep["board_refused_with_words"] = words
        return None
    keep["board_looked_for_at"] = now
    keep.pop("board_kinds_unresolved", None)
    window = await asyncio.to_thread(window_server.window_of, target_app)
    if window is None:
        return None
    owner = (window.pid, window.number)
    if resume_window is not None and owner != resume_window:
        return None
    app_key = window.owner.casefold()
    if app_key in _ACTIVE_GAMES:
        return {"ended": "the board already has an active session", "moves": 0, "theirs": 0}
    identity = await asyncio.to_thread(capture_identity, window)
    process_started = identity.create_time if identity is not None else None
    # A game of hers still under way in this window is carried on, whoever asks for a game here and however they put it
    # (core/skills/a_game_of_hers_under_way.py): the game on the board is hers until it ends. LIVE 14 December 2026 a level game against Stockfish
    # at full strength was given up 28 moves in, the board still showing it; asked to continue it, she looked for a
    # board at its start, found none, and stopped.
    retained = _SUSPENDED_GAMES.get(app_key)
    if retained is not None and (
        process_started is None or retained.owner != owner or retained.process_started != process_started
    ):
        retained = None
    if retained is None and process_started is not None:
        retained = await asyncio.to_thread(checkpoints.load, app_key, owner, process_started)
    from .screen_pursuit_a_setting import FOR_HER_PRACTICE

    taken_up = False
    if not resume:
        from .a_game_of_hers_under_way import taken_up as _taken_up

        under_way = _taken_up(retained, owner, bool(FOR_HER_PRACTICE.get()), target_app)
        retained, resume, taken_up = (retained, True, True) if under_way else (None, False, False)
    if retained is not None and not isinstance(retained.session, BoardSession):
        previous = retained.session
        retained.session = BoardSession(game=previous.game, rehearsal=previous.rehearsal,
                                        before_input=previous.before_input, confirmed_move=previous.confirmed_move,
                                        pending=getattr(previous, "pending", None),
                                        undertaking=getattr(previous, "undertaking", {}))
    if resume and (retained is None or retained.owner != owner
                   or not (retained.session.in_progress or retained.session.pending is not None)):
        return None
    picture = await _the_pixels_of(window)
    if picture is None:
        return None
    from core.runtime.what_she_learned import which_writing

    written = await asyncio.to_thread(which_writing, _her_record(target_app))
    kept = await asyncio.to_thread(_what_she_kept, target_app)
    if written != _KEPT_BY_HER_GAMES.get(_her_record(target_app)):
        _carry_on_from_her_record(keep, kept, retained)
    learned = keep.get("pieces_learned") or kept.get("rules")
    seat = retained.seat if retained is not None else await _a_game_gone_on(target_app, keep, kept, learned, picture)
    if retained is not None or seat is None:
        if retained is None:
            seat = await asyncio.to_thread(a_board_of_two_sides_at_its_start, picture, kept.get("looks"))
        last = how_it_last_began(learned)
        seat = await _her_start_against_her_record(target_app, keep, kept, learned, retained, seat, picture, words)
        if seat is None:
            return None
        if retained is None:
            seat.opens = who_opens(seat.start, last)
    input_record = keep["board_input"]
    named = _names_come_by(learned)
    if retained is None and seat.gone_on is None and not named.keys() >= {kind for _, kind in seat.start.values()}:
        try:
            seat.opening_labels = await asyncio.wait_for(
                asyncio.to_thread(object_names_on_the_board, window, seat, picture), 1.0,
            )
        except (AttributeError, ImportError, OSError, RuntimeError, TimeoutError, TypeError, ValueError) as exc:
            logger.debug("the board did not supply accessible piece names: %s", type(exc).__name__)
    # The rehearsal she has in hand from a game this sitting, or the one kept with her record, whichever has run more
    # rounds: practice between games (core/agency/practising_between_games.py) keeps its rounds with the record.
    in_hand, recorded = keep.get("pieces_rehearsal"), kept.get("rehearsal")
    rehearsal = max((r for r in (in_hand, recorded) if r is not None), key=lambda r: r.rounds, default=None)
    playing = retained or checkpoints.WindowGame(owner, seat, BoardSession(), process_started=process_started)

    async def save(held: WindowGame | None) -> None:
        if process_started is not None:
            try:
                await checkpoints.save(app_key, owner, process_started, held)
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                record_degradation("retained_board_session", exc, severity="warning",
                                   action=f"could not keep the board session for {app_key}")

    # A game of her own practice is played while nobody is at the machine: Bryan's standing yes to it is for while nobody
    # is there (core/executive/her_own_passes.py). Someone who touches it has the screen while they use it, and she goes
    # on once they have finished with it (core/cognition/when_someone_has_finished_with_it.py). Work somebody asked for
    # is not waited out: the game is left to it.
    from core.cognition.when_someone_has_finished_with_it import READS_EVERY_S, TheirUse

    from .screen_pursuit_a_setting import FOR_HER_PRACTICE

    _what_it_was_begun_for(playing, retained, keep, target_app, app_key)
    # A game of her practice on a board with no clock is kept at the end of her time to go on from in her next practice
    # game, at the pace it was begun at; on a clock, the game's own time runs on without her, and it is put away.
    goes_on_after = bool(FOR_HER_PRACTICE.get())

    still_hers = None
    screen_back = None
    their_use = None
    if FOR_HER_PRACTICE.get():
        from core.runtime.work_somebody_asked_for import under_way
        from core.state.stopping_and_starting_again import WhyItStopped, interrupt, resume

        waits_for_them = f"her game in {target_app}"
        sat_down = [time.monotonic()]
        their_use = TheirUse()

        def still_hers() -> bool:
            return (window_server.seconds_since_someone_touched_it() >= time.monotonic() - sat_down[0]
                    and not under_way())

        async def screen_back() -> bool:
            if under_way():
                return False
            logger.info("someone is using the machine; her game in %r waits for them to finish", target_app)
            # Stopped for them, where going on is looked for: what a turn of theirs saying go on is about.
            interruption = await asyncio.to_thread(
                interrupt, waits_for_them, WhyItStopped.SOMEONE_CAME,
                was_about_to={"kind": "retained_board", "target_app": target_app, "window": list(owner)},
            )
            back = await their_use.finished(window_server.seconds_since_someone_touched_it, until=game_ends_at,
                                            given_up=under_way)
            if back:
                _, claimed = await asyncio.to_thread(resume, waits_for_them, expected=interruption)
                if claimed is None:
                    return False
                sat_down[0] = time.monotonic()
                logger.info("the machine has been quiet for longer than any pause in its use (%.1f s); her game in %r"
                            " goes on", their_use.longest_pause_s, target_app)
            return back

    # How long a person who takes the machine during a game somebody asked for has used it, kept for the game.
    asked_use = TheirUse()

    async def wait_for_the_person() -> bool:
        from core.runtime.a_word_in import the_work_here

        work = the_work_here()
        return await asked_use.finished(
            window_server.seconds_since_someone_touched_it, until=game_ends_at,
            given_up=(lambda: work.stopped) if work is not None else None,
        )

    async def look() -> Any:
        current = await asyncio.to_thread(window_server.window_of, target_app)
        return None if current is None or (current.pid, current.number) != owner else await _the_pixels_of(current)

    async def click(x: float, y: float) -> bool:
        # Her press waits while someone uses the machine, so it never lands in their work (screen_back, above).
        input_record["attempts"] += 1
        if still_hers is not None and not still_hers() and not (screen_back is not None and await screen_back()):
            input_record["last_blocker"] = "The person was using the desktop."
            return False
        if (still_hers is None
                and window_server.seconds_since_someone_touched_it() < max(READS_EVERY_S, asked_use.longest_pause_s)
                and not await wait_for_the_person()):
            input_record["last_blocker"] = "The person was using the desktop."
            return False
        current = await asyncio.to_thread(window_server.window_of, target_app)
        if current is None or (current.pid, current.number) != owner:
            input_record["last_blocker"] = "The observed window could no longer be identified."
            logger.info("the game's window in %r is %s, not the one she sat down at", target_app,
                        "not to be found" if current is None else "another")
            return False
        refusal = await get_host_automation()._ensure_input_target(target_app, "click_at")
        if refusal is not None and still_hers is None:
            # A game somebody asked for whose window another application holds: a person has the machine. She waits
            # for them to finish with it, as her own practice does, and brings the game forward once more.
            logger.info("could not bring the game window in %r forward (%s); she waits for whoever has the machine",
                        target_app, refusal.error)
            if await wait_for_the_person():
                refusal = await get_host_automation()._ensure_input_target(target_app, "click_at")
        if refusal is not None:
            input_record["last_blocker"] = "The observed window could not receive focused input."
            logger.info("could not restore the game window's input focus in %r: %s", target_app, refusal.error)
            return False
        focused = await asyncio.to_thread(window_server.window_of, target_app)
        if focused is None or (focused.pid, focused.number) != owner or focused.bounds[2:] != current.bounds[2:]:
            input_record["last_blocker"] = "The window identity or extent changed while bringing it forward."
            logger.info("the game's window in %r changed as it was brought forward", target_app)
            return False
        pressed = await click_normalized(x, y, expect_app=target_app, bounds=list(focused.bounds))
        input_record["posted"] += int(pressed)
        input_record["last_blocker"] = "" if pressed else "The coordinate press was not posted."
        if pressed:
            (their_use or asked_use).acted()
        if not pressed:
            logger.info("a press on the game's window in %r was not made", target_app)
        return pressed

    async def clock() -> float | None:
        return await _her_clock(target_app)

    def tell(line: str) -> None:
        # What happens in the game, as it happens: each move is news, not a remark to be paced.
        _tell(line, news=True)

    # What each turn of the game is to her, and what she says of it when saying is worth more than quiet
    # (core/together/as_it_goes.py). Her own practice has nobody to say it to; asked to think out loud as she plays, a
    # remark is what was asked for, as it is while she watches something with somebody.
    from core.intent.asks_for_remarks import asks_for_remarks
    from core.together.as_it_goes import AsItGoes, ATurnOfIt, composed_after

    from .screen_pursuit_looking import MOVES_SAID
    from .watching_together import INVITED_REMARKS

    asked = str((MOVES_SAID.get() or {}).get("goal") or "")
    if not hasattr(playing, "turn_weights"):
        playing.turn_weights = []
    # What each turn was is what came back from her call to pursue what was asked, as her call would have it
    # (core/skills/computer_use.py, "pursue_on_screen").
    her_call = ("computer_use", {"action": "pursue_on_screen", "target": {"goal": asked}})
    going = AsItGoes(f"playing a game in {target_app}", watched=not FOR_HER_PRACTICE.get(),
                     invited=INVITED_REMARKS if asks_for_remarks(asked) else 0, weights=playing.turn_weights,
                     compose=composed_after(her_call))
    other = f"the other side in {target_app}"

    reading: asyncio.Task[None] | None = None

    async def read_as_it_goes() -> None:
        at = time.monotonic()
        try:
            playing.words.read((await the_words_in(target_app)).split(" / "), began=at, ended=time.monotonic())
        except (OSError, RuntimeError, ValueError, TypeError) as why:
            logger.info("the window was not read as the game went on (%s)", why)

    def goes(**turn: Any) -> None:
        nonlocal reading
        going.took(ATurnOfIt(doing=going.doing, other=other, shown_at_the_start=playing.opening_words[:WORDS_KEPT],
                             **turn))
        # Another turn of hers: the game has gone on since the window was last read.
        if "ended" not in turn and (reading is None or reading.done()):
            playing.words.went_on()
            if time.monotonic() >= playing.words.again_at:
                reading = asyncio.get_running_loop().create_task(read_as_it_goes())

    def borrow(start: dict, first_is_hers: bool) -> Any:
        return _borrowed_from_a_board_like_it(target_app, start, seat.rows, seat.columns, first_is_hers)

    # What the window says of the game as it begins (who plays, how strong, on what clock), kept with her record of
    # it: what she played against is part of what the game was. Read beside her first moves, not before them.
    async def read_beginning() -> str:
        if retained is not None:
            return retained.opening_words
        try:
            playing.opening_words = await the_words_in(target_app)
            return playing.opening_words
        except (OSError, RuntimeError, ValueError, TypeError) as why:
            logger.info("the window was not read as the game began (%s)", why)
            return ""

    if app_key in _ACTIVE_GAMES:
        return {"ended": "the board already has an active session", "moves": 0, "theirs": 0}
    _ACTIVE_GAMES.add(app_key)
    moves_before_resume = retained.session.game.made if retained is not None else 0
    began = asyncio.create_task(read_beginning())
    visual_names = None
    if retained is None and seat.gone_on is None and not FOR_HER_PRACTICE.get():
        from core.runtime.proof_policy import proof_run_active

        if not proof_run_active():
            known = set(named) | {seat.start[square][1] for square in seat.opening_labels}
            visual_names = asyncio.create_task(names_for_her_kinds(target_app, seat, picture, known, learned))

    async def read_end(by_rules: str = "", first_is_hers: bool = True, *,
                       since_she_left: bool = False) -> tuple[str, str]:
        went = playing.words.before_she_left() if since_she_left else playing.words.as_it_went
        if went is None:
            return "", ""
        return await what_the_window_says_of_the_end(target_app, before=await began, as_it_went=went,
                                                     by_rules=by_rules, first_is_hers=first_is_hers)

    from core.agency.thinking_before_it_comes import Prepared
    from core.runtime.a_word_in import the_work_here

    prepared = kept.get("prepared") or Prepared()
    asked_for = the_work_here()
    prepared.put_down = lambda: _keep_worked_out(target_app, prepared)
    came: dict[str, Any] = {}
    stopped = False
    try:
        playing.session.checkpoint = lambda: save(playing)
        if retained is None:
            # This is a freshly admitted board. A previous game on the same window no longer owns it.
            await save(None)
        stretch_began = time.monotonic()
        if asked_for is not None:
            asked_for.ends_where_it_is = True
        came = await play_pieces_by_kind(seat, look, click, seconds=max(0.0, game_ends_at - time.monotonic()), say=tell,
                                         learned=learned, rehearsal=rehearsal, clock=clock, borrow=borrow,
                                         went_wrong=keep.get("pieces_went_wrong") or kept.get("went_wrong"),
                                         they_answered=keep.get("pieces_they_answered") or kept.get("they_answered"),
                                         prepared=prepared, held=keep.get("pieces_held") or kept.get("held"),
                                         endings=kept.get("endings"), read_end=read_end, session=playing.session,
                                         still_hers=still_hers, screen_back=screen_back, goes=goes,
                                         # A game is paced by its own time, not by the end it may run to.
                                         paced_s=time_for_a_game(), goes_on_after=goes_on_after,
                                         against=the_strength_in(keep.get("settings_set"), keep.get("settings_shown")),
                                         practising=bool(FOR_HER_PRACTICE.get()),
                                         proof_record=_her_record(target_app))
        moved = int(came.get("moves") or 0) - moves_before_resume
        await asyncio.to_thread(a_stretch_of_play_took, time.monotonic() - stretch_began, moved)
        if came.get("ended") == "resume unavailable":
            # Taken up unasked, a game the board no longer shows is let go, and the next look finds the one it shows.
            return None if taken_up else came
        if goes_on_after and came.get("ended") == "out of time" and not came.get("on_a_clock"):
            came["on_a_clock"] = await _a_clock_after_all(clock)
        if retained is not None:
            came["moves_before_resume"] = moves_before_resume
        came["the_window_when_it_began"] = (await began)[:WORDS_KEPT]
    except asyncio.CancelledError:
        stopped = True
        raise
    finally:
        if asked_for is not None:
            asked_for.ends_where_it_is = False
        began.cancel()
        if reading is not None and not reading.done():
            reading.cancel()
        if visual_names is not None and not visual_names.done():
            visual_names.cancel()
        playing.session.checkpoint = None
        try:
            going.ends()
            if (came.get("ended") in (*GAME_OVER, "not answered") or _put_away(came)
                    or (taken_up and came.get("ended") == "resume unavailable")):
                _SUSPENDED_GAMES.pop(app_key, None)
                await save(None)
            elif playing.session.in_progress or playing.session.pending is not None:
                _SUSPENDED_GAMES.pop(app_key, None)
                # Whether this stretch of it moved it on: a game of her practice gone on with is the game it was,
                # counted once against what lets her play it, only while each stretch of it plays some of it
                # (core/executive/her_own_passes.py, a_practice_game_counted_already).
                playing.kept_for["moved_on"] = playing.session.game.made > moves_before_resume
                _SUSPENDED_GAMES[app_key] = playing
                if len(_SUSPENDED_GAMES) > MAX_SUSPENDED_GAMES:
                    del _SUSPENDED_GAMES[next(iter(_SUSPENDED_GAMES))]
                if came.get("ended") != "resume unavailable":
                    if came:
                        # She leaves it as it stands: what its window shows then is what it is held against when she
                        # is back, to see what came of it meanwhile.
                        await read_as_it_goes()
                    await save(playing)
                if stopped and await _kept_of_a_stopped_game(target_app, seat.looks, playing.session, prepared):
                    _SUSPENDED_GAMES.pop(app_key, None)
                    await save(None)
        finally:
            _ACTIVE_GAMES.discard(app_key)
    input_record["outcome"] = came.get("ended", "")
    learned_now, rehearsal_now = came.pop("learned", None), came.pop("rehearsal", None)
    went_wrong_now = came.pop("went_wrong", None)
    if went_wrong_now is not None:
        keep["pieces_went_wrong"] = went_wrong_now
    they_answered_now = came.pop("they_answered", None)
    if they_answered_now is not None:
        keep["pieces_they_answered"] = they_answered_now
    held_now = came.pop("held", None)
    if held_now is not None:
        keep["pieces_held"] = held_now
    # Endings worked out on the other side's time go into her record with those she had.
    finished = came.pop("endings_finished", None)
    endings_now = {**(kept.get("endings") or {}), **finished} if finished else None
    # The final position and move are too long for the log.
    came.pop("final", None)
    came.pop("last_move", None)
    earlier = came.pop("positions", None)
    # What the pursuit set before the game began, for whoever asked for it at that setting; and what the game was
    # played at, as the form it began from showed it where nothing here set it.
    if keep.get("settings_set"):
        came["settings_set"] = dict(keep["settings_set"])
    played_at = {**(keep.get("settings_shown") or {}), **(keep.get("settings_set") or {})}
    if played_at:
        came["settings_played_at"] = played_at
    if rehearsal_now is not None and not FOR_HER_PRACTICE.get():
        trial = _counted_where_her_results_vary(rehearsal_now, came.get("ended"), played_at)
        if trial:
            came["the keep on trial"] = trial
    logger.info("a board of pieces played: %s", came)
    if learned_now is not None:
        keep["pieces_learned"] = learned_now
        # However it ended, the game went on from every position before its last: what a draw is read against.
        learned_now.went_on_from(earlier or [])
    if rehearsal_now is not None:
        keep["pieces_rehearsal"] = rehearsal_now
    # Off the loop: what she gathered beside the record runs to megabytes.
    put_back = await asyncio.to_thread(_keep_what_she_learned, target_app, seat.looks, learned_now, rehearsal_now,
                                       went_wrong_now, they_answered_now, held_now, endings_now, prepared)
    _KEPT_BY_HER_GAMES[_her_record(target_app)] = await asyncio.to_thread(which_writing, _her_record(target_app))
    if put_back:
        # Her record went back as it last held: what this game left her in hand goes with it, and the next game here
        # begins from the record.
        for name in ("pieces_learned", "pieces_rehearsal", "pieces_went_wrong", "pieces_they_answered", "pieces_held"):
            keep.pop(name, None)
        _SUSPENDED_GAMES.pop(app_key, None)
        came["her_record_put_back"] = True
    if came.get("theirs") or (came.get("moves") and came.get("ended") != "not answered"):
        # What the goal asked has begun: the settings set for it are told what they came to. A move of hers nobody
        # answered was made on a board no game was begun on (an analysis board takes one). LIVE 7 December 2026 her d4
        # on En Croissant's analysis board went unanswered, and the steps she had followed there, a getting-started
        # page's for installing it, were kept as how a game against the other player is begun.
        from .screen_pursuit_a_setting import what_was_asked_began

        what_was_asked_began(keep)
    shown = _the_words_shown(seen)
    if shown and (came.get("ended") == "not taking moves" or came.get("moves") or came.get("theirs")):
        took = bool(came.get("moves") or came.get("theirs"))
        await asyncio.to_thread(_noted_what_the_board_did, target_app, shown, took)
    if came.get("ended") in ("not taking moves", "not answered"):
        keep["board_left_until"] = time.monotonic() + LEFT_UNTIL_S
        # Until the board takes a move, it has not answered her (screen_pursuit.nothing_has_answered).
        keep["board_would_not_take"] = True
        keep["board_refused_with_words"] = _the_words_shown(seen)
        return None
    keep.pop("board_would_not_take", None)
    keep.pop("board_refused_with_words", None)
    # A game of her practice that her time ran out on is put away as a finished one is: nobody asked for it, and left
    # open it is what the next practice game finds. LIVE 29 November 2026 a practice game left half played at 13:31
    # was still open at 17:34, its board showing where it began, and the next practice game spent its 14 minutes
    # finding no move on it and no way on to another.
    put_away = _put_away(came)
    if put_away:
        _SUSPENDED_GAMES.pop(app_key, None)
    elif came.get("ended") not in GAME_OVER and playing.session.in_progress and not came.get("her_record_put_back"):
        came["resume_target"] = target_app
    finished_game = came.get("ended") in GAME_OVER
    if FOR_HER_PRACTICE.get() and (finished_game or put_away):
        # Closing belongs to the setup and cleanup of her own practice. A requested game leaves the board available.
        from core.capabilities.host_automation import get_host_automation

        receipt = await get_host_automation().close_app(target_app)
        came["closed"] = bool(getattr(receipt, "success", False))
    if finished_game:
        if not FOR_HER_PRACTICE.get() and came.get("read_from_the_window"):
            appraisal = await going.ending_appraisal(came["ended"])
            if appraisal:
                came["ending_appraisal"] = appraisal
        _tell(f"That's the game. I've closed {target_app}." if came.get("closed") else "That's the game.", news=True)
    return came


def _names_come_by(learned: Any) -> dict[str, str]:
    """The names in her record that the window gave or her eyes agreed on. One kept before she said how it came is read
    again."""
    return {kind: name for kind, name in getattr(learned, "names", {}).items()
            if getattr(learned, "named_by", {}).get(kind)}


def _what_it_was_begun_for(playing: Any, retained: Any, keep: dict[str, Any], target_app: str, app_key: str) -> None:
    """What the game was begun for goes with it, so a game of her practice kept at the end of her time is gone on with in
    her next, and what it comes to counts at the setting it was begun at."""
    from .screen_pursuit_a_setting import FOR_HER_PRACTICE

    if retained is None:
        playing.kept_for = {"target_app": target_app, "app_key": app_key, "practice": bool(FOR_HER_PRACTICE.get()),
                            "settings_set": dict(keep.get("settings_set") or {})}
        # And what the form it began from showed, where nothing of hers set it: the board has no form to read it off.
        if keep.get("settings_shown"):
            playing.kept_for["settings_shown"] = dict(keep["settings_shown"])
        return
    for which in ("settings_set", "settings_shown"):
        if retained.kept_for.get(which) and not keep.get(which):
            keep[which] = dict(retained.kept_for[which])


async def _a_clock_after_all(clock: Any) -> bool:
    """Whether the board shows a clock. Her count of one is kept only once she has read it, which a turn early in a game
    may not have: the board is looked at for one before a game is kept as if it had none."""
    try:
        return await clock() is not None
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("the board was not looked at for a clock as her time ended (%s)", exc)
        return False


def _put_away(came: dict[str, Any]) -> bool:
    """Whether a game of her practice that her time ran out on is put away: where the board showed a clock, which runs
    on without her. With none, it is kept to go on from in her next practice game (``a_practice_game_kept``)."""
    from .screen_pursuit_a_setting import FOR_HER_PRACTICE

    return bool(FOR_HER_PRACTICE.get() and came.get("ended") == "out of time" and came.get("on_a_clock", True))


def a_practice_game_kept(target_app: str) -> dict[str, Any] | None:
    """What the game of her practice kept in ``target_app`` was begun for, where one is kept there and its window is
    still open; None otherwise. A kept game whose window has gone is let go here, so her next practice game begins
    afresh. Blocks; run it in a thread."""
    from core.capabilities import window_server

    kept = _the_practice_game_kept_in(target_app)
    if kept is None:
        return None
    app_key, owner, kept_for = kept
    window = window_server.window_of(target_app)
    if window is not None and (window.pid, window.number) == owner:
        return dict(kept_for)
    logger.info("the practice game kept in %r is let go: the window it was played in is gone", target_app)
    let_a_practice_game_go(target_app, app_key)
    return None


def what_a_practice_game_kept_was_begun_for(target_app: str) -> dict[str, Any] | None:
    """What the game of her practice kept in ``target_app`` was begun for, as a_practice_game_kept gives it, but read
    without its window and without letting anything go: for a check that must change nothing. Blocks."""
    kept = _the_practice_game_kept_in(target_app)
    return None if kept is None else dict(kept[2])


def _the_practice_game_kept_in(target_app: str) -> tuple[str, tuple[int, int], dict[str, Any]] | None:
    from . import retained_board_session as checkpoints

    for app_key, playing in list(_SUSPENDED_GAMES.items()):
        if playing.kept_for.get("practice") and playing.kept_for.get("target_app") == target_app:
            return app_key, playing.owner, playing.kept_for
    # Kept in hand until she was started again; written under the name of the window it was played in.
    written = checkpoints.kept_for(target_app.casefold())
    if written is not None and written[1].get("practice") and written[1].get("target_app") == target_app:
        return target_app.casefold(), written[0], written[1]
    return None


def let_a_practice_game_go(target_app: str, app_key: str = "") -> None:
    """The game of her practice kept in ``target_app`` let go, in hand and as written. Blocks; run it in a thread."""
    from . import retained_board_session as checkpoints

    for key, playing in list(_SUSPENDED_GAMES.items()):
        if playing.kept_for.get("practice") and playing.kept_for.get("target_app") == target_app:
            _SUSPENDED_GAMES.pop(key, None)
            app_key = app_key or key
    try:
        checkpoints.let_go(app_key or target_app.casefold())
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        from core.runtime.errors import record_degradation

        record_degradation("retained_board_session", exc, severity="warning",
                           action=f"could not let go of the practice game kept in {target_app}")


def _counted_where_her_results_vary(rehearsal: Any, ended: Any, played_at: dict[str, str]) -> str | None:
    """A game somebody asked for, against the other player at a strength read off the form it began from, counted
    where her results vary as a game of her practice is (core/agency/where_her_results_vary.py): a game against it is
    as much a game against it whoever asked for it. What a keep on trial at that strength says of it, if anything.

    LIVE 29 November 2026 she won a game at one setting and lost two at full strength, all asked for by Bryan, and the
    record that judges what her practice keeps had no game in it.
    """
    from core.agency.where_her_results_vary import POINTS, came_from_a_game, the_strength_in

    points, setting = POINTS.get(str(ended or "")), the_strength_in(played_at)
    if points is None or setting is None:
        return None
    said = came_from_a_game(rehearsal, setting, points)
    logger.info("a game asked for, at %s of the other player's strength: %s%s", setting, points,
                f"; the keep on trial: {said}" if said else "")
    return said


#: Characters of a window's words kept with her record of a game: a panel of names, ratings and a clock.
WORDS_KEPT = 600


async def the_words_in(target_app: str) -> str:
    """The words a window shows, each run of them as read, joined: what a person reads in it at a glance."""
    from .screen_pursuit_a_way_on import _its_own_pixels_read

    reading = await _its_own_pixels_read(target_app)
    return " / ".join(" ".join(str(region.get("text") or "").split())
                      for region in (reading or {}).get("layout") or [] if str(region.get("text") or "").strip())


async def what_the_window_says_of_the_end(target_app: str, *, before: str = "", as_it_went: Iterable[str] = (),
                                          by_rules: str = "", first_is_hers: bool = True) -> tuple[str, str]:
    """How a game ended, as the words newly shown in its window say it: "won", "lost", "drawn", or "" where they do
    not say; with the words that say it. New are those shown neither ``before``, as it began, nor ``as_it_went`` on
    (the_words_shown_while_a_game_goes_on.py). Which words say what is learned from the games whose ending her own rules
    settled (core/skills/screen_pursuit_what_a_window_says_at_an_end.py): ``by_rules`` is that ending where her rules
    settled this one ("won:" and the side, "drawn:" and why), and the words newly shown are kept with it. Her model
    is not asked who won."""
    from core.agency.pieces_by_their_kind import FIRST

    from .screen_pursuit_what_a_window_says_at_an_end import by_side, for_her, noted, said

    try:
        words = await the_words_in(target_app)
    except (OSError, RuntimeError, ValueError, TypeError) as why:
        logger.info("the window was not read for how the game ended (%s)", why)
        return "", ""
    initial = {span.casefold() for span in (*before.split(" / "), *as_it_went)}
    new = list(dict.fromkeys(span for span in words.split(" / ") if span and span.casefold() not in initial))
    if not new:
        return "", ""
    settled = ("won" if int(by_rules.split(":", 1)[1]) == FIRST else "lost") if by_rules.startswith("won:") else (
        "drawn" if by_rules.startswith("drawn") else "")
    def read_and_keep() -> tuple[str, str]:
        end, run = said(target_app, new, named=before.split(" / "))
        independently_read = by_side(settled, first_is_hers)
        if independently_read and (not end or end == independently_read):
            noted(target_app, new, independently_read)
        return end, run

    end, run = await asyncio.to_thread(read_and_keep)
    result = for_her(end, first_is_hers)
    return (result, run) if result else ("", "")


#: How a game handed over can end, as opposed to running out of time or losing sight of the board.
GAME_OVER = ("won", "lost", "drawn")


async def _her_clock(target_app: str) -> float | None:
    """The time she has left, where the window shows two clocks: the one nearer the bottom, her side of the board.
    Read from one picture: a running clock is what keeps a window from standing still, and LIVE 21 November 2026, game
    12, every late turn spent 1.6 s waiting for her window to stand still before reading the time it showed."""
    from core.cognition.the_time_she_is_given import clocks_shown
    from core.perception.what_the_pixels_show import look_at_window

    from .screen_pursuit import read_screen

    reading = await look_at_window(target_app, wait_for_stillness=False) or await read_screen(target_app)
    clocks = [(down, seconds) for _across, down, seconds in clocks_shown(reading.get("layout") or [])]
    if len(clocks) < 2:
        return None
    return max(clocks)[1]


#: What is kept beside her record of a board: how the pieces stand together, and the positions it is learned from.
_TOGETHER = "how-the-pieces-stand-together"
_LOOKED_AT_LONGER = "positions-looked-at-longer"
_SHOWN_WRONG = "where-she-was-shown-wrong"
_CAME_TO = "what-her-games-came-to"
#: Her record of the judges of her positions, and what a better one taught her
#: (core/agency/learning_from_a_better_one_at_a_board.py).
_BETTER_ONE = "learning-from-a-better-one"
_THEY_ANSWERED = "what-they-answered-where"
#: Her answers, worked out ahead, to the situations she expects to meet (core/agency/thinking_before_it_comes.py).
_PREPARED = "worked-out-ahead"
#: Every answer the game gave about what may be done (core/agency/what_the_game_showed.py).
_SHOWN = "what-the-game-showed"
#: What her judgements of this board have gone on to come to (core/cognition/how_far_her_judgement_holds.py).
_HELD_SO = "how-her-judgement-held"
#: The small endings of this board she has worked out to the end (core/agency/what_a_small_ending_comes_to.py).
_ENDINGS = "worked-to-the-end"


def _her_record(target_app: str) -> str:
    """Where what she learned of this board is kept: apart from the rest of what she worked out about the app, which
    her pursuit writes back whole."""
    return f"{target_app} board of pieces"


def _carry_on_from_her_record(keep: dict[str, Any], kept: dict[str, Any], retained: Any) -> None:
    """Her record, written by somebody since a game of hers last kept it, carried on from in place of what her games
    this sitting left her in hand: her practice between games keeps there what each of its rounds learned and found,
    and a game that began from what it had in hand wrote it all over when it ended. What she rehearsed this sitting is
    held nowhere else, and goes with her.

    LIVE 13 December 2026 a practice game put away at 15:01 was gone on with at 17:21, from the rehearsal it had begun
    with at 14:48, and kept it at 17:36: four rounds of lessons kept between, of 144,000 to 214,000 positions each, were
    written over, and the files that held them let go."""
    recorded = kept.get("rehearsal")
    if recorded is not None:
        in_hand = keep.pop("pieces_rehearsal", None)
        if retained is not None:
            in_hand = in_hand or retained.session.rehearsal
            retained.session.rehearsal = None
        if in_hand is not None and not recorded.samples_y:
            recorded.samples_x, recorded.samples_y = in_hand.samples_x, in_hand.samples_y
    if kept.get("went_wrong") is not None:
        keep.pop("pieces_went_wrong", None)
        if retained is not None and retained.session.game is not None:
            retained.session.game.went_wrong = kept["went_wrong"]


def _what_she_kept(target_app: str) -> dict[str, Any]:
    """The looks, rules and worth she learned at this board before, where she has played it."""
    return _kept_under(_her_record(target_app))


def the_app_kept_under(record: str) -> str:
    """The application the board kept as ``record`` was played in, read without the rest of what is kept of it: that
    is read back whole, with all she has learned of it. LIVE 5 December 2026 at 14:35 UTC asking whether a practice
    game would be let through read it whole on her event loop, and held it 5.4 s."""
    from core.runtime.what_she_learned import recall

    return str(recall(record).get("app") or "")


def _kept_under(record: str) -> dict[str, Any]:
    from core.agency.how_the_pieces_move import HowThePiecesMove
    from core.agency.searching_by_kind import Weights
    from core.agency.what_a_kind_is_worth import RESULTS, LookedAtLonger, Rehearsal
    from core.perception.pieces_by_their_look import Looks
    from core.runtime.what_she_learned import gathered, recall, recall_beside

    held = recall(record)
    kept: dict[str, Any] = {"app": str(held.get("app") or "")}
    if held.get("looks"):
        kept["looks"] = Looks.from_memory(held["looks"])
        kept["remembered_looks"] = held["looks"]
        if not kept["looks"].kinds and (held["looks"] or {}).get("kinds"):
            # Its looks are what names the kinds everything else here is kept under: read back as none, the next
            # board would name them afresh, in the order a reading meets them.
            logger.warning("the looks kept of %r could not be read back: %d kept, none read", record,
                           len(held["looks"]["kinds"]))
    if held.get("rules"):
        kept["rules"] = HowThePiecesMove.from_memory(held["rules"])
        if kept["rules"] is not None:
            from core.agency.what_the_game_showed import WhatTheGameShowed

            kept["rules"].shown = WhatTheGameShowed.from_bytes(recall_beside(record, _SHOWN))
            kept["rules"].read_again()
    if held.get("went_wrong"):
        from core.cognition.the_furthest_she_has_got import WhatFailedWhere

        kept["went_wrong"] = WhatFailedWhere.from_memory(held["went_wrong"])
    answered = recall_beside(record, _THEY_ANSWERED)
    if answered:
        from core.agency.thinking_on_their_time import WhatTheyAnsweredWhere

        kept["they_answered"] = WhatTheyAnsweredWhere.from_bytes(answered)
    ahead = recall_beside(record, _PREPARED)
    if ahead:
        from core.agency.thinking_before_it_comes import Prepared

        kept["prepared"] = Prepared.from_bytes(ahead)
    ended = recall_beside(record, _ENDINGS)
    if ended:
        from core.agency.what_a_small_ending_comes_to import endings_from_bytes

        kept["endings"] = endings_from_bytes(ended)
    if (rules := kept.get("rules")) is not None:
        from core.agency.retained_ending_proofs import retained_endings

        if kept.get("endings"):
            from core.agency.endings_under_other_names import kept_under_this_account

            # What her account of the rules has come to say since of a kind they do not have is no reason to lose them.
            kept["endings"] = kept_under_this_account(kept["endings"], rules.family(unseen_go_every_way=True))
        checked = retained_endings(rules.family())
        checked.update(retained_endings(rules.family(unseen_go_every_way=True)))
        if checked:
            kept.setdefault("endings", {}).update(checked)
    judged = recall_beside(record, _HELD_SO)
    if judged:
        from core.cognition.how_far_her_judgement_holds import HowFarItHolds

        try:
            kept["held"] = HowFarItHolds.from_memory(json.loads(judged))
        # not a failure: what cannot be read back is gathered afresh.
        except (TypeError, ValueError):
            kept["held"] = None
    worth = held.get("worth") or {}
    if worth.get("weights"):
        try:
            weights = dict(worth["weights"])
            together = recall_beside(record, _TOGETHER)
            weights["learned"] = json.loads(together) if together else None
            rehearsal = Rehearsal(weights=Weights(**weights), earned=list(worth.get("earned", [])),
                                  royal=(list(worth["royal"]) if isinstance(worth.get("royal"), list) else None),
                                  tries={str(k): int(v) for k, v in (worth.get("tries") or {}).items()},
                                  lengths=[int(n) for n in worth.get("lengths", [])],
                                  teacher=str(worth.get("teacher") or RESULTS), rounds=int(worth.get("rounds") or 0),
                                  together_tried_at=float(worth.get("together_tried_at") or 1.0),
                                  trying_looks=(dict(worth["trying_looks"])
                                                if isinstance(worth.get("trying_looks"), dict) else None),
                                  trials={str(k): [float(x) for x in v] for k, v in (worth.get("trials") or {}).items()},
                                  results_vary={str(k): [float(x) for x in v]
                                                for k, v in (worth.get("results_vary") or {}).items()},
                                  on_trial=(dict(worth["on_trial"]) if isinstance(worth.get("on_trial"), dict) else None))
            positions = recall_beside(record, _LOOKED_AT_LONGER)
            if positions:
                rehearsal.looked_at_longer = LookedAtLonger.from_bytes(positions)
            shown = recall_beside(record, _SHOWN_WRONG)
            if shown:
                from core.agency.where_she_was_shown_wrong import ShownWrong

                rehearsal.shown_wrong = ShownWrong.from_bytes(shown)
            came_to = recall_beside(record, _CAME_TO)
            if came_to:
                from core.agency.what_lies_beyond_the_horizon import WhatGamesCameTo

                rehearsal.came_to = WhatGamesCameTo.from_bytes(came_to)
            better = recall_beside(record, _BETTER_ONE)
            if better:
                from core.agency.what_a_better_one_told_her import ABetterOne

                rehearsal.better_one = ABetterOne.from_bytes(better, partial(gathered, record))
            kept["rehearsal"] = rehearsal
        except (TypeError, ValueError, KeyError, OSError) as why:
            logger.info("what she measured at this board could not be read back (%s)", why)
    return kept


@replays("rules")
def _what_no_longer_holds_of_her_rules(world: str, _record: dict[str, Any]) -> list[str]:
    """Her rules of a board as this code reads them, against the board as it began and the answers it gave: at the
    state it began in, the side that acted first has an act, is not already pressed (the kind the game keeps safe
    attacked) and is not already over; and every act the board offered there is one her rules allow."""
    from core.agency.pieces_by_their_kind import FIRST, SECOND, Position, in_check, moves, outcome

    rules = _kept_under(world).get("rules")
    if rules is None:
        return ["her rules could not be read"]
    family = rules.family(unseen_go_every_way=True)
    start = dict(rules.start)
    wrong: list[str] = []
    for side in {True: (FIRST,), False: (SECOND,)}.get(rules.first_was_hers, (FIRST, SECOND)):
        began = Position(cells=start, turn=side, unmoved=frozenset(start))
        legal = moves(family, began)
        if not legal:
            wrong.append(f"side {side} has no act at the state the board began in")
        elif outcome(family, began, legal):
            wrong.append(f"side {side} begins with the board already over: {outcome(family, began, legal)}")
        if in_check(family, began, side):
            wrong.append(f"side {side} begins pressed: its kind the game keeps safe stands attacked")
    shown = getattr(rules, "shown", None)
    if shown is not None:
        logger.info("her rules of %s read again: %s", world, shown.checked(rules.family()).says())
        from core.agency.what_the_game_showed import offered_where_it_began

        for square, missing in offered_where_it_began(shown, start, rules.family()):
            wrong.append(f"the board offered {sorted(missing)} from {square} where it began, and her rules forbid it")
    return wrong


@replays("looks")
def _what_no_longer_holds_of_her_looks(_world: str, record: dict[str, Any]) -> list[str]:
    """Her looks of a board as this code reads them back: as many looks and drawings as were kept, and, written out
    again and read back, the same looks, drawings, other drawings of a kind, and level her sides are read at. The looks
    name every kind the rest of her record is kept under."""
    from core.perception.pieces_by_their_look import Looks

    kept = record.get("looks") or {}
    looks = Looks.from_memory(kept)
    wrong: list[str] = []
    for part, key, held in (("looks", "kinds", looks.kinds), ("drawings", "drawings", looks.drawings)):
        if len(held) != len(kept.get(key) or []):
            wrong.append(f"{len(kept.get(key) or [])} {part} kept and {len(held)} read back")
    again = Looks.from_memory(looks.as_memory())
    if (len(again.kinds) != len(looks.kinds) or set(again.drawings) != set(looks.drawings)
            or again.drawn_also != looks.drawn_also or again.side_level != looks.side_level):
        wrong.append("written out and read back, her looks are not the ones read")
    return wrong


def _what_no_longer_holds_of_what_she_was_shown(world: str, record: dict[str, Any]) -> list[str]:
    """What was kept of where games showed her wrong, and a run of trying how she looks under way, as this code reads
    them back: as many positions as first looks, longer looks and games, within the caps, every part on the board; and
    the run's habits each above nought."""
    import math

    from core.agency.how_she_looks_set_by_trying import Trying
    from core.agency.where_she_was_shown_wrong import KEPT_AT_MOST, WAITING_AT_MOST, ShownWrong
    from core.runtime.what_she_learned import recall_beside

    wrong: list[str] = []
    data = recall_beside(world, _SHOWN_WRONG)
    if data:
        shown = ShownWrong.from_bytes(data)
        if not (len(shown.parts) == len(shown.glance) == len(shown.slow) == len(shown.game)):
            wrong.append("where she was shown wrong: its positions, first looks, longer looks and games are not as many "
                         "as each other")
        if len(shown.parts) > KEPT_AT_MOST or len(shown.waiting) > WAITING_AT_MOST:
            wrong.append("where she was shown wrong: more kept or waiting than its caps")
        rules = _kept_under(world).get("rules")
        if rules is not None and shown.parts:
            span = 2 * len(shown.kinds) * rules.rows * rules.columns
            if any(i < 0 or i >= span for part in shown.parts for i in part):
                wrong.append("where she was shown wrong: a position names a part outside its kinds and squares")
    trying = (record.get("worth") or {}).get("trying_looks") if isinstance(record, dict) else None
    if trying:
        try:
            run = Trying.from_dict(trying)
        except (KeyError, TypeError, ValueError) as why:
            return [*wrong, f"a run of trying how she looks cannot be read back ({why})"]
        if run is not None and any(not math.isfinite(value) or value <= 0 for value in run.habits().values()):
            wrong.append("a run of trying how she looks holds a habit at or below nought")
    return wrong


@replays("worth")
def _what_no_longer_holds_of_the_positions_she_looked_at_longer(world: str, _record: dict[str, Any]) -> list[str]:
    """The positions her longer look searched, kept beside the record, as this code reads them back: no more than the
    cap, a scale for each round they came from and no more, and every part a piece of a kind it names on a square of
    the board. LIVE 26 November 2026 the file beside her board held 1,314,914,303 scales beside 100,000 positions, and
    reading it back ended her three times in twenty minutes."""
    from core.agency.what_a_kind_is_worth import LOOKED_AT_LONGER_AT_MOST, LookedAtLonger
    from core.runtime.what_she_learned import recall_beside

    wrong = _what_no_longer_holds_of_what_she_was_shown(world, _record)
    wrong.extend(_what_no_longer_holds_of_what_a_better_one_taught(world))
    kept = recall_beside(world, _LOOKED_AT_LONGER)
    if not kept:
        return wrong
    looked = LookedAtLonger.from_bytes(kept)
    if len(looked.parts) > LOOKED_AT_LONGER_AT_MOST:
        wrong.append(f"{len(looked.parts)} positions read back, over the {LOOKED_AT_LONGER_AT_MOST} kept at most")
    if not (len(looked.parts) == len(looked.glance) == len(looked.slow) == len(looked.game)):
        wrong.append("its positions, first looks, longer looks and games are not as many as each other")
    rounds = len({int(g) // 10_000 for g in looked.game}) or 1
    if len(looked.scales) > rounds:
        wrong.append(f"{len(looked.scales)} scales read back for {rounds} round(s) of positions")
    span = 2 * len(looked.kinds) * looked.squares
    if any(int(part.max(initial=0)) >= span or int(part.min(initial=0)) < 0 for part in looked.parts):
        wrong.append("a position names a part outside its kinds and squares")
    return wrong


def _what_no_longer_holds_of_what_a_better_one_taught(world: str) -> list[str]:
    """Her record of judges and what better ones taught her, kept beside the record, as this code reads them back:
    every undertaking judged has an ending, and the positions taught are as many as their first looks, each judge's
    judgements and their games, each part a piece of a kind it names on a square of the board."""
    from core.agency.what_a_better_one_told_her import ABetterOne
    from core.runtime.what_she_learned import gathered, recall_beside

    kept = recall_beside(world, _BETTER_ONE)
    if not kept:
        return []
    better = ABetterOne.from_bytes(kept, partial(gathered, world))
    wrong = []
    record = better.learning.record
    if set(record.judged) - set(record.ended):
        wrong.append("judges were heard of undertakings whose ending is not kept")
    wrong.extend(better.what_does_not_hold())
    return wrong


#: How seldom rules of hers that learned soundly look as much worse than they last held as rules put back do: once in a
#: thousand games. Putting her record back loses what a game taught it; keeping a record that broke loses every game
#: after it. Measured 2 December 2026, on the chance a sign test gives (core/agency/what_the_game_showed.py, Compared):
#: over 144 games of rules learning soundly from nothing, the least was 0.016; rules that fell, learning a take in
#: passing as a move to an empty square, 2e-37; her record read under shifted names on 1 December, 3e-50.
SOUND_LOOKS_AS_WORSE_AT_MOST = 1e-3


def _her_rules_as_they_last_held(target_app: str) -> Any:
    """Her rules of this board as they were when her record of it last held up against what the game had shown, read
    back as a game begins with them; where her record was never kept as it held, as her record holds them now, which
    is as the last game left them. None where neither holds any."""
    from core.agency.how_the_pieces_move import HowThePiecesMove
    from core.agency.what_the_game_showed import WhatTheGameShowed
    from core.runtime.what_she_learned import as_it_held, as_it_held_beside, recall, recall_beside

    record = _her_record(target_app)
    held = as_it_held(record)
    rules_held = (held or recall(record)).get("rules")
    if not rules_held:
        return None
    rules = HowThePiecesMove.from_memory(rules_held)
    if rules is None:
        return None
    rules.shown = WhatTheGameShowed.from_bytes(as_it_held_beside(record, _SHOWN) if held else
                                               recall_beside(record, _SHOWN))
    rules.read_again()
    return rules


def _against_how_they_last_held(target_app: str, learned: Any) -> Any:
    """Her rules as this game leaves them and as they last held, each checked against the answers the game has shown
    that both can be checked against (core/agency/what_the_game_showed.py, Compared). None where there is nothing to
    check one against the other on, and where her rules are as they last held: practice between games keeps her record
    after every round with the rules it read back."""
    from core.runtime.what_she_learned import as_it_held, recall

    shown = getattr(learned, "shown", None)
    if shown is None or not (shown.offers or shown.refusals):
        return None
    record = _her_record(target_app)
    if json.loads(json.dumps(learned.as_memory())) == (as_it_held(record) or recall(record)).get("rules"):
        return None
    before = _her_rules_as_they_last_held(target_app)
    if before is None:
        return None
    compared = shown.compared(learned.family(), before.family())
    return compared if compared.newer.answers else None


#: The lists in her record of a board that grow as she goes, oldest first: the lengths of her rounds and what each trial
#: came to. Every other list in it is a table whose places are names (her looks, the worth of a kind square by square,
#: the scores beside the names tried) or a set (the steps a kind was seen to take), and none is shortened to fit.
_LISTS_THAT_AGE = (("worth", "lengths"), ("worth", "trials", "*"))


async def _kept_of_a_stopped_game(target_app: str, looks: Any, session: Any, prepared: Any = None) -> bool:
    """What a game stopped partway had shown her by then, kept as it is at a game's end; True where her record was put back
    as it last held, as there (``_keep_what_she_learned``). LIVE 20 December 2026 she was asked to stop a game after 123
    moves and stopped, and nothing it had shown her was in her record: what she learned was handed over where a game came
    to an end, and a stop ends the work before that."""
    from core.runtime.what_she_learned import which_writing

    game = session.game
    if game is None or not session.in_progress:
        return False
    put_back = await asyncio.to_thread(_keep_what_she_learned, target_app, looks, game.learned, session.rehearsal,
                                       game.went_wrong, game.they_answered, game.held, None, prepared)
    _KEPT_BY_HER_GAMES[_her_record(target_app)] = await asyncio.to_thread(which_writing, _her_record(target_app))
    return bool(put_back)


def _keep_worked_out(target_app: str, prepared: Any) -> None:
    """Her answers from the looks of the game being played, put into her record with what it holds now: practice between
    games keeps what it works out there too. Not on the event loop."""
    from core.agency.thinking_before_it_comes import Prepared
    from core.runtime.what_she_learned import recall_beside, remember_beside

    if prepared is None or not prepared.in_play:
        return
    held = Prepared.from_bytes(recall_beside(_her_record(target_app), _PREPARED)).with_the_game(prepared.in_play)
    if remember_beside(_her_record(target_app), _PREPARED, held.as_bytes()):
        prepared.in_play.clear()


def _keep_what_she_learned(target_app: str, looks: Any, learned: Any, rehearsal: Any, went_wrong: Any = None,
                           they_answered: Any = None, held: Any = None, endings: dict | None = None,
                           prepared: Any = None) -> bool:
    """What she learned of this board this game, kept with her record of it; True where it was not kept, because her
    rules as this game leaves them hold up worse against what the game has shown than they did when her record last
    held, and her record was put back as it was then.

    Her rules are her model of what the game allows, and the game's answers are the evidence they are learned from. A
    model that agrees with less of that evidence than it did, by more than chance explains, did not learn: it broke.
    LIVE 1 December 2026 the kinds on her board were read under new names (core/perception/pieces_by_their_look.py),
    and her rules, worth and start were kept under the shifted names. Her end-of-game check saw it, 15 disagreeing
    squares over 772 answers at one game's end, 298 at the next and 969 over 906 later, and nothing acted on it: she
    lost every game until the record was put back by hand. Checked on the same answers, the shifted rules are the worse
    at 171 and the better at one. The two versions are compared on the answers both can be checked against, so neither
    is counted for a board it cannot read. Her whole record goes back, not her rules alone: what she judged each kind
    worth, her looks and her start are kept under the same names."""
    from dataclasses import asdict

    from core.agency import room_for_a_look
    from core.agency.what_a_kind_is_worth import RESULTS
    from core.cognition.when_more_thought_changes_the_answer import settled
    from core.runtime.what_she_learned import (
        as_it_held,
        gather,
        gathered,
        gathered_and_not_named,
        keep_as_it_held,
        put_back_as_it_held,
        recall,
        recall_beside,
        remember,
        remember_beside,
    )

    # How often another depth changed her answer in the searches of this game: the curve she spends a soft time by is
    # fitted again on them, and kept.
    settled()
    room_for_a_look.kept()
    compared = _against_how_they_last_held(target_app, learned) if learned is not None else None
    if compared is not None:
        chance = compared.chance_alike()
        wrong_now = compared.newer.missing + compared.newer.spurious
        wrong_then = compared.older.missing + compared.older.spurious
        logger.info("her rules of %r against how they last held: %d square(s) wrong over %d answers, %d then; worse at "
                    "%d answers, better at %d (chance %.3g)", target_app, wrong_now, compared.newer.answers, wrong_then,
                    compared.worse, compared.better, chance)
        if chance < SOUND_LOOKS_AS_WORSE_AT_MOST:
            from core.runtime.errors import record_degradation

            logger.warning("her rules of %r as this game leaves them are worse than when her record last held, at %d "
                           "answers to %d, more than chance explains: her record goes back as it last held",
                           target_app, compared.worse, compared.better)
            record_degradation("screen_pursuit", RuntimeError(
                f"her rules of {target_app!r} are worse than when her record last held at {compared.worse} of the "
                f"game's answers and better at {compared.better} (chance {chance:.3g})"), severity="warning",
                action="put her record back as it last held")
            if not put_back_as_it_held(_her_record(target_app)) and not as_it_held(_her_record(target_app)):
                # Never kept as it held: her record as the last game left it stands, and is the copy from now on.
                keep_as_it_held(_her_record(target_app))
            return True
    # What this run has nothing new of stays as it was kept: a record is written whole, and a run with no rehearsal in
    # hand (a board not yet taking moves) wrote hers without what she had measured each kind to be worth. LIVE 25
    # November 2026 her record had lost the worth 136 rounds had earned her, and she played on the first guess, which
    # holds a leaper worth less than a forward stepper: she gave a leaper for a forward stepper on her third move.
    record: dict[str, Any] = {key: value for key, value in (recall(_her_record(target_app)) or {}).items()
                              if key in ("rules", "went_wrong", "worth")}
    record.update({"app": target_app, "looks": looks.as_memory()})
    if learned is not None:
        record["rules"] = learned.as_memory()
        shown = getattr(learned, "shown", None)
        if shown is not None and (shown.offers or shown.refusals):
            remember_beside(_her_record(target_app), _SHOWN, shown.as_bytes())
    if went_wrong is not None and (went_wrong.ruled_out or went_wrong.suspected or went_wrong.cleared):
        record["went_wrong"] = went_wrong.as_memory()
    if held is not None and held.pairs:
        # What her judgements have come to, kept beside the record: thousands of judgements.
        remember_beside(_her_record(target_app), _HELD_SO, json.dumps(held.as_memory()).encode())
    if they_answered is not None and they_answered.answered:
        # Kept beside the record: thousands of positions where a record holds sixty thousand characters.
        remember_beside(_her_record(target_app), _THEY_ANSWERED, they_answered.as_bytes())
    _keep_worked_out(target_app, prepared)
    if endings:
        from core.agency.what_a_small_ending_comes_to import endings_as_bytes

        remember_beside(_her_record(target_app), _ENDINGS, endings_as_bytes(endings))
    if rehearsal is not None and getattr(rehearsal, "earned", None):
        weights = asdict(rehearsal.weights)
        # How the pieces stand together, and the positions it is learned from, are kept beside the record: thousands of
        # numbers where a record holds sixty thousand characters.
        together = weights.pop("learned", None)
        if together:
            remember_beside(_her_record(target_app), _TOGETHER, json.dumps(together).encode())
        looked = getattr(rehearsal, "looked_at_longer", None)
        if looked is not None and looked.parts:
            # What was kept and this store does not hold is kept with it, and she learns from it from now on
            # (LookedAtLonger.with_what_was_kept).
            from core.agency.what_a_kind_is_worth import LookedAtLonger

            kept_positions = recall_beside(_her_record(target_app), _LOOKED_AT_LONGER)
            if kept_positions:
                try:
                    looked = rehearsal.looked_at_longer = looked.with_what_was_kept(
                        LookedAtLonger.from_bytes(kept_positions))
                # not a failure: positions kept in a form that cannot be read back are not kept again.
                except (KeyError, OSError, TypeError, ValueError) as why:
                    logger.info("the positions kept beside her record could not be read back (%s)", why)
            remember_beside(_her_record(target_app), _LOOKED_AT_LONGER, looked.as_bytes())
        shown = getattr(rehearsal, "shown_wrong", None)
        if shown is not None:
            remember_beside(_her_record(target_app), _SHOWN_WRONG, shown.as_bytes())
        came_to = getattr(rehearsal, "came_to", None)
        if came_to is not None and came_to.result:
            remember_beside(_her_record(target_app), _CAME_TO, came_to.as_bytes())
        better = getattr(rehearsal, "better_one", None)
        if better is not None:
            kept_at = _her_record(target_app)
            if remember_beside(kept_at, _BETTER_ONE, better.kept_with(partial(gather, kept_at), partial(gathered, kept_at)),
                               packed_already=True):
                gathered_and_not_named(kept_at, {sheet.name for sheet in better.sheets})
        record["worth"] = {"weights": weights, "earned": list(rehearsal.earned),
                           "royal": rehearsal.royal, "tries": dict(rehearsal.tries),
                           "lengths": list(rehearsal.lengths)[-400:],
                           "teacher": getattr(rehearsal, "teacher", RESULTS),
                           "rounds": int(getattr(rehearsal, "rounds", 0)),
                           "together_tried_at": float(getattr(rehearsal, "together_tried_at", 1.0)),
                           "trying_looks": getattr(rehearsal, "trying_looks", None),
                           "trials": {k: [round(x, 3) for x in v] for k, v in getattr(rehearsal, "trials", {}).items()},
                           "results_vary": dict(getattr(rehearsal, "results_vary", {}) or {}),
                           "on_trial": getattr(rehearsal, "on_trial", None)}
    elif rehearsal is not None and getattr(rehearsal, "results_vary", None) and isinstance(record.get("worth"), dict):
        # A rehearsal begun again has earned nothing, and the weights kept stand until it does; her points against the
        # world's other player are the world's, and are kept whatever her weights have earned.
        record["worth"] = {**record["worth"], "results_vary": dict(rehearsal.results_vary)}
    if remember(_her_record(target_app), record, lists_that_age=_LISTS_THAT_AGE) and (
            compared is not None or not as_it_held(_her_record(target_app))):
        # Checked and holding, or never kept as it held: the version to go back to from now on. A round of practice
        # keeps her rules as they were and is not copied: what it changed since a game is lost if her record goes back.
        keep_as_it_held(_her_record(target_app))
    return False


def _borrowed_from_a_board_like_it(target_app: str, start: dict, rows: int, columns: int,
                                   first_is_hers: bool) -> tuple[Any, Any, str] | None:
    """What she learned at another application's board that begins as this one does, under this board's names: its
    rules, what she measured each kind to be worth, and the application she learned them in. None where no board she
    has kept begins so (core/cognition/the_same_start_under_other_names.py). The looks stay where they were learned:
    every application draws its pieces its own way.

    Her rows count from her own back row, so a board she sat at on the other side is compared turned half round. A
    record that does not say which side she sat at is compared both ways, and lends only where the two ways do not
    disagree: a chess board turned round begins as it does unturned with its king and queen called by each other's
    names. Where two boards she has kept begin so, the one she has played more lends what it learned."""
    from dataclasses import replace

    from core.agency.how_the_pieces_move import turned_round_from
    from core.cognition.the_same_start_under_other_names import the_same_start
    from core.runtime.what_she_learned import kept_worlds, named

    ours, boards = named(_her_record(target_app)), named("board of pieces")
    best: tuple[int, Any, Any, str] | None = None
    for world in kept_worlds():
        if world == ours or not world.endswith(boards):
            continue
        kept = _kept_under(world)
        rules = kept.get("rules")
        if rules is None or (rules.rows, rules.columns) != (rows, columns):
            continue
        ways = [False, True] if rules.first_was_hers is None else [rules.first_was_hers != first_is_hers]
        lined_up = {turned: names for turned in ways
                    if (names := the_same_start(start, turned_round_from(rules.start, rows, columns) if turned
                                                else rules.start)) is not None}
        if not lined_up or len({tuple(sorted(names.items())) for names in lined_up.values()}) > 1:
            continue
        turned, names = next(iter(lined_up.items()))
        here = {theirs: mine for mine, theirs in names.items()}
        rehearsal = kept.get("rehearsal")
        if rehearsal is not None:
            rehearsal = replace(rehearsal, weights=rehearsal.weights.under_other_names(here, turned_round=turned),
                                royal=None if rehearsal.royal is None else [here[k] for k in rehearsal.royal
                                                                             if k in here],
                                samples_x=[], samples_y=[], last={})
        played = len(rehearsal.lengths) if rehearsal is not None else 0
        played += sum(way.took + way.moved_to_empty for ways_of in rules.seen.values() for way in ways_of.values())
        where = kept.get("app") or world.removesuffix(boards).strip("-").replace("-", " ")
        if best is None or played > best[0]:
            best = (played, rules.under_other_names(here, turned_round=turned), rehearsal, where)
    if best is None:
        return None
    logger.info("%r begins as %r did: borrowing what she learned there", target_app, best[3])
    return best[1], best[2], best[3]
