"""Playing a game of pieces on a board she sees, rules learned as she goes: following it, moving, saying why.

A person sitting down at a board of pieces they have never seen does a few things, whatever the game. They see two sides
facing each other and take the one nearest them. They find out who goes first by waiting a moment. They pick pieces up
to see where the game lets them go, and watch where the other side's pieces go; that is how they learn the rules
(core/agency/how_the_pieces_move.py). On their turn they think as far ahead as the rules they hold let them, for the
time a move is worth, and make the move by picking the piece up and putting it down. They say what they are doing and
why. When the game will not let them move any more, it is over, and they say how it went.

Her eyes are pictures (core/perception/pieces_by_their_look.py reads squares, sides and looks); her hands are clicks at
shares of the picture. What she follows is what she sees: the position is built from the board, the move that made it
from the squares that changed, so rules she has not learned yet never put her out of step with the game. The rules she
holds are for looking ahead, and the game corrects them. Nothing here knows a game or an application.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import secrets
import statistics
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from core.agency import room_for_a_look
from core.agency.how_the_pieces_move import (
    SEEN_TO_BELIEVE,
    HowThePiecesMove,
    a_move_her_rules_allow,
    moves_seen,
)
from core.agency.pieces_by_their_kind import (
    FIRST,
    SECOND,
    Family,
    Move,
    Position,
    after,
    in_check,
    moves,
    outcome,
    possible,
)
from core.agency.thinking_on_their_time import Pondering, WhatTheyAnsweredWhere
from core.agency.what_a_small_ending_comes_to import worked_to_the_end
from core.agency.what_she_did import ACCEPTED, WhatSheDid
from core.cognition.how_far_her_judgement_holds import HowFarItHolds
from core.cognition.how_far_to_go_before_looking import HowFarToGo
from core.cognition.how_long_a_change_takes_to_settle import HowLongItSettles
from core.cognition.keeping_her_own_count import KeptCount
from core.cognition.the_furthest_she_has_got import WhatFailedWhere
from core.perception.pieces_by_their_look import Lattice, Looks, PiecesSeen, squares_of_one_ground
from core.runtime.errors import record_degradation
from core.runtime.wall_clock import monotonic_time

logger = logging.getLogger("Aura.PlayingPiecesByKind")

__all__ = ["Seat", "a_board_of_two_sides_at_its_start", "play_pieces_by_kind", "said_of_a_move"]

#: The threads a game in play does its own work in, and what that work has waited for a thread, for the game this task
#: is playing. LIVE 17 December 2026 her turns went to the threads every part of her mind shares (sixteen of them):
#: turn 76 thought for 85.8 s and its search had a few thousandths of a second of it, turn 77 thought for eight minutes
#: without a move, and, timed on a copy of the game, every step of both took under a second.
_HER_GAMES_THREADS: contextvars.ContextVar[tuple[Any, list[float]] | None] = contextvars.ContextVar(
    "her_games_threads", default=None)


async def _in_her_games_thread(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """``fn`` run in a thread of the game's own, where the game has them, else in her mind's shared ones; how long it
    waited for the thread is added to what the game's work has waited. Work a turn may leave unfinished, on a timeout,
    stays in the shared threads, where it holds none of the game's."""
    held = _HER_GAMES_THREADS.get()
    if held is None:
        return await asyncio.to_thread(fn, *args, **kwargs)
    threads, waited = held
    context = contextvars.copy_context()
    asked = monotonic_time()

    def run() -> Any:
        waited.append(monotonic_time() - asked)
        return context.run(fn, *args, **kwargs)

    return await asyncio.get_running_loop().run_in_executor(threads, run)


def _shared_threads_queued() -> int:
    """How many jobs wait for the threads her mind shares, now: what a game's own threads keep its turns out of."""
    try:
        shared = getattr(asyncio.get_running_loop(), "_default_executor", None)
        return int(shared._work_queue.qsize()) if shared is not None else 0
    # not a failure: an executor without a queue to read has none to report.
    except (RuntimeError, AttributeError, TypeError, ValueError, NotImplementedError):
        return 0

#: How long the board must look the same before it is believed, until she has watched how long its changes take to
#: settle (core/cognition/how_long_a_change_takes_to_settle.py): a piece being drawn across it is not a position.
STILL_S = 0.5
#: How long she waits at the start for the other side to move, before taking it that she goes first.
WAITS_FOR_THE_FIRST_MOVE_S = 6.0
#: How long a move she made is waited on to show, before it is made again.
MOVE_SHOWS_S = 3.0
#: How many times a move is made before the game is taken not to accept it.
TRIES_OF_A_MOVE = 2
#: A move made while she had lost the thread of the moves, in her record of the game: one place for each.
UNSEEN = "?"
#: How long a move is thought about, when the place says nothing of its clock.
THINKS_S = 4.0
#: The moment between picking a piece up and looking at what the game offers for it.
OFFERS_SHOW_S = 0.2
#: The share of a square's pixels that must change for the game to have marked it.
MARKED_SHARE = 0.02
#: Pieces she picks up to learn from, at most, on one turn: the rest of the turn is for thinking.
PROBES_A_TURN = 6
#: Offers seen of a kind after which it is not picked up just to learn from.
SEEN_ENOUGH = 8
#: Moves she picks up and finds not offered, at most, before she moves the best one the game does offer.
CHECKS_A_TURN = 8
#: How far past its share a turn may think where its answer keeps changing: SPENDS_AT_MOST shares, and never more than
#: LEFT_AT_MOST of the time left on her clock. The shape of an anytime search's time (a soft and a hard limit) as
#: engines that manage a clock use it; the numbers are habits to be measured.
SPENDS_AT_MOST = 3.0
LEFT_AT_MOST = 0.25
#: The least she waits on an answer before taking it that none is coming, whatever answers have taken so far.
NO_ANSWER_AFTER_S = 90.0
#: How long one wait for the board to stand still runs before it says the board did not.
SETTLES_WITHIN_S = 10.0
#: Pictures in a row that no move explains before she says she has lost track.
MISREAD_AT_MOST = 20

Look = Callable[[], Awaitable[Any]]
Click = Callable[[float, float], Awaitable[bool]]
#: How the window says the game ended, given how her rules settled it ("" where they did not) and whether she moved
#: first (core/skills/screen_pursuit_board_of_pieces.what_the_window_says_of_the_end).
EndReading = Callable[..., Awaitable[tuple[str, str]]]


@dataclass
class Seat:
    """Where she sits at a board: its squares, the looks of its pieces, and her side, the one nearest her."""

    lattice: Lattice
    looks: Looks
    #: The side seen nearest the bottom of the picture, which is hers.
    her_seen_side: int
    rows: int
    columns: int
    #: The board as it stood when she sat down, in the rules' frame.
    start: dict[tuple[int, int], tuple[int, str]] = field(default_factory=dict)
    #: How long a change on this board takes to settle, as she has watched its changes settle, and what the board read
    #: when she last saw it stand still: a change between two looks at it is a change watched.
    settles: HowLongItSettles = field(default_factory=lambda: HowLongItSettles(STILL_S))
    last_still: str = ""
    opening_labels: dict[tuple[int, int], str] = field(default_factory=dict)
    #: Names her kinds' drawings are read as (core/perception/kinds_named_by_drawn_symbols.py), square by square.
    drawn_opening_labels: dict[tuple[int, int], str] = field(default_factory=dict)
    written_opening_labels: dict[tuple[int, int], str] = field(default_factory=dict)
    visual_opening_labels: dict[tuple[int, int], tuple[str, ...]] = field(default_factory=dict)
    #: Where the game had already gone on when she sat down (core/agency/sitting_down_partway.py): what stands on the
    #: board then, and how far that is from ``start``, which is how the game begins. Empty and None at a beginning.
    stands: dict[tuple[int, int], tuple[int, str]] = field(default_factory=dict)
    gone_on: Any = None
    #: Whether her side opens the game, by her record of it; None where the record does not say.
    opens: bool | None = None
    #: The size of the picture ``lattice`` was measured on: in a picture of another size the board stands elsewhere.
    measured_on: tuple[int, ...] | None = None

    def rules_square(self, row: int, column: int) -> tuple[int, int]:
        """Rows counted from her back row, columns from her left: her side is the rules' first side."""
        return self.rows - 1 - row, column

    def seen_square(self, square: tuple[int, int]) -> tuple[int, int]:
        return self.rows - 1 - square[0], square[1]

    def as_rules(self, seen: PiecesSeen) -> dict[tuple[int, int], tuple[int, str | None]]:
        """The board read, in the rules' frame: each piece's side and kind, the kind None where its look was unread."""
        cells: dict[tuple[int, int], tuple[int, str | None]] = {}
        for row, line in enumerate(seen.cells):
            for column, cell in enumerate(line):
                if cell is not None:
                    side, look = cell
                    cells[self.rules_square(row, column)] = (FIRST if side == self.her_seen_side else SECOND,
                                                             None if look is None else str(look))
        return cells

    def filled(self, seen: PiecesSeen, believed: dict) -> dict[tuple[int, int], tuple[int, str]]:
        """The board read with every unread kind given: the kind she holds on that square where her side there agrees,
        else the kind the look is most like."""
        cells = self.as_rules(seen)
        for square, (side, kind) in list(cells.items()):
            if kind is None:
                held = believed.get(square)
                cells[square] = (side, held[1] if held is not None and held[0] == side
                                 else str(seen.nearest.get(self.seen_square(square), 0)))
        return cells

    def learn_drawings_where_held(self, picture: Any, seen: PiecesSeen, believed: dict) -> None:
        """The pieces' own drawings not kept yet, of the kinds the board began with, from squares read as the kind she
        holds there: a game picked up where it was left, from a record kept before drawings were, has no start to learn
        them from. A piece read as its kind is not under a mark that changes its look."""
        wanted = {(self.her_seen_side if side == FIRST else 1 - self.her_seen_side, int(kind))
                  for side, kind in self.start.values() if str(kind).isdecimal()} - set(self.looks.drawings)
        if not wanted:
            return
        read = self.as_rules(seen)
        cells: list[list[tuple[int, int | None] | None]] = [[None] * len(line) for line in seen.cells]
        for square, held in believed.items():
            row, column = self.seen_square(square)
            cell = seen.cells[row][column] if 0 <= row < len(seen.cells) else None
            if read.get(square) == held and cell is not None and (cell[0], cell[1]) in wanted:
                cells[row][column] = cell
        if any(cell is not None for line in cells for cell in line):
            self.looks.learn_drawings(picture, self.lattice, PiecesSeen(seen.lattice, cells))

    def centre_share(self, square: tuple[int, int], picture: Any) -> tuple[float, float]:
        row, column = self.seen_square(square)
        x, y = self.lattice.centre(row, column)
        return x / picture.shape[1], y / picture.shape[0]


def _sided_by_where_they_began(looks: Looks, picture: Any, lattice: Lattice, seen: PiecesSeen) -> PiecesSeen:
    """At a game's start each side holds the rows at its own end: a piece among one side's rows whose colour reads as
    the other side's is that side's, and its look is held to be that side's from then on. LIVE 11 October 2026 a figure
    standing on a piece of the top side was drawn in colours nearer the bottom side's."""
    half = lattice.rows // 2
    # A look held to be one side's that stands at both ends of a board at its start is a kind both sides have: what
    # held it to one side was a misreading, and its colour is believed again. LIVE 25 November 2026 her kept looks held
    # the shapes of two kinds to the lighter side, the darker side's pieces of those kinds read as the lighter side's,
    # and a new game's board was not seen as a game at its start, six runs running.
    top_kinds = {cell[1] for line in seen.cells[:half] for cell in line if cell is not None and cell[1] is not None}
    bottom_kinds = {cell[1] for line in seen.cells[half:] for cell in line if cell is not None and cell[1] is not None}
    mistaken = [kind for kind in looks.side_of_kind if kind in top_kinds and kind in bottom_kinds]
    if mistaken:
        for kind in mistaken:
            del looks.side_of_kind[kind]
        logger.info("looks held to one side but standing at both ends of a board at its start are both sides': %s",
                    sorted(mistaken))
        seen = looks.read(picture, lattice)
    ends = {"top": [cell[0] for line in seen.cells[:half] for cell in line if cell is not None],
            "bottom": [cell[0] for line in seen.cells[half:] for cell in line if cell is not None]}
    if not ends["top"] or not ends["bottom"]:
        return seen
    top = max(set(ends["top"]), key=ends["top"].count)
    bottom = max(set(ends["bottom"]), key=ends["bottom"].count)
    if top == bottom:
        return seen
    changed = False
    for row, line in enumerate(seen.cells):
        belongs = top if row < half else bottom
        for cell in line:
            if cell is not None and cell[0] != belongs and cell[1] is not None:
                # A look seen on both ends is a kind both sides have, whose colour is to be believed.
                elsewhere = [other for r, others in enumerate(seen.cells) for other in others
                             if other is not None and other[1] == cell[1] and (r < half) != (row < half)]
                if not elsewhere:
                    looks.side_of_kind[cell[1]] = belongs
                    changed = True
    return looks.read(picture, lattice) if changed else seen


def _ruled_by_its_period(picture: Any) -> Lattice | None:
    """The board found by how its picture repeats, where its squares are not flat ground to be found square by square
    (core/perception/a_board_seen.py)."""
    from core.perception.a_board_seen import the_lattice

    ruled = the_lattice(np.asarray(picture))
    if ruled is None:
        return None
    left, top, width, height, columns, rows = ruled
    return Lattice(left=left, top=top, width=width, height=height, columns=columns, rows=rows)


def a_board_of_two_sides_at_its_start(picture: Any, looks: Looks | None = None, *,
                                      lattice: Lattice | None = None) -> Seat | None:
    """A board with two sides of pieces facing each other, each in the rows at its own end, nothing between: a game of
    pieces about to begin. Her seat is at the side nearest the bottom of the picture. ``looks`` are the looks she knows
    from an earlier sitting, so each kind keeps its name. None where the picture shows none."""
    lattice = lattice or squares_of_one_ground(picture) or _ruled_by_its_period(picture)
    if lattice is None or lattice.rows < 4:
        return None
    looks = looks if looks is not None else Looks()
    seen = looks.read(picture, lattice)
    if seen is None:
        return None
    if all(any(cell is not None for cell in line) for line in seen.cells):
        # Every square reads as something: the board's squares are drawn with more than flat ground. At a game's start
        # the rows between the two sides are empty, so what its middle rows show is what an empty square looks like
        # here. LIVE 11 October 2026 a web page's board drawn in two patterned pinks read as pieces on all 64 squares.
        looks.the_empty_squares_are(np.asarray(picture), lattice, (lattice.rows // 2 - 1, lattice.rows // 2))
        seen = looks.read(picture, lattice)
        if seen is None:
            return None
    # Each side begins at its own end: a look seen only at one end, on one ground, may be a look seen at the other end,
    # or on the other ground, drawn there.
    at_the_top = lambda row, _column: row < lattice.rows // 2  # noqa: E731
    if looks.alike_but_for_where_they_stand(picture, lattice, seen, at_the_top):
        seen = looks.read(picture, lattice)
    # Each side's colour, from where each side began, where its pieces' colours did not part the two ends.
    if looks.sides_told_by_where_they_began(picture, lattice, seen, at_the_top):
        seen = looks.read(picture, lattice)
    seen = _sided_by_where_they_began(looks, picture, lattice, seen)
    rows_of: dict[int, list[int]] = {}
    for row, line in enumerate(seen.cells):
        for cell in line:
            if cell is not None:
                rows_of.setdefault(cell[0], []).append(row)
    if len(rows_of) != 2 or min(len(v) for v in rows_of.values()) < 2:
        return None
    (one, one_rows), (other, other_rows) = sorted(rows_of.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
    # Facing each other from their ends: every piece of the top side above every piece of the bottom side, with at
    # least one empty row between.
    if max(one_rows) + 1 >= min(other_rows):
        return None
    if min(one_rows) > lattice.rows // 3 or max(other_rows) < lattice.rows - 1 - lattice.rows // 3:
        return None
    seat = Seat(lattice=lattice, looks=looks, her_seen_side=other, rows=lattice.rows, columns=lattice.columns,
                measured_on=tuple(np.asarray(picture).shape[:2]))
    seat.start = seat.as_rules(seen)
    # Nothing is marked on a board at its start: each piece is drawn here as it is drawn under any mark later.
    looks.learn_drawings(picture, lattice, seen)
    return seat


def a_start_known_again(picture: Any, looks: Looks, learned: HowThePiecesMove) -> Seat | None:
    """Refresh the visual templates on a grid whose complete opening position matches the retained kinds."""
    from core.agency.how_the_pieces_move import turned_round_from
    from core.cognition.the_same_start_under_other_names import the_same_start

    opening = learned.start
    turned = turned_round_from(opening, learned.rows, learned.columns)
    for detect in (squares_of_one_ground, _ruled_by_its_period):
        grid = detect(picture)
        if grid is None or (grid.rows, grid.columns) != (learned.rows, learned.columns):
            continue
        current = Looks(before=list(looks.kinds), cut_before=looks.cut, drawn_also=dict(looks.drawn_also))
        seat = a_board_of_two_sides_at_its_start(picture, current, lattice=grid)
        if seat is not None and (seat.start == opening or seat.start == turned):
            return seat
        fresh = a_board_of_two_sides_at_its_start(picture, lattice=grid)
        if fresh is None or any(kind is None for _, kind in fresh.start.values()):
            continue
        options = []
        for expected in (opening, turned):
            names = the_same_start(fresh.start, expected)
            if not names or not all(k is not None and str(k).isdecimal() for k in (*names, *names.values())):
                continue
            mapping = {int(new): int(old) for new, old in names.items()}
            if not all(new < len(fresh.looks.kinds) and old < len(looks.kinds) for new, old in mapping.items()):
                continue
            options.append((fresh.looks.resemblance_when_named(looks, mapping), mapping, expected))
        options.sort(key=lambda option: option[0])
        if not options or (len(options) > 1 and options[0][1] != options[1][1]
                           and options[1][0] - options[0][0] <= max(fresh.looks.cut, looks.cut) / 4):
            continue
        distance, mapping, expected = options[0]
        if distance > max(fresh.looks.cut, looks.cut):
            continue
        rebound = fresh.looks.named_for_the_opening(looks, mapping)
        checked = a_board_of_two_sides_at_its_start(picture, rebound, lattice=grid)
        if checked is not None and checked.start == expected:
            return checked
    return None


def _square_named(square: tuple[int, int], first_is_hers: bool, rows: int, columns: int) -> str:
    """A square as players of a board name it: its column lettered from the left of the side that went first, its row
    numbered from that side's back row."""
    row, column = square
    if not first_is_hers:
        row, column = rows - 1 - row, columns - 1 - column
    return f"{'abcdefghijklmnopqrstuvwxyz'[column]}{row + 1}"


def _owned(what: str, whose: str) -> str:
    """A piece's description as one side's: "the piece that leaps" becomes "my piece that leaps", and "a piece I
    haven't seen move" becomes "a piece of mine I haven't seen move", since "my a piece" is no English."""
    if what.startswith("the "):
        return f"{whose} {what.removeprefix('the ')}"
    if what.startswith("a "):
        noun, _, rest = what.removeprefix("a ").partition(" ")
        return f"a {noun} of {'mine' if whose == 'my' else 'theirs'} {rest}".rstrip()
    return f"{whose} {what}"


def _names_read_since(seat: Any, learned: HowThePiecesMove) -> None:
    """Names read of her kinds since she last looked, taken into her record: first as their drawings are read, then by
    what is written of how each goes, both of which stand over what her eyes said, then as her eyes read what is still
    unnamed."""
    if drawn := getattr(seat, "drawn_opening_labels", {}):
        learned.names_observed_at(seat.start, drawn, preserve_existing=True, by="drawn like", outranks=("told apart",))
        seat.drawn_opening_labels = {}
    if written := getattr(seat, "written_opening_labels", {}):
        learned.names_observed_at(seat.start, written, preserve_existing=True, by="goes as written",
                                  outranks=("told apart",))
        seat.written_opening_labels = {}
    if seen := getattr(seat, "visual_opening_labels", {}):
        learned.names_observed_at(seat.start, seen, preserve_existing=True, by="told apart")
        seat.visual_opening_labels = {}


def said_of_a_move(family: Family, position: Position, move: Move, learned: HowThePiecesMove, first_is_hers: bool,
                   *, whose: str = "my") -> str:
    """A move in words: what moved, from where to where, what it took, what it became, whether it now attacks the
    royal piece. A kind is called by its name where she has one, else by what she has seen it do."""
    others = "their" if whose == "my" else "my"

    def named(square: tuple[int, int]) -> str:
        return _square_named(square, first_is_hers, family.rows, family.columns)

    def kind_named(letter: str) -> str:
        return family.kinds[letter].name if letter in family.kinds and family.kinds[letter].name else \
            learned.what_it_does(letter)

    _side, letter = position.cells[move.start]
    words = f"{_owned(kind_named(letter), whose)} from {named(move.start)} to {named(move.end)}"
    if move.partner is not None:
        words += f", crossing with {_owned(kind_named(position.cells[move.partner[0]][1]), whose)}"
    if move.taken_at is not None and move.taken_at in position.cells:
        words += f", taking {_owned(kind_named(position.cells[move.taken_at][1]), others)}"
    if move.becomes:
        words += f", which becomes {kind_named(move.becomes)}"
    if any(k.royal for k in family.kinds.values()):
        made = after(family, position, move)
        if in_check(family, made, made.turn):
            royal = next((kind for side, kind in made.cells.values() if side == made.turn and family.kinds[kind].royal), "")
            called = family.kinds[royal].name if royal else ""
            words += f", attacking {_owned(called or 'the piece that must be kept safe', others)}"
    return words


def _how_it_stands(found: Any, weights: Any, start: dict | None = None) -> str:
    """How the position stands, in what her commonest piece is worth: the kind she has most of at the start. A kind
    rehearsal finds worth next to nothing made "of my least piece" a unit of nothing: LIVE 21 November 2026, "I judge
    myself behind by about 48.1 of my least piece"."""
    if getattr(found, "mate", False):
        side = "for me" if found.score > 0 else "for them"
        return f"My current model predicts a forced win {side}"
    worth = dict(weights.worth) if weights else {}
    unit, noun = _her_unit(worth, start)
    ahead = found.score / unit
    if abs(ahead) < 0.3:
        return "It looks about even"
    return f"I judge myself {'ahead' if ahead > 0 else 'behind'} by about {abs(ahead):.1f} of {noun}"


def _her_unit(worth: dict, start: dict | None) -> tuple[float, str]:
    """What she counts worth in, and what she calls it: her commonest piece at the start, or a middling one."""
    mine = [kind for side, kind in (start or {}).values() if side == FIRST]
    commonest = max(set(mine), key=mine.count) if mine else ""
    unit = worth.get(commonest, 0.0)
    if unit > 0:
        return unit, "my commonest piece"
    positive = sorted(w for w in worth.values() if w > 0)
    return (positive[len(positive) // 2], "a middling piece of mine") if positive else (100.0, "a piece")


def _the_areas(game: _Game, family: Family, weights: Any) -> Any:
    """The board read area by area (core/agency/what_each_area_of_a_board_comes_to.py): each fight alone, two moves
    deep, played as one game, and her moves that keep everything but weaken her told apart by her whole judgement. None
    where it cannot be read."""
    from core.agency.what_each_area_of_a_board_comes_to import read_board

    try:
        return read_board(family, game.believed, dict(weights.worth) if weights else {}, plies=2, weights=weights)
    # not a failure: a board her rules cannot read area by area is played by her search alone.
    except (KeyError, ValueError, TypeError) as why:
        logger.info("the board was not read area by area: %s", why)
        return None


def _decided_with_no_look(game: _Game, family: Family, legal: list[Move], set_aside: list[Move],
                          ready: Any, endings: Any) -> tuple[Any, Any]:
    """What decides her move before any look, and an answer worked out earlier for a look to check. Her only move
    is made without weighing (core/cognition/when_the_situation_decides.py); an ending she has worked out to the end,
    won or lost, under the rules she plays by, is answered from every situation that can follow
    (core/agency/what_a_small_ending_comes_to.py); a situation she worked out ahead, among the choices it offers her
    now, is answered from what she worked out (core/agency/thinking_before_it_comes.py), where it was certified, and
    her clock keeps the time. Else her answer worked out ahead, or on their time to the move they made, is a hint her
    look checks. None for what decides where nothing does; once a move has been refused, none of these."""
    from core.agency.searching_by_kind import Found
    from core.cognition.when_the_situation_decides import nothing_to_decide

    left = [m for m in legal if m not in set_aside]
    only = nothing_to_decide(left) if not set_aside else None
    if ready is None and not set_aside:
        ready = _answer_worked_out_on_their_time(game, family, legal)
    ended = worked_to_the_end(endings, family, game.believed, left) if endings else None
    if only is not None:
        return Found(only, 0, 0, 0, [only], by="the only move"), ready
    if ended is not None:
        return Found(ended, 0, 0, 0, [ended], by="worked out to the end"), ready
    if ready is not None and ready.by == "worked out ahead":
        return ready, ready
    return None, ready


def _reopened_for_the_board(family: Family, position: Position, endings: dict | None, proof_record: str) -> dict:
    """The ending proof kept for the pieces on a board of no more than eight, opened from its pages
    (core/agency/retained_ending_proofs.py), where her endings hold none that stands under her rules. Empty where
    there is none, or no record to keep one. A turn at a board and a turn in her head both begin with it."""
    material = tuple(sorted(position.cells.values()))
    if not proof_record or not 0 < len(material) <= 8:
        return {}
    from core.agency.retained_ending_proofs import retained_endings
    from core.agency.what_a_small_ending_comes_to import _stands

    if _stands((endings or {}).get(material), family) is not None:
        return {}
    return retained_endings(family, pieces=material)


def _move_from_retained_policy(
    record: str, family: Family, position: Position, legal: list[Move],
) -> Any:
    from core.agency.finite_board_proof import prove_finite_board
    from core.agency.searching_by_kind import Found
    from core.agency.what_a_small_ending_comes_to import has_speculative_movements, the_ending_of

    material = the_ending_of(position)
    if has_speculative_movements(family, material):
        return None
    proof = prove_finite_board(family, position, max_positions=192, max_histories=512, record=record, replay_only=True)
    if proof["status"] != "proved":
        return None
    policy = [Move(**row) for row in proof["policy"].get("0", []) if "start" in row]
    chosen = next((move for move in policy if move in legal), None)
    if chosen is None:
        return None
    return Found(chosen, 0, 0, 0, [chosen], by="replayed board policy",
                 accounting={"receipt_sha256": proof["receipt_sha256"]})


def _a_glance_at_each(family: Family, position: Position, legal: list[Move], set_aside: list[Move], weights: Any,
                      earlier: list[Position]) -> Any:
    """Her move where her turn has no time left for a look: her search held to one look at each move her rules leave
    her, with no time of its own. Her compiled search counts positions in steps of 1,024 and has judged every move by
    then, in about 10 ms (measured 8 December 2026 on 25 positions of her games against Stockfish). None where her
    rules leave her no move the game has not refused, and what the game offers decides.

    LIVE 6 December 2026, a look with no time left made the first move the game offered, a pawn's step, and she was
    mated at once; a glance at each move takes the piece that would have given the mate."""
    from core.agency.searching_by_kind import search

    aside = set(set_aside)
    left = [move for move in legal if move not in aside]
    if not left:
        return None
    found = search(family, position, seconds=0.0, nodes=len(left), weights=weights, earlier=earlier,
                   set_aside=list(set_aside), threads=1, wary=FIRST)
    return replace(found, by="a glance at each move") if found.move is not None else None


def _expected_with_the_areas(game: _Game, areas: Any) -> dict | None:
    """What she expects of them at their turns, for her search to look at first: the moves they have made, as shares of
    all they have made, beside the moves that would cost her most in the areas of the board, as shares of what all
    those would cost. Each counts half where both are known."""
    theirs = sum(game.they_went.values())
    made = {went: n / theirs for went, n in game.they_went.items()} if theirs else {}
    hurts = [threat for threat in (areas.threats if areas is not None else ()) if threat.costs_her > 0]
    cost = sum(threat.costs_her for threat in hurts)
    feared: dict = {}
    for threat in hurts:
        key = (threat.act.start, threat.act.end)
        feared[key] = feared.get(key, 0.0) + threat.costs_her / cost
    if not made and not feared:
        return None
    if not made or not feared:
        return made or feared
    return {key: (made.get(key, 0.0) + feared.get(key, 0.0)) / 2 for key in set(made) | set(feared)}


def _the_areas_said(game: _Game, family: Family, areas: Any, weights: Any) -> str:
    """What the areas say, in a sentence: the fight that most needs a move, and the worst they could do to her."""
    if areas is None:
        return ""
    unit, noun = _her_unit(dict(weights.worth) if weights else {}, game.learned.start)
    said = []
    hottest = max(areas.readings, key=lambda reading: reading.urgency, default=None)
    if hottest is not None and hottest.urgency * 2 / unit >= 0.5:
        mine = [sq for sq in hottest.part if game.believed.cells.get(sq, (None,))[0] == FIRST]
        if mine:
            biggest = max(mine, key=lambda sq: weights.worth.get(game.believed.cells[sq][1], 0.0) if weights else 0.0)
            what = family.kinds[game.believed.cells[biggest][1]].name or game.learned.what_it_does(
                game.believed.cells[biggest][1])
            said.append(f"The fight around {_owned(what, 'my')} on "
                        f"{_square_named(biggest, game.first_is_hers, family.rows, family.columns)} is the one that most "
                        f"needs a move: whoever moves there first gains about {hottest.urgency * 2 / unit:.1f} of {noun}")
    worst = next(iter(areas.threats), None)
    if worst is not None and worst.costs_her / unit >= 0.5:
        said.append("left alone, the worst they could do is "
                    + said_of_a_move(family, game.believed.__class__(cells=game.believed.cells, turn=1 - FIRST,
                                                                     unmoved=game.believed.unmoved,
                                                                     passable=game.believed.passable),
                                     worst.act, game.learned, game.first_is_hers, whose="their")
                    + f", costing me about {worst.costs_her / unit:.1f}")
    if game.their_areas:
        going = _where_they_are_going(game)
        if going:
            said.append(going)
    if not said:
        return ""
    sentence = "; ".join(said)
    return sentence[0].upper() + sentence[1:] + "."


def _what_it_came_at(game: _Game, family: Family, move: Move) -> str:
    """The piece of hers their move came at, in words: the one she holds worth most in the area of the board the moved
    piece went to (core/agency/what_each_area_of_a_board_comes_to.py); "" where none of hers is there."""
    from core.agency.what_each_area_of_a_board_comes_to import area_of, areas_of

    try:
        made = after(family, game.believed, move)
        area = area_of(areas_of(family, made), move.end) or frozenset()
    # not a failure: a move her rules cannot follow comes at nothing she can name.
    except (KeyError, ValueError, TypeError):
        return ""
    worth = game.weights_seen or {}
    mine = [sq for sq in area if made.cells.get(sq, (None,))[0] == FIRST]
    if not mine:
        return ""
    biggest = max(mine, key=lambda sq: worth.get(made.cells[sq][1], 0.0))
    letter = made.cells[biggest][1]
    what = family.kinds[letter].name if letter in family.kinds and family.kinds[letter].name else \
        game.learned.what_it_does(letter)
    return f"{_owned(what, 'my')} on {_square_named(biggest, game.first_is_hers, family.rows, family.columns)}"


def _where_they_are_going(game: _Game) -> str:
    """Where their recent moves keep going, as the piece of hers they keep coming at: said once they have come at the
    same one in most of their last moves."""
    from core.cognition.what_each_area_comes_to import where_they_work

    recent = game.their_areas[-3:]
    going = where_they_work(recent, (), ())
    if len(recent) >= 3 and going and going[0][1] > 0.5:
        return f"they keep coming at {going[0][0]}"
    return ""


def _looks_on_its_grid(seat: Seat, look: Look) -> Look:
    """``look``, with the board's squares found again wherever the picture has changed size: a window drawn larger or
    smaller draws its board elsewhere in it, at another size. No picture while the board is not to be found in it, as
    while the window is still being drawn at its new size.

    LIVE 21 December 2026 the squares measured as she sat down were read for the whole game, whatever became of the
    window."""
    async def looked() -> Any:
        picture = await look()
        if picture is None:
            return None
        size = tuple(picture.shape[:2])
        if seat.measured_on is None:
            seat.measured_on = size
        if size == seat.measured_on:
            return picture
        for found_by in (squares_of_one_ground, _ruled_by_its_period):
            lattice = await _in_her_games_thread(found_by, picture)
            if lattice is not None and (lattice.rows, lattice.columns) == (seat.rows, seat.columns):
                logger.info("the window is drawn at another size, %s then and %s now: its board is at %s",
                            seat.measured_on, size, lattice)
                seat.lattice, seat.measured_on = lattice, size
                return picture
        return None

    return looked


async def _seen_still(seat: Seat, look: Look, *, within_s: float | None = None) -> tuple[Any, PiecesSeen] | None:
    """The board once it has stood still: two pictures that read the same, the second as long after the first as
    changes on this board have kept going. A change watched to its end is learned from. LIVE 21 November 2026, game
    16, seeing each of their moves stand still took 0.6 s of her clock, every turn. None where no picture can be
    taken, or the board did not stand still within ``within_s`` (SETTLES_WITHIN_S): what kept it from standing still
    is said, so that a board that would not settle can be told from one that went."""
    within_s = SETTLES_WITHIN_S if within_s is None else within_s
    # Standing still is two readings alike: a wait that cannot hold two looks can never see it. Two looks are taken
    # however long one takes (the loop below): LIVE 5 December 2026 a look took most of the 3 s a move was given to
    # show, and "the board did not stand still in 3 s: 1 look(s)" three moves in a row.
    within_s = max(within_s, 2 * seat.settles.wait() + 0.3)
    last = ""
    began = monotonic_time()
    first_change: float | None = None
    last_change = 0.0
    landed = False
    unread, looks = 0, 0
    before_cells: list | None = None
    changing: dict[tuple[int, int], int] = {}

    def time_up() -> bool:
        # The time is up before a wait, not after it: a wait is always followed by the look it waits for. LIVE 7
        # December 2026 her Bxf6 was taken and answered at once; looks of 0.2 s each and a wait of 2.9 s left the
        # board unseen after its last wait, and the move was given up as unconfirmed with the answer in plain view.
        return looks >= 2 and monotonic_time() - began >= within_s

    while True:
        picture = await look()
        if picture is None:
            return None
        looks += 1
        seen = seat.looks.read(picture, seat.lattice, settled=True)
        if seen is None:
            unread += 1
            lattice = squares_of_one_ground(picture)
            if lattice is not None:
                seat.lattice = lattice
            if time_up():
                break
            await asyncio.sleep(0.3)
            continue
        said = seen.says()
        if said == last:
            if first_change is not None:
                seat.settles.watched(last_change - first_change)
            elif landed:
                seat.settles.watched(0.0)
            seat.last_still = said
            return picture, seen
        if before_cells is not None:
            for r, row in enumerate(seen.cells):
                for c, cell in enumerate(row):
                    if r < len(before_cells) and c < len(before_cells[r]) and before_cells[r][c] != cell:
                        changing[(r, c)] = changing.get((r, c), 0) + 1
        before_cells = seen.cells
        # A reading that differs from the one before it, or from the board as it last stood still, is a change seen.
        # LIVE 22 November 2026 her wait never learned: each of their moves came between her looks, and only a
        # change seen within one wait was counted. Only two looks of this wait say how long a change kept going: one
        # that differs from the board as it last stood still says a change landed before the wait began, and nothing
        # of how long it took. LIVE 7 December 2026 her own move, made before the wait, and their answer a few seconds
        # later were counted as one change lasting the whole wait between looks; the wait is the longest change of
        # the last eight, so each such pair lengthened it, from 0.5 s to about 5 s, and each of their moves took her a
        # median 6.4 s to see.
        if last and said != last:
            now = monotonic_time()
            first_change = now if first_change is None else first_change
            last_change = now
        elif not last and seat.last_still and said != seat.last_still:
            landed = True
        last = said
        if time_up():
            break
        await asyncio.sleep(seat.settles.wait())
    most = sorted(changing.items(), key=lambda item: -item[1])[:8]
    logger.info("the board did not stand still in %.0f s: %d look(s), %d not read as a board, squares that kept "
                "changing (row, column: times) %s", within_s, looks, unread, most)
    return None


def _marked(seat: Seat, before: Any, now: Any, picked: tuple[int, int] | None) -> set[tuple[int, int]]:
    """The squares the game marked between two pictures: where enough of a square's pixels changed. The square picked
    up is left out; it is marked as picked, not offered."""
    marked: set[tuple[int, int]] = set()
    lattice = seat.lattice
    for row in range(lattice.rows):
        for column in range(lattice.columns):
            square = seat.rules_square(row, column)
            if square == picked:
                continue
            a = lattice.square(before, row, column)
            b = lattice.square(now, row, column)
            if a.shape != b.shape or a.size == 0:
                continue
            changed = np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16)).max(axis=2) > 30
            if changed.mean() >= MARKED_SHARE:
                marked.add(square)
    return marked


#: How many more looks an answer is read again for, at most, before a display still changing is taken to say nothing.
READS_TO_SETTLE = 3


async def _offers_for(seat: Seat, look: Look, click: Click, picture: Any, square: tuple[int, int]) -> set | None:
    """Pick the piece on ``square`` up, see which squares the game marks, and put it down again: None where the board
    gave no answer that can be read.

    An answer is read from the board as it was, and once it holds still. LIVE 23 November 2026, game 31: of 55 answers
    read, 31 squares were ones the game never offered, most of them the marks of the piece looked at before (her king
    on f1 "offered" a2, c2, b3 and a4, the squares of the piece she had just put down). A piece not put down, or a
    display not yet changed, was read as the next piece's answer, and her rules learned ways no piece has."""
    if not await _as_it_was(seat, look, picture):
        # Another piece's marks are still showing: put it down on a square the game marks nothing on (a marked square
        # would be a move), and read nothing until the board is as it was.
        now = await look()
        showing = _marked(seat, picture, now, None) if now is not None and now.shape == picture.shape else set()
        if not showing or not await _put_down(seat, look, click, picture, square, showing, picked=False):
            # Why a piece was not picked up is said, as what it offered is: LIVE 7 December 2026, her moves refused
            # in check, she ended the game unconfirmed without once picking up her king, the one piece that could
            # move, and nothing said why.
            logger.info("the piece on %s was not picked up: the board is not as it was at the start of her turn, "
                        "and %s", square, "no square on it is marked" if not showing else
                        f"the {len(showing)} square(s) marked on it would not clear")
            return None
    if await click(*seat.centre_share(square, picture)) is False:
        logger.info("the piece on %s was not picked up: the press was not sent", square)
        return None
    await asyncio.sleep(OFFERS_SHOW_S)
    marked_picture = await look()
    if marked_picture is None or marked_picture.shape != picture.shape:
        await _put_down(seat, look, click, picture, square, set())
        logger.info("the piece on %s was picked up and the board could not be seen after", square)
        return None
    marked = _marked(seat, picture, marked_picture, square)
    for _ in range(READS_TO_SETTLE):
        # Read again: the same answer twice is the game's, a changing one is still arriving.
        await asyncio.sleep(OFFERS_SHOW_S / 2)
        again = await look()
        if again is None or again.shape != picture.shape:
            continue
        settled = _marked(seat, picture, again, square)
        if settled == marked:
            break
        marked = settled
    else:
        await _put_down(seat, look, click, picture, square, marked)
        logger.info("the answer for the piece on %s did not hold still; read as nothing", square)
        return None
    if await _put_down(seat, look, click, picture, square, marked):
        return marked
    logger.info("the piece on %s, picked up (%d square(s) marked), would not go down again; read as nothing", square,
                len(marked))
    return None


async def _offers_for_a_move(seat: Seat, look: Look, click: Click, picture: Any, move: Move, *,
                             spares_s: float = float("inf")) -> set | None:
    """Where the game lets the piece ``move`` moves go, asked a second time before it is believed that it may not go
    where ``move`` has it going: None where the last answer could not be read.

    One answer is too little to give up a move a whole look has settled on. A press can do no more than bring a window
    forward, and what is read then is a piece that may go nowhere. LIVE 18 December 2026, eleven moves into a game
    against Stockfish at full strength, a legal move found by four minutes' look was given up on one such answer.

    Asking again takes time, and ``spares_s`` is the most it may: on her clock, what the look that found ``move`` took,
    for a quick look is sooner done over than checked. The first answer says how long asking takes."""
    began = monotonic_time()
    squares = await _offers_for(seat, look, click, picture, move.start)
    if squares is None or _landing(move) in squares or monotonic_time() - began >= spares_s:
        return squares
    again = await _offers_for(seat, look, click, picture, move.start)
    logger.info("the piece on %s was not offered %s, with %d square(s) marked; asked again, %s", move.start,
                _landing(move), len(squares), "it gave no answer that can be read" if again is None else
                f"it was offered it, with {len(again)} marked" if _landing(move) in again else
                f"nor was it, with {len(again)} marked")
    return again


async def _put_down(seat: Seat, look: Look, click: Click, picture: Any, square: tuple[int, int],
                    marked: set[tuple[int, int]], *, picked: bool = True) -> bool:
    """Put a piece picked up down again, and see the board as it was before. A second click on it puts it down in some
    applications and leaves it picked up in others, where a click may begin a drag; there, a click on an empty square
    the game did not mark puts it down. Left picked up, its marks are read as the next piece's offers. With ``picked``
    False, the piece held is not the one on ``square``, and only the click away is tried."""
    if picked:
        await click(*seat.centre_share(square, picture))
        await asyncio.sleep(OFFERS_SHOW_S)
        if await _as_it_was(seat, look, picture):
            return True
    seen = seat.looks.read(picture, seat.lattice, settled=True)
    occupied = set(seat.as_rules(seen)) if seen is not None else set()
    empty = [sq for sq in (seat.rules_square(r, c) for r in range(seat.rows) for c in range(seat.columns))
             if sq not in occupied and sq not in marked and sq != square]
    if not empty:
        return False
    # The empty square furthest from the piece: the least likely to be anything the piece could be meant to do.
    away = max(empty, key=lambda sq: abs(sq[0] - square[0]) + abs(sq[1] - square[1]))
    await click(*seat.centre_share(away, picture))
    await asyncio.sleep(OFFERS_SHOW_S)
    put = await _as_it_was(seat, look, picture)
    if not put:
        logger.info("a piece picked up on %s would not be put down again", square)
    return put


async def _as_it_was(seat: Seat, look: Look, picture: Any) -> bool:
    now = await look()
    return now is not None and now.shape == picture.shape and not _marked(seat, picture, now, None)


async def _the_same_board_drawn_anew(seat: Seat, look: Look, picture: Any, game: _Game) -> Any:
    """The board as it is drawn now, where its window has changed size since ``picture`` and it stands as she holds it:
    what she worked out from it holds, and only where to press has changed. None otherwise.

    Without it a look finished as the window was resized was let go, and the turn begun again had spent its time: the
    move it made was the best at a glance."""
    now = await look()
    if now is None or now.shape == picture.shape:
        return None
    still = await _seen_still(seat, look)
    if still is None or still[0].shape == picture.shape:
        return None
    return still[0] if _matches_position(seat, still[1], game, game.believed, reply=False) else None


@dataclass
class _Game:
    learned: HowThePiecesMove
    believed: Position
    earlier: list[Position] = field(default_factory=list)
    #: The last move followed, whose piece may show on the square it came to what the move made of it.
    last_followed: Move | None = None
    #: A piece read as another kind on the square it came to: (square, the kind it was, the kind it was read as, the
    #: moves followed by then), learned only once it still shows so after a move since; a mark goes before then.
    becoming: tuple | None = None
    first_is_hers: bool = True
    #: Whether she waits for a first move of theirs that her record says is theirs to make, and she has made none.
    waits_for_their_first: bool = False
    made: int = 0
    theirs: int = 0
    #: Since when she has waited on the other side, and the longest it has taken to answer.
    waiting_since: float = field(default_factory=monotonic_time)
    longest_answer_s: float = 0.0
    #: The wait the window was last looked at in for how the game stands, how often it was looked at in it, and how
    #: the game stands by her rules in that wait ("" while it goes on).
    asked_in_wait: float = -1.0
    asks_in_wait: int = 0
    over_by_her_rules: str = ""
    #: What her mind said the last time it was asked whether the game had ended, for what comes of it to tell.
    heard_of_the_end: Any = None
    #: When the board last stood still for her to read.
    #: What her hands cost on her clock this game, measured: picking a piece up to see its offers, and making a move
    #: and seeing it shown. Each is the mean of the times taken, with how many there were.
    probe_s: float = 0.0
    probes_timed: int = 0
    finish_s: float = 0.0
    finishes_timed: int = 0
    #: Every move seen made, hers and theirs, as the board's players write one down: "g1-f3", "e4xd5".
    played: list[str] = field(default_factory=list)
    #: When she last saw a move of theirs made: from then her clock runs, though her turn has not begun.
    their_move_seen_at: float = 0.0
    #: When the last of their moves seen was followed in her model: what came between it and the move seen is
    #: following it, and what came after, everything else before her turn began.
    their_move_followed_at: float = 0.0
    #: The part of her clock the last turn she could read it took: what a turn whose clock she cannot read is given.
    last_share: float = 0.0
    #: Her clock as her own count keeps it, as it shows while it stands (core/cognition/keeping_her_own_count.py), and
    #: whether she has read it already while this wait for their answer lasts.
    count: KeptCount = field(default_factory=KeptCount)
    read_this_wait: bool = False
    #: How long a reading of her clock has taken, at most, this game.
    read_s: float = 0.0
    #: How many of her moves her rules have earned between looks at what the game offers before she moves
    #: (core/cognition/how_far_to_go_before_looking.py), and how many she has made since the last look.
    far: HowFarToGo = field(default_factory=HowFarToGo)
    unlooked: int = 0
    #: What she has played at a position before and seen go wrong, kept with the board (WhatFailedWhere); and this
    #: game's turns she searched: where she stood, what she played, and how she judged it.
    went_wrong: WhatFailedWhere = field(default_factory=WhatFailedWhere)
    #: What the other side answered in each position she has met, and her look on their time at what she expects next.
    they_answered: WhatTheyAnsweredWhere = field(default_factory=WhatTheyAnsweredWhere)
    #: The moves the other side has made this game, by their squares, and how often: her search tries them early at
    #: their turns, where they could make them again.
    they_went: dict[tuple[tuple[int, int], tuple[int, int]], int] = field(default_factory=dict)
    #: What each of their moves came at: the piece of hers in the area of the board it went to (in words), latest last.
    their_areas: list[str] = field(default_factory=list)
    #: What she holds each kind worth, as her last look used it, for saying which of her pieces a fight is about.
    weights_seen: dict[str, float] = field(default_factory=dict)
    #: What each side can do from the position she left them, worked out on their time: the position's key, and the
    #: work under way or done (core/agency/what_each_area_of_a_board_comes_to.py ``possible_on_a_board``).
    mapping: tuple[Any, Any] | None = None
    #: How many moves deep the answer she is playing was worked out on their time.
    counter_deep: int = 0
    #: The kind of choice the board read area by area made, where she is playing it ("wait" or "neutral"), and whether
    #: she can wait longer than they can.
    area_kind: str = ""
    area_outlasts: bool | None = None
    #: Her moves as the game took them: proposed, attempted, and made or refused (core/agency/what_she_did.py).
    did: WhatSheDid = field(default_factory=WhatSheDid)
    #: Moves she made by hand that the board did not show made, each with the position and rules it was tried under:
    #: kept from what she learns until the game is seen taking a move after them. A board that has stopped taking
    #: anything has not refused the move; her hands did not reach it. LIVE 24 November 2026 the board stopped taking
    #: her moves at move 14, d2-d3 (legal) was learned as no move of a pawn's, and every piece picked up after it
    #: offered nothing.
    untaken: list[tuple[Any, Move, Any]] = field(default_factory=list)
    #: Pieces she picked up that the board offered nothing, held the same way: position, square, rules.
    unshown: list[tuple[Any, Any, Any]] = field(default_factory=list)
    #: What her judgements of this board have gone on to come to (core/cognition/how_far_her_judgement_holds.py).
    held: HowFarItHolds = field(default_factory=HowFarItHolds)
    pondering: Pondering = field(default_factory=Pondering)
    judged: list[tuple[str, str, int]] = field(default_factory=list)
    #: Her judgements of this game as it goes, each turn's against the rest (core/agency/her_judgement_as_it_goes.py).
    judgement: Any = None
    judged_position: str = ""
    #: Which game it is, the same one when it is taken up again.
    instance: str = ""
    #: Whether she put the game down, hers and owed to nobody, for something else.
    put_down: bool = False
    #: Whether she is back from something else she went off to while the game waited: she looks before she moves.
    back: bool = False
    #: The reply her search expects to her last move, the position it leads to, and the rules it was found by; whether
    #: the reply came is counted, foreseen of foreseeable.
    expected: tuple[Move, Position, Family] | None = None
    #: Their strongest answer as her search found it, where it is not the one she expects of them.
    also_expected: tuple[Move, Position, Family] | None = None
    foreseen: int = 0
    foreseeable: int = 0
    #: Where each turn of the game goes to be felt and, where saying it is worth more than quiet, said
    #: (core/together/as_it_goes.py): given what her systems hold of the turn, and nothing of her model's.
    goes: Callable[..., None] | None = None
    #: Her chance of the game as she judged it at her last move, and what they did since, in her systems' words.
    chance_was: float | None = None
    their_last: dict[str, Any] = field(default_factory=dict)
    #: Whether her look at the decision she made last was far more unsteady than her looks in this game have been
    #: (core/agency/her_judgement_as_it_goes.py); None where it was not read.
    hard: bool | None = None
    #: Whether her judgement at that decision moved, either way, far more than it has at one turn in this game.
    moved_far: bool = False
    #: The moves followed from the board when it was last read changed, in order: what explained it; and how many
    #: positions her record held before them, with the one they were followed from.
    followed_last: list[Move] = field(default_factory=list)
    followed_from: tuple[int, int, Position] | None = None
    #: The move of hers the board showed made when those were followed, where it did.
    followed_sent: Move | None = None
    #: A look her rules outweighed, by the square it is on: the piece she holds there, and the kind it was read as
    #: (``_what_her_rules_outweigh``). Read so again while that piece stands there, it is read as unread.
    outweighed: dict[tuple[int, int], tuple[tuple[int, str], str]] = field(default_factory=dict)
    #: What ``most_each_can_have`` last came to: the board it was read for, how many boards led to it, and the counts.
    most: tuple[Position, int, Counter] | None = None
    #: How long each of their answers took.
    answers_s: list[float] = field(default_factory=list)
    #: What each of her turns took besides thinking: seeing their move, learning, and making hers.
    handling_s: list[float] = field(default_factory=list)
    #: The moves she expected the game to take when her first turn was timed: what a paced game's time is shared over.
    expected_moves: int = 0
    #: Whether her turn's time comes from a clock the game shows. Where it comes from her own pace, or from what is
    #: left before the task's end, it is a share she set herself, and a look may give it back (``_looks_unhurried``).
    clock_shown: bool = False

    def start_still_unconfirmed(self, now: float) -> bool:
        """Whether a board that has never answered has exhausted its start wait."""
        return self.theirs == 0 and now - self.waiting_since > NO_ANSWER_AFTER_S

    def timed_probe(self, seconds: float) -> None:
        self.probes_timed += 1
        self.probe_s += (seconds - self.probe_s) / self.probes_timed

    def timed_finish(self, seconds: float) -> None:
        self.finishes_timed += 1
        self.finish_s += (seconds - self.finish_s) / self.finishes_timed

    def follow(self, move: Move, *, allowed: bool | None = None) -> None:
        """A move seen made: learned from, and the position taken from the board, with what the board cannot show
        (which pieces have not moved, what may be taken in passing) carried from the move."""
        if allowed is None:
            allowed = a_move_her_rules_allow(self.learned.family(), self.believed, move)
        self.learned.watched(self.believed, move, allowed=allowed)
        # A move of hers she could not see shown, seen made after all, was taken: it is not held to be learned as one
        # the game refused. LIVE 7 December 2026 her Bxf6 went unconfirmed, was followed made with its answer on the
        # next look, and was still counted against her bishop's step when the board next answered a pick-up.
        self.untaken = [(at, sent, rules) for at, sent, rules in self.untaken
                        if not (sent == move and at.key() == self.believed.key())]
        rows, columns = self.learned.rows, self.learned.columns
        self.played.append(_square_named(move.start, self.first_is_hers, rows, columns)
                           + ("x" if move.taken_at is not None else "-")
                           + _square_named(move.end, self.first_is_hers, rows, columns))
        family = self.learned.family()
        # The move itself, made on what she held: the board may already show the answer to it as well, which is
        # followed next, as its own move.
        by_rules = after(family, self.believed, move)
        self.earlier.append(self.believed)
        self.believed = by_rules
        self.last_followed = move

    def _held_as_shown_again(self, shown: dict) -> None:
        """A piece she holds as a kind its side has never surely held (``_held_by_each``), standing off its far row,
        shown now as a kind her record has seen become that one: the look she took for a change was a mark, and the
        piece is what it is shown as. LIVE 6 December 2026 her king, landing while attacked, was drawn with the game's
        glow; the attack went on over a move, and the glow was held as the king becoming a kind of its own."""
        sure = _held_by_each(self.learned)
        cells = dict(self.believed.cells)
        for square, (side, kind) in self.believed.cells.items():
            seen = shown.get(square)
            if (seen is None or seen[0] != side or seen[1] in (None, kind) or kind in sure.get(side, set())
                    or kind not in self.learned.becomes.get(seen[1], [])
                    or self.learned._row_from_its_back(side, square) == self.learned.rows - 1):
                continue
            cells[square] = (side, seen[1])
        if cells != self.believed.cells:
            self.believed = Position(cells=cells, turn=self.believed.turn, unmoved=self.believed.unmoved,
                                     passable=self.believed.passable)

    def _another_came_there(self, landed: tuple[int, int], piece: tuple[int, str], shown: dict) -> bool:
        """Whether the ``piece`` shown where the last move landed is another of its side's, come there since: one of the
        kind is gone from where it stood, and could have taken there. LIVE 13 December 2026 a piece was taken on the far
        row and its taker taken in turn before the board was read again, and the square shown the last of them taught
        her that the first becomes that kind there."""
        def gone(square: tuple[int, int]) -> bool:
            there = shown.get(square)
            return there is None or there[0] != piece[0] or there[1] not in (None, piece[1])

        left = {square for square, held in self.believed.cells.items()
                if held == piece and square != landed and gone(square)}
        if not left:
            return False
        taken_there = Position(cells={**self.believed.cells, landed: (1 - piece[0], self.believed.cells[landed][1])},
                               turn=piece[0])
        return any(move.start in left and move.end == landed for move in possible(self.learned.family(), taken_there))

    def most_each_can_have(self) -> Counter:
        """The most of each kind each side can have on the board now, by (side, kind): what it had as she sat down, less
        what has been taken of it since, and with what became another kind on its far row counted as what it became. A
        change of kind anywhere else is a look read wrong, and counts for nothing: what she believes may be mistaken in
        it, and what a side can have does not follow a mistake."""
        positions = [*self.earlier, self.believed]
        if self.most is not None and self.most[0] is self.believed and self.most[1] == len(positions):
            return self.most[2]
        can_have = Counter(positions[0].cells.values())
        for before, now in zip(positions, positions[1:]):
            had, has = Counter(before.cells.values()), Counter(now.cells.values())
            if had == has:
                continue
            for side in (FIRST, SECOND):
                gone = [held for held in (had - has).elements() if held[0] == side]
                came = [held for held in (has - had).elements() if held[0] == side]
                became = [held for held in came if any(
                    held == now.cells[square] != before.cells.get(square)
                    and self.learned._row_from_its_back(side, square) == self.learned.rows - 1 for square in now.cells)]
                if len(became) == len(came):
                    can_have.subtract(gone)
                    can_have.update(became)
        self.most = (self.believed, len(positions), can_have)
        return can_have

    def became_on_landing(self, shown: dict) -> None:
        """The piece of the last move followed, shown on the square it came to as another kind than she holds: the
        move made it that kind there. LIVE-like 22 November 2026 her man crowned on the far row was held a man, its look
        unread, because her board already had it there."""
        if self.becoming is not None:
            # A change of kind is one that lasts: learned once the piece, where it stands, still shows it after a move has
            # been made since. A mark goes with the moment it marks: the game's mark of the last move stays on its square
            # until the next move, so it passed the second look that used to be asked, and LIVE 29 November 2026 her
            # rules held that her king becomes a kind of its own ("7") where it lands. Shown again as it was, with
            # nothing moved onto it, the look was a mark and the piece is what it was: she holds it so again, rather
            # than finding a board no move explains and losing the thread. One look read wrong (a piece still arriving)
            # taught her, LIVE to 24 November 2026, that two kinds become a third that neither does.
            square, was, became, since = self.becoming
            now, held = shown.get(square), self.believed.cells.get(square)
            if held is None or now is None or held[1] != became or now[0] != held[0]:
                # The piece has gone from there, or another stands there: its look says nothing more.
                self.becoming = None
            elif now[1] == was:
                self.believed = Position(cells={**self.believed.cells, square: (held[0], was)}, turn=self.believed.turn,
                                         unmoved=self.believed.unmoved, passable=self.believed.passable)
                self.becoming = None
            elif now[1] == became and len(self.played) > since:
                self.learned.watched_becoming(was, became, self.learned._row_from_its_back(now[0], square))
                self.becoming = None
            elif now[1] is not None and now[1] != became:
                # Shown as something else again: a misreading.
                self.becoming = None
        self._held_as_shown_again(shown)
        move = self.last_followed
        if move is None:
            return
        held, seen = self.believed.cells.get(move.end), shown.get(move.end)
        if held is None or seen is None or seen[0] != held[0] or seen[1] in (None, held[1]):
            return
        if _where_it_may_have_become(self, move.end) is None:
            # Her rules make a piece another kind only on its far row: a look it lands with anywhere else is a mark.
            return
        if self._another_came_there(move.end, (held[0], seen[1]), shown):
            return
        self.becoming = (move.end, held[1], seen[1], len(self.played))
        self.believed = Position(cells={**self.believed.cells, move.end: (held[0], seen[1])}, turn=self.believed.turn,
                                 unmoved=self.believed.unmoved, passable=self.believed.passable)


@dataclass
class BoardSession:
    """A game retained between turns on the same playing surface."""

    game: _Game | None = None
    rehearsal: Any = None
    before_input: Any = None
    confirmed_move: Move | None = None
    pending: tuple[Move, int] | None = None
    checkpoint: Callable[[], Awaitable[None]] | None = None
    undertaking: dict[str, Any] = field(default_factory=dict)

    @property
    def in_progress(self) -> bool:
        return self.game is not None and bool(self.game.made or self.game.theirs or self.game.last_followed)

    async def save(self) -> None:
        if self.checkpoint is not None:
            await self.checkpoint()


async def play_pieces_by_kind(seat: Seat, look: Look, click: Click, *, seconds: float,
                              say: Callable[[str], None] | None = None, thinks_s: float = THINKS_S,
                              learned: HowThePiecesMove | None = None, rehearsal: Any = None,
                              clock: Callable[[], Awaitable[float | None]] | None = None,
                              borrow: Callable[[dict, bool], Any] | None = None,
                              went_wrong: WhatFailedWhere | None = None,
                              they_answered: WhatTheyAnsweredWhere | None = None,
                              prepared: Any = None, held: Any = None, endings: Any = None,
                              read_end: EndReading | None = None,
                              session: BoardSession | None = None,
                              still_hers: Callable[[], bool] | None = None,
                              screen_back: Callable[[], Awaitable[bool]] | None = None,
                              goes: Callable[..., None] | None = None,
                              paced_s: float | None = None, goes_on_after: bool = False,
                              against: float | None = None, practising: bool = False,
                              proof_record: str = "") -> dict[str, Any]:
    """Play the game at ``seat`` for ``seconds`` or until it ends, learning its rules as it goes, and what its pieces
    are worth by rehearsing it in her model while the other side thinks. ``clock`` reads the time she has left, where
    the game shows it. Where she has learned nothing of this board, ``borrow`` is asked, once she knows who moves first,
    for what she learned at a board that begins as this one does: its rules, its rehearsal and where she learned them,
    or None. Where supplied, ``read_end`` confirms the result from the playing surface before it is reported or
    learned from. Where ``still_hers`` says the screen is no longer hers to play on, ``screen_back`` is waited on, and
    the game goes on where it says the screen is hers again; where it says not, or is not given, the game is left there.
    ``goes`` is given each turn as her systems hold it, and how the game ended (core/together/as_it_goes.py).
    Where ``paced_s`` is given, her turns share that much time over the moves she expects the game to take, whatever
    is left of ``seconds``: a game begun within a task's budget may run past it to its own end, at one pace throughout.
    Where ``goes_on_after``, a game whose board shows no clock is kept at the end of ``seconds`` to go on from later,
    and that end gives her turns no time of its own: they keep the pace. ``against`` is how strong the other side is,
    where that is known: what her judgements and a drawn game are worth is read for it. Where ``practising``, a draw is
    worth no more than an even game (_Rehearsing.faces).
    What came of it, with what she learned and the rehearsal, for her to keep."""
    from concurrent.futures import ThreadPoolExecutor

    from core.agency.practising_between_games import at_a_board
    from core.agency.searching_by_kind import search

    prior = session.game if session is not None else None
    rehearsing = _Rehearsing((session.rehearsal if session is not None else None) or rehearsal)
    # What her eyes and hands cost, each look and each click timed: her turn's log says how long moving took, and not
    # which of the two it went on. LIVE 23 November 2026, game 21, moving took 52 s of her 194 and thinking 92.
    timed = _Timed()
    look, click = _looks_on_its_grid(seat, timed.looking(look)), timed.clicking(click)
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rehearsal")
    # Her look on their time has a thread of its own: a round of rehearsal under way does not hold it up.
    ponder_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pondering")
    # And her turns have threads of their own: what the rest of her mind has queued does not hold her move up. Her
    # turn waits on one step at a time; the second thread is for a step begun as the game was stopped.
    games_threads = ThreadPoolExecutor(max_workers=2, thread_name_prefix="her-turn")
    # And what each side can do, worked out on their time in a process of its own: in a thread it shared one lock with
    # her eyes, and slowed her looks while they thought (core/agency/what_can_happen_worked_out_apart.py).
    from core.agency.what_can_happen_worked_out_apart import worked_out_apart

    map_pool = worked_out_apart()
    # And the endings the game can still come down to, worked out to the end (core/agency/endings_on_their_time.py).
    from core.agency.endings_on_their_time import EndingsOnTheirTime

    on_their_time = EndingsOnTheirTime(endings if endings is not None else {})
    the_moves: list[str] = prior.played if prior is not None else []
    if prior is not None:
        went_wrong, they_answered = prior.went_wrong, prior.they_answered
    went_wrong = went_wrong if went_wrong is not None else WhatFailedWhere()
    they_answered = they_answered if they_answered is not None else WhatTheyAnsweredWhere()
    this = (prior.instance if prior is not None else "") or secrets.token_hex(4)
    games_threads_set = _HER_GAMES_THREADS.set((games_threads, []))
    try:
        with at_a_board():
            came = await _play(seat, look, click, seconds=seconds, say=say, thinks_s=thinks_s, learned=learned,
                               rehearsing=rehearsing, pool=pool, clock=clock, search=search, borrow=borrow,
                               the_moves=the_moves, went_wrong=went_wrong, ponder_pool=ponder_pool,
                               they_answered=they_answered, prepared=prepared, held=held, endings=endings,
                               map_pool=map_pool, read_end=read_end, session=session, still_hers=still_hers,
                               screen_back=screen_back, instance=this, goes=goes, paced_s=paced_s,
                               goes_on_after=goes_on_after, against=against, practising=practising,
                               proof_record=proof_record, on_their_time=on_their_time)
    finally:
        # Nothing worked out for this game goes on after it, however it ended.
        map_pool.stop()
        worked_out = on_their_time.close()
        pool.shutdown(wait=False, cancel_futures=True)
        ponder_pool.shutdown(wait=False, cancel_futures=True)
        _HER_GAMES_THREADS.reset(games_threads_set)
        games_threads.shutdown(wait=False, cancel_futures=True)
        room_for_a_look.let_go()
        if session is not None:
            session.rehearsal = rehearsing.rehearsal
            if session.game is not None:
                if session.confirmed_move is not None:
                    session.game.follow(session.confirmed_move)
                    session.confirmed_move = None
                    session.before_input = None
                session.game.mapping = None
                session.game.pondering = Pondering()
    if worked_out:
        # Named for the log; the endings themselves are for her record (core/skills/screen_pursuit_board_of_pieces.py).
        came["endings_worked_out"] = sorted(worked_out)
        came["endings_finished"] = worked_out
    if came.get("ended") == "resume unavailable":
        return came
    # What the game came to is what the plans she made of it came to, from -1 lost to 1 won.
    from core.agency.in_the_middle_of_something import ended as it_ended
    from core.agency.where_her_results_vary import POINTS

    ending = str(came.get("ended") or "")
    points = POINTS.get(ending)
    if points is not None or session is None or not session.in_progress:
        await it_ended(PLAYING, None if points is None else 2.0 * points - 1.0, ending, instance=this)
    came["rehearsal"] = rehearsing.rehearsal
    # Where no rehearsal of the game has begun, as in a first game of a world before her model has one, there is
    # nothing to keep where she was shown wrong beside.
    if came.get("shown_wrong") is not None and rehearsing.rehearsal is not None:
        from core.agency.where_she_was_shown_wrong import ShownWrong

        if rehearsing.rehearsal.shown_wrong is None:
            rehearsing.rehearsal.shown_wrong = ShownWrong()
        rehearsing.rehearsal.shown_wrong.shown(list(came["shown_wrong"]))
    # The game as it went, for its record: every move in order, and who moved first.
    came["the_moves"] = list(the_moves)
    came["first_was_hers"] = getattr(came.get("learned"), "first_was_hers", None)
    came["went_wrong"] = went_wrong
    came["they_answered"] = they_answered
    came["eyes_and_hands"] = timed.said()
    logger.info("her eyes and hands this game: %s", came["eyes_and_hands"])
    return came


@dataclass
class _Timed:
    """How long each look at the board and each click took her this game."""

    looks: list[float] = field(default_factory=list)
    clicks: list[float] = field(default_factory=list)

    def looking(self, look: Look) -> Look:
        async def timed() -> Any:
            began = monotonic_time()
            try:
                return await look()
            finally:
                self.looks.append(monotonic_time() - began)
        return timed

    def clicking(self, click: Click) -> Click:
        async def timed(x: float, y: float) -> bool:
            began = monotonic_time()
            try:
                return await click(x, y)
            finally:
                self.clicks.append(monotonic_time() - began)
        return timed

    def said(self) -> dict[str, Any]:
        import statistics

        def of(times: list[float]) -> dict[str, Any]:
            return {"n": len(times), "median_s": round(statistics.median(times), 3) if times else None,
                    "total_s": round(sum(times), 1)}
        return {"looks": of(self.looks), "clicks": of(self.clicks)}


@dataclass
class _Rehearsing:
    """Her rehearsal of the game in her model: the round under way, if any, and what it has earned."""

    rehearsal: Any = None
    running: Any = None
    rounds: int = 0
    #: What a drawn game is worth to her against the opponent in front of her, in her judgement's units, at the turn
    #: she is at (see plays_on): nought until her games here say otherwise.
    draw_worth: float = 0.0
    #: What her record against this opponent prices a draw at (HowFarItHolds.even_at), held no higher than level.
    draw_by_record: float = 0.0
    practising: bool = False

    def weights_to_play(self, family: Family) -> Any:
        """The weights she plays the game in front of her by: what rehearsal earned, with what a drawn game is worth
        against this opponent. Her rehearsal plays herself, an equal, and is not given it."""
        weights = self.weights_for(family)
        if not self.draw_worth:
            return weights
        return replace(weights, habits={**(weights.habits or {}), "draw_worth": float(self.draw_worth)})

    def faces(self, game: _Game, held: HowFarItHolds | None, against: float | None, practising: bool) -> None:
        """What her judgements and a drawn game are worth against a side as strong as ``against``, as her games have
        turned out: read from her record as it now stands (``held``), for a game adds to it as it ends and one she kept
        holds nothing it has not.

        ``practising``, she plays on where her record would have her take a draw. Her record is what practice is to find
        out, and a draw taken because being two ahead has come to a half keeps it at a half: LIVE 13 December 2026, ahead
        by about two against a program she had beaten two games in five, she repeated her moves until the game was drawn.

        Nor, playing, is a draw worth more to her than level, wherever her record would price it higher: she plays to
        win. LIVE 13 December 2026 she drew Stockfish at full strength three times running, and her record of sixteen
        games lost there priced a draw at 643, more than she judged any position of hers in them; in the second she
        judged herself ahead by 0.8 for 47 moves and repeated them until it was drawn. Bryan, that night: "Still take
        the winning position/the position that most costs Stockfish. To the bitter end." Against a side her record
        shows weaker, a draw stays worth less than level, as before."""
        game.held = held if held is not None else game.held
        game.held.now_against(against, self.scale())
        self.practising = practising
        self.draw_by_record = 0.0 if practising else min(0.0, game.held.even_at(self.scale()))
        self.draw_worth = self.draw_by_record

    def plays_on(self, game: _Game) -> None:
        """At a turn of hers in a game she plays to win: a draw is worth what her record holds it at, less how far her
        looks in this game have usually moved as they went deeper (HerJudgement.unsteadiness). Two judgements closer
        than that are ones her look cannot tell apart, so she takes a draw only where every other way on is judged
        worse by more than her look can tell, and plays on from a position she judges level. In practice it is left at
        nought, as faces has it."""
        if self.practising:
            return
        unsteady = list(getattr(game.judgement, "unsteadiness", None) or [])
        self.draw_worth = self.draw_by_record - (statistics.median(unsteady) if unsteady else 0.0)

    def scale(self) -> float:
        """The judgement that reads as about three chances in four in her games against herself, or nought where she
        has not measured it."""
        scales = list(getattr(getattr(self.rehearsal, "looked_at_longer", None), "scales", None) or [])
        return float(sorted(scales)[len(scales) // 2]) if scales else 0.0

    def weights_for(self, family: Family) -> Any:
        """The weights she plays by: what rehearsal earned, for the kinds it knows, and the first guess for the rest."""
        from core.agency.searching_by_kind import Weights, first_weights

        guess = first_weights(family)
        earned = self.rehearsal
        if earned is None or not earned.earned:
            return guess
        return Weights(worth={k: earned.weights.worth.get(k, guess.worth[k]) for k in family.kinds},
                       mobility={k: earned.weights.mobility.get(k, 0.0) for k in family.kinds},
                       squares={k: v for k, v in earned.weights.squares.items() if k in family.kinds},
                       tempo=earned.weights.tempo, royal_pressed=earned.weights.royal_pressed,
                       exposed={k: v for k, v in earned.weights.exposed.items() if k in family.kinds},
                       learned=getattr(earned.weights, "learned", None),
                       beyond=list(getattr(earned.weights, "beyond", None) or []),
                       emptying={k: v for k, v in (getattr(earned.weights, "emptying", None) or {}).items()
                                 if k in family.kinds},
                       habits=dict(getattr(earned.weights, "habits", None) or {}))

    def collect(self) -> None:
        if self.running is not None and self.running.done():
            try:
                self.rehearsal = self.running.result()
            except Exception as exc:  # noqa: BLE001 - a round that failed leaves what she had
                logger.info("a round of rehearsal did not finish (%s: %s)", type(exc).__name__, exc)
            self.running = None

    def start(self, pool: Any, family: Family) -> None:
        """A round in her model, where none is under way and the rules she holds move something. A game in her model
        that cannot end is judged by how it stood when it stopped (core/agency/what_a_kind_is_worth.py), so she
        rehearses from her first turn rather than once she has learned which piece must be kept safe."""
        from core.agency.what_a_kind_is_worth import rehearse

        self.collect()
        if self.running is not None or not any(kind.steps for kind in family.kinds.values()):
            return
        self.rehearsal = self.fitted_to(family)
        self.rounds += 1
        self.running = pool.submit(rehearse, family, family.the_start(), self.rehearsal, seed=self.rounds)

    def fitted_to(self, family: Family) -> Any:
        """The rehearsal for the game as she holds it now. Weights belong to the game they were fitted in: the kinds it
        begins with, and which of them it keeps safe. Where either differs, or none was recorded, it is a game she
        cannot name, and rehearsal starts again. A kind read since the start, one a piece became or a look she misread,
        is given the first guess and the rest stands. LIVE 25 November 2026 her king, glowing in check, read as a kind
        of its own, twice threw away the 143 and 147 rounds her weights were earned in; with where each kind stands
        lost, she opened 1.a4 and walked her king to f1, half a pawn to a pawn a move by Stockfish's count.

        Which kinds are kept safe is asked of the kinds the game begins with. A kind read since is no part of the game
        the weights were fitted in, and holding it safe or not changes nothing they say. LIVE 29 November 2026 her
        rules came to hold her king's look under the last move's mark safe beside her king, the 669 rounds of her
        weights were thrown away, and after twelve moves Stockfish judged her 3.8 pawns down where those weights had
        her 0.3 down (the median of twelve games each)."""
        from core.agency.what_a_kind_is_worth import a_first_rehearsal, royal_kinds

        kept = self.rehearsal
        begins_with = {kind for _side, kind in family.start.values()}
        kept_safe = getattr(kept, "royal", None)
        if (kept is not None and kept_safe is not None
                and set(kept_safe) & begins_with == set(royal_kinds(family)) & begins_with
                and begins_with <= set(kept.weights.worth)):
            if set(kept.weights.worth) != set(family.kinds):
                kept.weights = self.weights_for(family)
                # What she gathers to fit on is laid out kind by kind: what was gathered for the kinds before is not.
                kept.samples_x, kept.samples_y = [], []
            return kept
        fresh = a_first_rehearsal(family)
        if kept is not None:
            fresh.earned = []
            # How long its games run is about the game, not about the kinds she reads in it; the positions her longer
            # look searched are kept by each kind's name, and a kind read since does not unsettle them.
            fresh.lengths = list(kept.lengths)
            fresh.looked_at_longer = kept.looked_at_longer
            # Her points against the world's other player are its, not her weights': where her results there vary is
            # where she begins again. A keep on trial is not carried: the weights it would put back are of the game
            # she held before.
            fresh.results_vary = dict(getattr(kept, "results_vary", None) or {})
        return fresh

    def moves_left(self, made: int) -> int:
        """Her moves still to come, by the games she has rehearsed: half their median length, less hers so far, never
        less than half of that median again, and never fewer than she has made already: a game that has gone so many
        moves is as likely as not to go as many more."""
        lengths = list(getattr(self.rehearsal, "lengths", []) or [])
        if not lengths:
            return 0
        typical = sorted(lengths)[len(lengths) // 2] / 2
        return int(max(typical / 2, typical - made, made, 1))


async def _play(seat: Seat, look: Look, click: Click, *, seconds: float, say: Callable[[str], None] | None,
                thinks_s: float, learned: HowThePiecesMove | None, rehearsing: _Rehearsing, pool: Any,
                clock: Callable[[], Awaitable[float | None]] | None, search: Any,
                borrow: Callable[[dict, bool], Any] | None = None,
                the_moves: list[str] | None = None, went_wrong: WhatFailedWhere | None = None,
                ponder_pool: Any = None, they_answered: WhatTheyAnsweredWhere | None = None,
                prepared: Any = None, held: Any = None, endings: Any = None, map_pool: Any = None,
                read_end: EndReading | None = None, session: BoardSession | None = None,
                still_hers: Callable[[], bool] | None = None,
                screen_back: Callable[[], Awaitable[bool]] | None = None, instance: str = "",
                goes: Callable[..., None] | None = None, paced_s: float | None = None,
                goes_on_after: bool = False, against: float | None = None,
                practising: bool = False, proof_record: str = "",
                on_their_time: Any = None) -> dict[str, Any]:
    from core.agency.searching_by_kind import Found

    tell = say or (lambda _line: None)
    began = monotonic_time()
    game = session.game if session is not None else None
    if game is not None:
        rehearsing.faces(game, held, against, practising)
        still = await _seen_still(seat, look)
        if still is None:
            return {"ended": "resume unavailable", "moves": 0, "theirs": 0}
        still = await _resume_from_the_visible_board(seat, look, still, session, tell)
        if still is None:
            return {"ended": "resume unavailable", "moves": 0, "theirs": 0}
        before_input = session.before_input
        if game.believed.turn == FIRST and before_input is not None and (
                before_input.shape != still[0].shape or _marked(seat, before_input, still[0], None)):
            return {"ended": "resume unavailable", "moves": 0, "theirs": 0}
        if session.undertaking:
            from core.agency.in_the_middle_of_something import return_to_the_undertaking

            return_to_the_undertaking(PLAYING, game.instance, session.undertaking)
            session.undertaking = {}
        if read_end is not None:
            # It can have ended while she was away: given up, or a time run out, which the board does not show.
            observed = await read_end("", game.first_is_hers, since_she_left=True)
            if observed[0] in ENDINGS and observed[1]:
                return _the_end("result unconfirmed", game, tell, observed=observed)
            # Or before she left, with nothing read of it then.
            observed = await _whether_it_is_over(seat, look, click, game, read_end, until=began + seconds)
            if observed is not None:
                return _the_end("no move", game, tell, observed=observed)
        await session.save()
        tell(f"I found the same board. I'll pick up after my {game.made} confirmed moves.")
        game.waiting_since = monotonic_time()
        game.count = KeptCount()
        game.last_share = game.their_move_seen_at = 0.0
        game.read_this_wait = False
    else:
        # The start is the board as it stood when she sat down: the other side may have moved since.
        start = dict(seat.start)
        if not start:
            still = await _seen_still(seat, look)
            if still is None:
                return {"ended": "the board went out of sight", "moves": 0, "learned": learned}
            start = seat.filled(still[1], {})
        # A game already gone on is taken up as it stands, with what has not moved since it began still unmoved.
        stands, unmoved = (dict(start), frozenset(start)) if seat.gone_on is None else (
            dict(seat.stands), seat.gone_on.as_they_began)
        game = _Game(learned=learned or HowThePiecesMove.from_the_start(seat.rows, seat.columns, start),
                     believed=Position(cells=stands, turn=FIRST, unmoved=unmoved),
                     played=the_moves if the_moves is not None else [],
                     went_wrong=went_wrong if went_wrong is not None else WhatFailedWhere(),
                     they_answered=they_answered if they_answered is not None else WhatTheyAnsweredWhere(),
                     instance=instance)
        if learned is None:
            # Said of a board she has yet to learn, where it is so. LIVE 21 December 2026 it opened every one of
            # forty games of one she knew, and each run begun again said it again.
            tell("Two sides facing each other on a board. I'll take the side nearest me, find out how the pieces move by "
                 "picking them up and watching, and search my moves.")
        from core.agency.sitting_down_partway import turned_with_the_board

        # Who goes first: the other side, if it moves while she waits.
        waited = monotonic_time()
        while monotonic_time() - waited < WAITS_FOR_THE_FIRST_MOVE_S:
            now = await _seen_still(seat, look, within_s=2.0)
            if seat.opens and now is not None and _agrees(seat.as_rules(now[1]), game.believed.cells):
                # A game that begins as this one does is hers to open, by her record, and the board stands as it began.
                break
            if now is not None and not _agrees(seat.as_rules(now[1]), game.believed.cells):
                if moves_seen(Position(cells=game.believed.cells, turn=SECOND, unmoved=game.believed.unmoved),
                              seat.as_rules(now[1]), SECOND, game.learned.family()):
                    game.believed = Position(cells=game.believed.cells, turn=SECOND, unmoved=game.believed.unmoved)
                    game.first_is_hers = False
                    break
                turned = turned_with_the_board(seat, game.believed.cells, now[1], game.learned.family())
                if turned is not None:
                    start = dict(seat.start) or turned
                    if learned is None:
                        game.learned = HowThePiecesMove.from_the_start(seat.rows, seat.columns, start)
                    else:
                        game.learned.start = dict(start)
                    game.believed = Position(cells=turned, turn=FIRST,
                                             unmoved=frozenset(turned) if seat.gone_on is None else seat.gone_on.as_they_began)
                    # Whoever goes first does so on the board as it now faces her: the wait for that begins here.
                    waited = monotonic_time()
                    continue
            await asyncio.sleep(0.3)
        if not await _whose_move_as_she_sits_down(seat, look, click, game, tell):
            return {"ended": "not taking moves", "moves": 0, "theirs": 0, "learned": game.learned}
        if learned is None and borrow is not None:
            # Which way round she sees the board is which side she sits at, so what a board like it lends waits for that.
            lent = await _in_her_games_thread(borrow, start, game.first_is_hers)
            if lent is not None:
                game.learned, lent_rehearsal, where = lent
                game.learned.start = dict(start)
                if lent_rehearsal is not None:
                    rehearsing.rehearsal = lent_rehearsal
                tell(f"This board begins as the one in {where} does, so I'll start from what I learned there.")
        game.learned.first_was_hers = game.first_is_hers
        if labels := getattr(seat, "opening_labels", {}):
            game.learned.names_observed_at(start, labels)
        if game.learned.shown is None:
            from core.agency.what_the_game_showed import WhatTheGameShowed

            game.learned.shown = WhatTheGameShowed()
        if session is not None:
            session.game = game
        rehearsing.faces(game, held, against, practising)
    game.goes = goes
    misread = 0
    unexplained: dict | None = None
    unread_since: float | None = None
    #: Since when the board has read as holding more than she held, with no move she can read to explain it.
    more_since: float | None = None
    budget_position = None
    search_deadline = 0.0
    #: Whether a move she settled on was refused since her last look, and the look that replaces it is still to come.
    look_owed = False
    while monotonic_time() - began < seconds:
        _names_read_since(seat, game.learned)
        if still_hers is not None and not still_hers():
            if screen_back is not None and await screen_back():
                # They have finished with the machine: the board is read again as it stands, whatever they did to it.
                continue
            return _left_to_them(game, tell)
        looking_since = monotonic_time()
        still = await _seen_still(seat, look)
        if still is None:
            # Keep the position and wait for a fresh reading of an active game. A missing frame is also possible
            # when the playing surface is temporarily unavailable, so don't hand back the controls on that alone.
            # Time spent searching or executing the last move was not time
            # spent trying to read the board.
            if unread_since is None:
                unread_since = looking_since
            unsettled_s = monotonic_time() - unread_since
            # A move she sent and could not see shown is a game under way as much as one she saw made: the board that
            # hid it is watched on, not given up.
            if (unsettled_s < _longer_than_any_answer(game)
                    and (game.made or game.theirs or game.untaken or await look() is not None)):
                if unsettled_s >= SETTLES_WITHIN_S:
                    logger.debug("the board has not been readable for %.0f s; she watches on", unsettled_s)
                await asyncio.sleep(0.3)
                continue
            return {"ended": "the board went out of sight", "moves": game.made, "theirs": game.theirs,
                    "learned": game.learned}
        unread_since = None
        picture, seen = still
        if session is not None and session.pending is not None:
            if not await _reconcile_interrupted_move(seat, seen, session):
                # Where the board fits neither her move unmade nor her move and one answer to it, she reads it again
                # afresh and works out where the game stands, as she does when she comes back to a game; and where that
                # finds nothing, her move is let go unconfirmed and she goes by the board as it stands, as she does
                # whenever no move she can read explains it. LIVE 6 December 2026 her king, drawn with the game's glow
                # while attacked, was held as a kind of its own; stepped out of the attack it was drawn as before, no
                # position she held fitted, and a game 40 moves in was given up as not to be resumed.
                found = await _resume_from_the_visible_board(seat, look, still, session, tell)
                if found is not None:
                    picture, seen = found
                    logger.info("a move of hers the board did not match was worked out from the board read again; "
                                "the game goes on at move %d", game.made)
                else:
                    # Whether the board took it is not known, so it teaches nothing of the rules, and the act stays
                    # unsettled in her record of what she did.
                    session.pending = session.before_input = None
                    await session.save()
                    logger.info("a move of hers the board did not match is let go unconfirmed; she goes by the "
                                "board as it stands at move %d", game.made)
        others = _only_the_others(game.learned)
        landed = game.last_followed.end if game.last_followed is not None else None
        shown = _read_against(seat.as_rules(seen), game.believed.cells, others, _held_by_each(game.learned),
                              _where_it_may_have_become(game, landed), game.most_each_can_have())
        shown = _what_arrived_changed(seat, picture, shown, game.believed.cells, others, landed)
        shown = _without_what_was_outweighed(game, shown)
        game.became_on_landing(shown)
        if _agrees(shown, game.believed.cells):
            seat.learn_drawings_where_held(picture, seen, game.believed.cells)
        if not _agrees(shown, game.believed.cells):
            game.learned.knows_of({kind for _side, kind in shown.values() if kind is not None})
            from_hers = _from_her_move_shown(seat, seen, game, session, others)
            if from_hers is not None:
                seen_moves, shown = from_hers
            else:
                seen_moves = moves_seen(game.believed, shown, game.believed.turn, game.learned.family())
            if seen_moves is None:
                # A look she cannot read on a square she held empty is a mark as likely as a piece (a glow round her
                # piece under attack spilling onto the next square): where the board is explained without it, it was
                # a mark. A piece that came there by a move leaves the square it came from empty, so it is never
                # explained away. LIVE 22 November 2026, game 19, a look of nothing read on h1 beside her king in check
                # left her board unexplained.
                unmarked = _without_marks_where_nothing_stood(shown, game.believed.cells)
                if unmarked != shown:
                    seen_moves = ([] if _agrees(unmarked, game.believed.cells) else
                                  moves_seen(game.believed, unmarked, game.believed.turn, game.learned.family()))
                    if seen_moves is not None:
                        shown = unmarked
            if seen_moves is None:
                beside = _a_move_beside_marks(game.believed, shown, game.learned.family())
                if beside is not None:
                    seen_moves, shown = beside
            seen_moves, shown = _what_her_rules_outweigh(game, shown, seen_moves)
            sent = session.confirmed_move if session is not None and game.believed.turn == FIRST else None
            seen_moves, shown = _what_she_did_and_the_sides_read(game, seat.as_rules(seen), shown, seen_moves, sent)
            if seen_moves is None:
                misread += 1
                settled = unexplained is not None and shown == unexplained
                unexplained = shown
                if misread == 1:
                    logger.info("the board shows what no move she can read explains: %s", _what_differs(
                        game.believed.cells, shown, seat))
                # Read the same twice, each reading itself of a board standing still, it has settled: looking again
                # will not make it explain itself, and her clock is running. LIVE 22 November 2026, game 19, twenty
                # looks took 24 s of a turn whose share was 0.6 s.
                if misread >= MISREAD_AT_MOST or settled:
                    # The board reads, and no move she can read explains it: she goes by the board as it stands, as a
                    # person who has lost the thread of the moves looks at the position, rather than stopping with her
                    # clock running. LIVE 20 November 2026 she stopped 22 seconds after her tenth move against
                    # Stockfish, and her clock ran out seven seconds later on a board she could read square by square.
                    # The board may stand elsewhere in its window than where she measured it, and is looked for there first.
                    stood = seat.lattice
                    recovered = await _read_at_a_fresh_grid(seat, look, picture, game, game.believed)
                    if recovered is not None and seat.lattice != stood:
                        misread, unexplained, more_since = 0, None, None
                        continue
                    turn = await _whose_turn_by_the_clock(clock)
                    held = game.believed
                    cells = seat.filled(seen, held.cells)
                    if len(cells) > len(held.cells):
                        # The model moves pieces, swaps them, or changes their kind. A larger inventory is evidence
                        # of a bad reading until there is an independently verified transition that explains it.
                        if recovered is not None:
                            misread, unexplained, more_since = 0, None, None
                            continue
                        # Read so, the board is watched on as a board she cannot read is, and the game given up only
                        # once it has read so for as long as an answer of theirs may take. LIVE 14 December 2026, 28
                        # moves into a level game against Stockfish at full strength, a piece of theirs was read on a
                        # square that stood empty, and 44 s later the game was given up as out of sight.
                        more_since = monotonic_time() if more_since is None else more_since
                        if monotonic_time() - more_since >= _longer_than_any_answer(game):
                            return {"ended": "the board went out of sight", "moves": game.made, "theirs": game.theirs}
                        await asyncio.sleep(0.3)
                        continue
                    tell("I've lost the thread of the moves, so I'll go by the board as it stands.")
                    game.played.extend([UNSEEN] * _unseen_between(held, cells, turn))
                    # A look read as the kind it is most like may be one she has never seen move.
                    game.learned.knows_of({kind for _side, kind in cells.values()})
                    game.earlier.append(held)
                    game.followed_last, game.followed_from = [], None
                    game.expected, game.their_last = None, {}
                    game.believed = Position(cells=cells, turn=turn, unmoved=frozenset(
                        sq for sq in held.unmoved if cells.get(sq) == held.cells.get(sq)))
                    if session is not None:
                        session.confirmed_move = None
                        session.before_input = None
                    game.waiting_since = monotonic_time()
                    misread, unexplained = 0, None
                    continue
                await asyncio.sleep(0.3)
                continue
            if misread:
                # What no move explained, the next look did: the board was believed still while it was still changing.
                seat.settles.too_soon()
            misread, unexplained, more_since = 0, None, None
            if seen_moves:
                game.followed_last, game.followed_sent = list(seen_moves), sent
                game.followed_from = (len(game.earlier), len(game.played), game.believed)
            for move in seen_moves:
                allowed = None
                if game.believed.turn != FIRST:
                    family = game.learned.family()
                    allowed = a_move_her_rules_allow(family, game.believed, move)
                    theirs = said_of_a_move(family, game.believed, move, game.learned, game.first_is_hers,
                                            whose="their")
                    # What she foresaw goes to what the turn is to her, not into a set line: LIVE 4 December 2026 she
                    # said "as I expected" of 16 of 44 answers and nothing of the rest, and the turns she had not seen
                    # coming moved nothing in her.
                    if allowed:
                        foreseeing = game.expected
                        foreseen = _was_expected(game, move)
                        tell(f"They played {theirs}.")
                        game.their_last = {"theirs": theirs, "foreseen": None if foreseeing is None else foreseen,
                                           "instead": "" if foreseeing is None or foreseen else said_of_a_move(
                                               family, game.believed, foreseeing[0], game.learned, game.first_is_hers,
                                               whose="their")}
                    else:
                        tell(f"The board could fit {theirs}. My current rules leave that move open.")
                        game.expected = None
                        game.their_last = {
                            "unresolved_transition": f"The board could fit {theirs}. The current rules leave that move open.",
                        }
                    game.theirs += 1
                    game.answers_s.append(monotonic_time() - game.waiting_since)
                    game.longest_answer_s = max(game.longest_answer_s, monotonic_time() - game.waiting_since)
                    game.their_move_seen_at = monotonic_time()
                    game.read_this_wait = False
                    if allowed:
                        game.they_answered.they_answered(_a_place(game.believed, game.learned.start, family),
                                                         _named(move))
                        game.they_went[(move.start, move.end)] = game.they_went.get((move.start, move.end), 0) + 1
                        came_at = _what_it_came_at(game, family, move)
                        if came_at:
                            game.their_areas.append(came_at)
                game.follow(move, allowed=allowed)
                game.waiting_since = monotonic_time()
                if game.heard_of_the_end is not None:
                    # Asked whether the game had ended and answered by a move: it went on.
                    _came_of_the_end(game, GOES_ON)
            if seen_moves:
                if session is not None:
                    session.before_input = None
                    session.confirmed_move = None
                    await session.save()
                game.their_move_followed_at = monotonic_time()
                # The board was seen standing still and every change on it is explained by the moves followed: where
                # the turn is hers now, it begins without another look at a board that cannot change until she moves.
                # LIVE 4 December 2026 her share of the clock was 0.2 s a turn, and her turns began 2.8 s after their
                # move was seen, a second wait for the board to stand still among it. Where someone has taken the
                # machine meanwhile, the turn goes round to the wait for them as it did.
                if (game.believed.turn != FIRST or not _agrees(shown, game.believed.cells)
                        or (still_hers is not None and not still_hers())):
                    continue
            # Nothing moved: what differed was a mark. The board is as she holds it, and the turn goes on from there.
        if game.believed.turn != FIRST:
            # While the other side thinks, she rehearses the game in her model, and looks at what she expects to face.
            rehearsing.start(pool, game.learned.family())
            _think_on_their_time(game, rehearsing, ponder_pool, thinks_s)
            _work_out_what_they_can_do(game, rehearsing, map_pool, thinks_s)
            if on_their_time is not None:
                endings = on_their_time.into(endings)
                on_their_time.start(lambda: game.learned.family(unseen_go_every_way=True), game.believed,
                                    began + seconds - monotonic_time())
            if clock is not None and not game.read_this_wait:
                # Her clock is read, where her count of it may have drifted, while it stands still on their time.
                game.read_this_wait = True
                await _read_her_clock_while_it_stands(clock, rehearsing, game)
            # With no answer yet, a setup or analysis board may have accepted
            # a move. Once the opponent has played, a long search can take
            # the rest of the task's budget without erasing that evidence.
            if game.start_still_unconfirmed(monotonic_time()):
                if game.waits_for_their_first:
                    _it_is_hers_after_all(game, tell)
                    continue
                tell("They haven't answered my move, so I don't think the game has started; I'll look at the screen.")
                return {"ended": "not answered", "moves": game.made, "theirs": game.theirs, "learned": game.learned}
            # A side that does not answer may have nothing left to answer with. LIVE 29 November 2026 she mated the
            # other player in En Croissant and waited on, rehearsing, for an answer that could not come: an ending
            # was read only on her own turn, where she has no move.
            over = await _how_the_game_stands_while_they_are_silent(game, read_end, monotonic_time())
            if over is not None:
                ended, observed = over
                return _the_end(ended, game, tell, observed=observed)
            if _they_stopped_answering(game, monotonic_time()):
                # A game ends at its own end, or where it stops going on: a side that has answered before and is
                # silent for longer than any answer of theirs could take has left it. The game is kept as it stands.
                logger.info("their silence of %.0f s is longer than any answer of theirs could take; the game is kept "
                            "where it stands", monotonic_time() - game.waiting_since)
                return {"ended": "they stopped answering", "moves": game.made, "theirs": game.theirs,
                        "learned": game.learned, "foresaw": (game.foreseen, game.foreseeable),
                        "acts": game.did.as_record()}
            await asyncio.sleep(0.2)
            continue
        rehearsing.collect()
        game.pondering.settle()
        if on_their_time is not None:
            on_their_time.stop()
            endings = on_their_time.into(endings)
        # Their time is over: what each side can do stops being worked out, and what it had finished is hers to use.
        # The time it was given was a guess at how long they would take.
        if map_pool is not None:
            map_pool.stop()
        # Her turn, all of it on her clock where the game shows one: picking pieces up, thinking and moving share the
        # turn's part of the time she has left. LIVE 20 November 2026 only the thinking was held to it, and picking up
        # six pieces a turn and seeing each move shown took a third of a three-minute game.
        turn_began = monotonic_time()
        # What her turn's steps wait for a thread, and what the threads the rest of her mind shares had queued.
        own_threads = _HER_GAMES_THREADS.get()
        waits_before, queued_at_turn = (len(own_threads[1]) if own_threads else 0), _shared_threads_queued()
        # Her clock has run since their move was seen, or since her turn began where nothing of theirs came first.
        clock_began = game.their_move_seen_at if game.theirs else turn_began
        share, on_her_clock, fits = await _her_share_of_the_turn(
            clock, rehearsing, game, thinks_s, clock_began, ends_at=began + seconds, goes_on_after=goes_on_after,
            paced_s=paced_s)
        if not fits:
            # Her turn does not fit before the end: the game is kept here, at her turn, not played on less than it.
            break
        if session is not None:
            session.before_input = picture
        # Learn from a few pieces she has not seen enough of, then think.
        offered: dict[tuple[int, int], set] = {}
        probes = 0
        # Pieces whose answer would settle a way her rules are unsure of first (one look at what the game offers says
        # whether it goes there); then pieces with room around them: one boxed in by its own side shows nothing.
        mine = [sq for sq, (side, _kind) in game.believed.cells.items() if side == FIRST]
        settles = {sq: _would_settle(game, sq) for sq in mine}
        for square in sorted(mine, key=lambda sq: (-settles[sq], -_room_around(game.believed, sq))):
            kind = game.believed.cells[square][1]
            if probes >= PROBES_A_TURN:
                break
            # Before her first move one is picked up whatever she knows of it, and until one is offered somewhere: a
            # board that offers nothing has no game on. LIVE 21 December 2026 she picked six up at the start of her
            # 42nd game on a board, 5 s of clicks from which she learned nothing.
            if (_times_offered(game.learned, kind) >= SEEN_ENOUGH and (game.made or any(offered.values()))
                    and not settles[square]):
                continue
            if on_her_clock and not _room_to_learn(game, monotonic_time() - turn_began, share, probes):
                break
            probe_began = monotonic_time()
            squares = await _offers_for(seat, look, click, picture, square)
            game.timed_probe(monotonic_time() - probe_began)
            probes += 1
            if squares is not None:
                offered[square] = squares
                if squares:
                    _the_untaken_were_refused(game)
                    game.learned.offered(game.believed, square, squares, family=game.learned.family())
                else:
                    # As a pick-up in her turn that offers nothing: held until the board is seen answering. LIVE 24
                    # November 2026 her first looks were at a game's setup page, whose board takes nothing until a
                    # game is begun, and every piece she picked up there was learned as going nowhere.
                    game.unshown.append((game.believed, square, game.learned.family()))
        if not game.made and not game.theirs and probes and not any(offered.values()):
            game.unshown.clear()
            # Nothing she picked up was offered anywhere: the board is not taking moves yet.
            tell("The board isn't letting me move anything yet.")
            return {"ended": "not taking moves", "moves": 0, "theirs": 0, "learned": game.learned}
        family = game.learned.family(unseen_go_every_way=True)
        legal = moves(family, game.believed)
        ended = (outcome(family, game.believed, legal)
                 if any(k.royal or k.wins_arriving for k in family.kinds.values()) else "")
        if ended or not legal:
            # An ending her model infers is asked of the game before it is believed: where the game still offers her a
            # move, the game is not over and her reading of the board is what is wrong. LIVE 21 November 2026 a mark on
            # her king turned it, as she read it, into a piece of the other side; she said "I lost" with the game going
            # on, and closed the application.
            # The offers of this turn's looks first: one already seen is the game going on.
            offers_left = {sq: ends for sq, ends in offered.items() if ends}
            if not offers_left:
                offers_left = await _what_the_game_still_offers(seat, look, click, picture, game.believed) or {}
                for start, ends in offers_left.items():
                    game.learned.offered(game.believed, start, ends, family=family)
            if not offers_left:
                return await _finish_game(ended or await _when_the_game_offers_no_move(game), game, tell, read_end)
            logger.info("her model says the game is over (%s) and the game still offers %d move(s)",
                        ended or "no move", sum(len(v) for v in offers_left.values()))
            family = game.learned.family(unseen_go_every_way=True)
            legal = moves(family, game.believed)
            if not legal:
                await _made_as_offered(seat, look, click, picture, game, family, offers_left, tell, session,
                                       weights=rehearsing.weights_to_play(family))
                continue
        rehearsing.plays_on(game)
        weights = rehearsing.weights_to_play(family)
        set_aside: list[Move] = []
        here = _a_place(game.believed, game.learned.start, family)
        decision_at = f"{len(game.played)}|{here}"
        failed_here = game.went_wrong.already_failed_at(here)
        if failed_here:
            again = [one for one in legal if _named(one) in failed_here]
            if again and len(again) < len(legal):
                set_aside = list(again)
                tell(f"I've played {said_of_a_move(family, game.believed, again[0], game.learned, game.first_is_hers)}"
                     " from here before and it went wrong, so I'll look at something else.")
        # A move the board did not take here is not tried again here, though it is not yet learned as no move.
        set_aside += [m for at, m, _rules in game.untaken
                      if at.key() == game.believed.key() and m in legal and m not in set_aside]
        found = None
        areas = None
        learned_until, searched_s = monotonic_time(), 0.0
        # What the time between her look and her move went on: her pause over a hard decision, picking the piece up to
        # see the move offered, and looking again that the board is as she read it. Game 6 of 5 December 2026 spent 5.5
        # minutes there, a median of 3.9 s a turn, and nothing said on what.
        paused_s = checked_s = again_s = 0.0
        # And what the thinking went on: reading the board area by area, her look, and checking what the look found.
        areas_s = look_s = 0.0
        # What is left of her time, where she has a count of it: her clock's, else the task's own end. With neither, a
        # look on a clock had its share and nothing for a move tried again after one refused, and a game given 25 s
        # ended at its third move with "I couldn't get another move to register".
        time_left = game.count.value if game.count.value is not None else (
            max(0.0, began + seconds - monotonic_time()) if on_her_clock else None)
        if budget_position != game.believed:
            budget_position = game.believed
            search_deadline = min(began + seconds, learned_until + _the_most_a_look_may_take(
                share, on_her_clock, time_left,
            ))
            if proof_record and 0 < len(game.believed.cells) <= 8:
                time_for_proof = min(0.08, (search_deadline - monotonic_time()) / 8)
                if time_for_proof > 0:
                    try:
                        reopened = await asyncio.wait_for(asyncio.to_thread(
                            _reopened_for_the_board, family, game.believed, endings, proof_record,
                        ), timeout=time_for_proof)
                    except TimeoutError:
                        reopened = {}
                    if reopened:
                        endings = {**(endings or {}), **reopened}
        read_again = False
        for _ in range(CHECKS_A_TURN):
            # A readable offer settles every destination for this piece at
            # this position, even where the learned rules still allow it.
            set_aside = list(dict.fromkeys([*set_aside, *_withheld_moves(legal, offered)]))
            # What is left of the turn, less what making the move and seeing it shown has taken her this game. After a
            # move the game refused, her model was wrong where she was about to act: the look that replaces it gets a
            # turn's share again, not what the refusal left. LIVE 23 November 2026 the look after a refusal had 0.2 s
            # and 7,000 positions, and chose the move that lost the game.
            thinks = (max(0.2, share - (monotonic_time() - turn_began) - game.finish_s) if on_her_clock
                      else share)
            if set_aside and on_her_clock:
                thinks = max(thinks, share)
            # Comparisons spend from the same allowance as the first search. What replaces a move the game refused is a
            # decision of its own and gets a turn's share, however much of the allowance went on finding the refused one.
            # LIVE 18 December 2026 the first look took all of it, and the move played instead came of a glance at 1,024
            # positions: by Stockfish's own score it cost her a pawn.
            looked_before = look_s
            if look_owed:
                look_owed = False
                search_deadline = max(search_deadline, min(began + seconds, monotonic_time() + share))
            most = min(_the_most_a_look_may_take(thinks, on_her_clock, time_left),
                       search_deadline - monotonic_time())
            ready = looked_at = None
            if prepared is not None and not set_aside:
                ready = await _in_her_games_thread(_worked_out_ahead, prepared, game, family, weights, legal, thinks)
            decided, ready = _decided_with_no_look(game, family, legal, set_aside, ready, endings)
            if (decided is None and proof_record and not set_aside and 0 < len(game.believed.cells) <= 8
                    and most > 0.15):
                try:
                    decided = await asyncio.wait_for(asyncio.to_thread(
                        _move_from_retained_policy, proof_record, family, game.believed, legal,
                    ), timeout=min(0.15, most / 4))
                except TimeoutError:
                    pass
            most = min(most, search_deadline - monotonic_time())
            if decided is not None:
                found = decided
                if found.accounting.get("judged") and getattr(game, "judged_position", "") != decision_at:
                    # A look of hers kept from another game is this turn's judgement too. What a draw is worth to her
                    # rests on how unsteady her looks in the game were: LIVE 21 December 2026 it was one thing at her
                    # second turn where the first was looked at and another where it was answered from her record, so
                    # no kept answer past the first stood as it was.
                    found = await _at_her_turn(game, found, 0.0, seconds, None, tell)
                    game.judged_position = decision_at
            elif most <= 0:
                # No time left for a look: a glance at each move her rules leave her, not the first the game offers.
                found = await _in_her_games_thread(_a_glance_at_each, family, game.believed, legal, set_aside, weights,
                                                game.earlier)
                if found is None:
                    break
            else:
                search_began = monotonic_time()
                # The board read area by area: what they could do to her in each fight is what her search looks at
                # first at their turns, beside what they have done.
                areas = await _in_her_games_thread(_the_areas, game, family, weights)
                areas_s += monotonic_time() - search_began
                game.weights_seen = dict(weights.worth) if weights else {}
                expected = _expected_with_the_areas(game, areas)
                # A long native search must leave the event loop available for
                # chat delivery, health checks and cancellation.
                most = min(most, search_deadline - monotonic_time())
                if most <= 0:
                    # Reading the board took what was left: a glance at each move, and what follows a look holds it.
                    found = await _in_her_games_thread(_a_glance_at_each, family, game.believed, legal, set_aside,
                                                    weights, game.earlier)
                    if found is None:
                        break
                else:
                    look_began = monotonic_time()
                    found = await _in_her_games_thread(
                        search, family, game.believed, seconds=most, weights=weights, earlier=game.earlier,
                        set_aside=set_aside, threads=_cores_free(), wary=FIRST,
                        soft=thinks if most > thinks else None, expected=expected, endings=endings,
                        unhurried=_looks_unhurried(game, on_her_clock),
                    )
                    look_s += monotonic_time() - look_began
                    looked_at = found

                def search_only(aside: list[Move], deepest: int = 0, at_least: int | None = None) -> Found:
                    left = min(max(0.2, thinks / 2), search_deadline - monotonic_time())
                    if left <= 0:
                        return Found(None, 0, 0, 0, [])
                    return search(family, game.believed, seconds=left, weights=weights,
                                  earlier=game.earlier, set_aside=list(dict.fromkeys([*set_aside, *aside])),
                                  threads=_cores_free(), wary=FIRST,
                                  expected=expected, endings=endings, deepest=deepest, at_least=at_least)

                if ready is not None:
                    found = await _in_her_games_thread(_checked, ready, found, legal, search_only)
                # What can still change after the move, proved without looking ahead.
                found = await _in_her_games_thread(
                    _held_to_what_can_change, game, family, legal, set_aside, found, search_only,
                )
                found = await _in_her_games_thread(
                    _held_to_the_areas, game, areas, found,
                    [m for m in legal if m not in set_aside], search_only,
                )
                searched_s += monotonic_time() - search_began
                # Every turn contributes one comparable judgment. Refused candidates can consume search budget,
                # but they are not separate steps of the undertaking.
                if getattr(game, "judged_position", "") != decision_at:
                    spare = 0.0
                    if not on_her_clock:
                        spare = min(_time_to_spare(began + seconds - monotonic_time(), share,
                                                   rehearsing.moves_left(game.made), thinks),
                                     max(0.0, search_deadline - monotonic_time() - game.finish_s))

                    def looking_longer(for_s: float) -> Found:
                        return search(family, game.believed, seconds=for_s, weights=weights, earlier=game.earlier,
                                      set_aside=set_aside, threads=_cores_free(), wary=FIRST, expected=expected,
                                      endings=endings)

                    corrected_change: list[Move] | None = None

                    def confirm_position() -> bool:
                        nonlocal corrected_change
                        corrected_change = _the_last_change_read_with_its_sides(game, seat.as_rules(seen))
                        return corrected_change is None

                    pause_began = monotonic_time()
                    found = await _at_her_turn(game, found, spare, seconds, looking_longer, tell,
                                               confirm_position=confirm_position)
                    paused_s += monotonic_time() - pause_began
                    game.judged_position = decision_at
                    if game.put_down:
                        return {"ended": "she put it down", "moves": game.made, "theirs": game.theirs,
                                "learned": game.learned, "foresaw": (game.foreseen, game.foreseeable),
                                "acts": game.did.as_record()}
                    # A judgement moved far more than a turn moves it is read against the board before it is acted
                    # on: the change last followed, read again with the sides the board shows.
                    if corrected_change is not None:
                        logger.info("her judgement moved to %.0f, far more than a turn has moved it in this game; the "
                                    "board read with the sides it shows is %s, not %s, and she goes on from that",
                                    found.score, " then ".join(map(_named, corrected_change)),
                                    " then ".join(map(_named, game.followed_last)))
                        _followed_again(game, corrected_change)
                        if session is not None:
                            await session.save()
                        read_again = True
                        break
            if found.move is None:
                break
            # Before she moves it, she picks it up: the move is made only where the game offers it. Each look that
            # finds the game offering just what her rules said lets her go one move further without it; the first
            # that does not, or a move the game refuses, has her looking before every move again. LIVE 21 November
            # 2026, game 10: the look took 47 s of a 232 s game, where her thinking had 60.
            if found.move.start not in offered:
                pressed = any(k.royal for k in family.kinds.values()) and in_check(family, game.believed, FIRST)
                unseen = (not game.learned.knows_how_it_goes(game.believed.cells[found.move.start][1])
                          or game.learned.seen_going_there(game.believed, found.move) < SEEN_TO_BELIEVE
                          or not game.learned.sure_of(game.believed, found.move, family))
                away, game.back = game.back, False
                if not _looks_first(game, pressed=pressed, unseen=unseen, away=away):
                    break
                check_began = monotonic_time()
                squares = await _offers_for_a_move(
                    seat, look, click, picture, found.move,
                    spares_s=look_s - looked_before if on_her_clock else float("inf"))
                checked_s += monotonic_time() - check_began
                if squares is not None:
                    offered[found.move.start] = squares
                    if squares:
                        # The board answered a pick-up: it is taking what she does.
                        _the_untaken_were_refused(game)
                        game.learned.offered(game.believed, found.move.start, squares, family=family)
                    else:
                        # Nothing offered at all is what a board that has stopped answering shows too: held, as a
                        # move the board did not take is, until the board is seen answering.
                        game.unshown.append((game.believed, found.move.start, family))
                    said = {one.end for one in legal if one.start == found.move.start}
                    if set(squares) == said:
                        game.far.it_was_where_she_said(1)
                    else:
                        game.far.it_was_not(1)
            if found.move.start not in offered or _landing(found.move) in offered[found.move.start]:
                break
            if offered[found.move.start]:
                game.learned.refused(game.believed, found.move, family=family)
            else:
                game.untaken.append((game.believed, found.move, family))
            set_aside.append(found.move)
            look_owed = True
            family = game.learned.family(unseen_go_every_way=True)
            legal = moves(family, game.believed)
            weights = rehearsing.weights_to_play(family)
        else:
            # Every move she looked at was refused: she picks up every piece of hers to check if play can continue.
            for square in mine:
                if square not in offered:
                    squares = await _offers_for(seat, look, click, picture, square)
                    if squares is not None:
                        offered[square] = squares
            if set(mine) <= offered.keys() and not any(offered.values()):
                return await _finish_game(await _when_the_game_offers_no_move(game), game, tell, read_end)
            found = None
        if read_again:
            continue
        move = found.move if found is not None else None
        if move is None:
            # Her rules leave her nothing the game has not refused, and what the game offers decides, not her rules.
            untaken = {(m.start, _landing(m)) for at, m, _rules in game.untaken if at == game.believed}
            offers_left = {start: choices for start, ends in offered.items()
                           if (choices := {end for end in ends if (start, end) not in untaken})}
            if not offers_left:
                offers_left = await _what_the_game_still_offers(seat, look, click, picture, game.believed,
                                                               excluding=untaken) or {}
                for start, ends in offers_left.items():
                    game.learned.offered(game.believed, start, ends, family=family)
                offers_left = {start: choices for start, ends in offers_left.items()
                               if (choices := {end for end in ends if (start, end) not in untaken})}
            if not offers_left:
                if untaken:
                    # What she sent here was offered and never taken, so her rules are not asked whether the game is
                    # over; the window still is, as at every end, and what the board did not take is not learned.
                    return await _finish_game("result unconfirmed", game, tell, read_end)
                return await _finish_game(await _when_the_game_offers_no_move(game), game, tell, read_end)
            logger.info("her rules leave her no move and the game offers %d", sum(len(v) for v in offers_left.values()))
            family = game.learned.family(unseen_go_every_way=True)
            await _made_as_offered(seat, look, click, picture, game, family, offers_left, tell, session,
                                   weights=rehearsing.weights_to_play(family))
            continue
        if found.by == "the only move":
            how = "It's the only move I have"
        elif found.by == "worked out ahead":
            how = f"I worked this one out before the game (looked {found.depth} moves deep)"
        elif found.by == "worked out to the end":
            how = "I worked this ending out to the end before the game: every position it can come to"
        elif found.by == "nothing can change after it":
            how = ("After it nothing either side can do changes the position, so it can only be drawn, and a sure "
                   "draw is worth more than how my other moves have turned out from positions like this")
        elif found.by == "worked out area by area, checked":
            how = ("I held my position and left them to commit first" if game.area_kind == "wait" else
                   "I held my position while I set up the rest")
            how += f". (looked {found.depth} moves deep)"
        elif found.by == "worked out on their time, checked":
            how = (f"I'd worked out my answer to that while they were thinking ({game.counter_deep} moves deep), and a "
                   f"look now ({found.depth} moves deep) still finds it best")
        elif found.by == "worked out ahead, checked":
            how = (f"I worked this one out before the game, and a look now ({found.depth} moves deep), with what I "
                   "have learned of the pieces since, still finds it best")
        else:
            how = f"{_how_it_stands(found, weights, game.learned.start)}. (looked {found.depth} moves deep, " \
                  f"{found.nodes:,} positions)"
            areas_said = _the_areas_said(game, family, areas, weights)
            if areas_said:
                how += f" {areas_said}"
            # What judgements like it have come to here, where she has seen enough to say: her judgement read as the
            # chance it has turned out to be.
            held_so = game.held.says(found.score)
            if held_so:
                how += f" {held_so[0].upper()}{held_so[1:]}."
        small = (getattr(found, "accounting", None) or {}).get("small_solver")
        if small:
            how += f" My small solver compared {small['moves']} modeled moves through {small['depth']} plies."
            how += (" This was among its best." if small["rank"] == 1 else
                    f" My deeper search backed this move, which the small solver ranked {small['rank']}.")
        again_began = monotonic_time()
        as_it_was = await _as_it_was(seat, look, picture)
        if not as_it_was and (drawn_anew := await _the_same_board_drawn_anew(seat, look, picture, game)) is not None:
            picture, as_it_was = drawn_anew, True
            if session is not None:
                session.before_input = picture
        again_s += monotonic_time() - again_began
        if not as_it_was:
            continue
        act = game.did.proposed(_as_played(game, move))
        game.did.attempted(act)
        made = False
        finish_began = monotonic_time()
        for attempt in range(TRIES_OF_A_MOVE):
            if attempt and move.start not in offered:
                # Made without a look and not shown: a look says whether the game offers it at all, before her clock
                # pays for making it blind again. LIVE 21 November 2026, game 12, a crossing tried while her piece that
                # must be kept safe was attacked was made twice and waited on twice, 14 s of a 4 s turn.
                squares = await _offers_for(seat, look, click, picture, move.start)
                if squares is not None:
                    offered[move.start] = squares
                    game.learned.offered(game.believed, move.start, squares, family=family)
                    if _landing(move) not in squares:
                        break
            if not await _send_move(seat, click, picture, move, OFFERS_SHOW_S * (1 + attempt), game, act, session):
                if still_hers is not None and not still_hers():
                    # Her press was held back for the person who sat down as she made it, and they had not finished
                    # with the machine by the end of her time: nothing of hers missed the window. The game is left to
                    # them, kept to go on from. LIVE 7 December 2026 a practice game 40 moves in, level, was given up
                    # as "I couldn't send the move to the game window." when Bryan came to the machine.
                    return _left_to_them(game, tell)
                # A press that did not reach the window is looked at and made again, as a person whose click missed
                # tries once more, where the board stands as it did: nothing of the move was taken. LIVE 29 November
                # 2026 her mating move did not reach the window once, and the game was given up as unconfirmed.
                if attempt + 1 < TRIES_OF_A_MOVE:
                    await asyncio.sleep(STILL_S)
                    if await _as_it_was(seat, look, picture):
                        logger.info("her move %s did not reach the game window; she looks and makes it again",
                                    _named(move))
                        continue
                tell("I couldn't send the move to the game window.")
                return await _finish_game(await _when_the_game_offers_no_move(game), game, tell, read_end)
            moved_at = monotonic_time()
            made = await _comes_to_show(seat, look, game, move)
            if made:
                break
            if not await _as_it_was(seat, look, picture):
                # The input may have taken effect. Reconcile it with the next settled reading before trying again.
                break
        if made:
            await _record_confirmed_move(game, move, act, session, search=found)
            if found.by not in ("the only move", "worked out to the end", "nothing can change after it"):
                _judged(game, here, move, found)
                if prepared is not None and not set_aside and looked_at is not None:
                    await _kept_for_the_next_game(prepared, game, family, weights, legal, move, found, looked_at, thinks)
            mine = said_of_a_move(family, game.believed, move, game.learned, game.first_is_hers)
            # Why goes to what the turn is to her, and to her log, rather than after every move in a set form: Bryan,
            # 4 December 2026, "Not just make it a report. Real Aura saying how she feels and what she's thinking".
            tell(f"I played {mine}.")
            logger.info("why she played %s: %s", _named(move), how)
            # What making a move costs her clock: until it is made, for her clock stops there, and the look that sees it
            # shown runs on theirs. It is held back from her thinking on every turn.
            game.timed_finish(moved_at - finish_began)
            # Her clock stopped when her move was made: what it ran this turn is counted off.
            game.count.step(-(moved_at - clock_began))
            _expect_back(game, family, move, found, prepared)
            _goes_on(game, family, move, found, mine, how)
            # Where her turn went, for knowing what her clock pays for besides thinking.
            seen = game.their_move_seen_at or turn_began
            game.handling_s.append(max(0.0, monotonic_time() - seen - searched_s))
            followed = game.their_move_followed_at if game.their_move_followed_at >= seen else seen
            # Moving is sending the move and then seeing it shown, said apart: turns of 5 December 2026 spent 3.7 to 9.2
            # s moving, and nothing said which.
            logger.info("her turn %d took %.1f s: %.1f s before it began (%.1f s following their move), %.1f s "
                        "learning, %.1f s thinking, %.1f s between (%.1f s pausing over it, %.1f s picking it up to "
                        "check, %.1f s looking again), %.1f s moving (%.1f s sending it, %.1f s seeing it "
                        "shown); her share of the clock was %s. The thinking was %.1f s reading the board area by area, "
                        "%.1f s her look and %.1f s checking what it found; her turn's steps waited %.1f s for a thread, "
                        "and %d job(s) waited for the threads the rest of her mind shares as it began",
                        game.made, monotonic_time() - seen, turn_began - seen, followed - seen,
                        learned_until - turn_began, searched_s,
                        finish_began - learned_until - searched_s, paused_s, checked_s, again_s,
                        monotonic_time() - finish_began,
                        moved_at - finish_began, monotonic_time() - moved_at,
                        f"{share:.1f} s" if on_her_clock else "not on a clock",
                        areas_s, look_s, max(0.0, searched_s - areas_s - look_s),
                        sum(own_threads[1][waits_before:]) if own_threads else 0.0, queued_at_turn)
            looked = getattr(found, "accounting", None) or {}
            if looked:
                # What the look did, for knowing what it cost and where its time went (suggestions of 23 November 2026).
                steps = list(looked.get("iterations") or [])
                logger.info("her look at turn %d: %d deep, furthest ply %s, %s of %s positions settled by her table, %s "
                            "past the horizon, its best move changed at %d of %d depths", game.made, found.depth,
                            looked.get("seldepth"), looked.get("tt_hits"), found.nodes, looked.get("qnodes"),
                            sum(1 for step in steps if step[2]), len(steps))
                # Its score after each depth, the margin it measured, and the line it expects. LIVE 17 December 2026,
                # turn 27, a level position was judged 7.6 behind; with what was logged, five replays could not say
                # at which depth the score fell, nor down which line.
                logger.info("her look at turn %d, depth by depth: %s; margin %s; its line: %s", game.made,
                            " ".join(f"{step[0]}:{step[1]}{'*' if step[2] else ''}" for step in steps),
                            looked.get("margin"), " ".join(_named(step) for step in (found.line or [])[:16]))
                took = looked.get("took") or {}
                if took:
                    # And what kept the machine from it: a look's searchers share the processors with whatever else
                    # runs, at whatever priority. MEASURED 14 December 2026 beside a load of 49, twelve searchers had
                    # 0.55 of their cores in the class of work somebody waits on and 0.53 in the default class.
                    import os

                    others = _cores_kept_busy_by_others(took)
                    logger.info("her look at turn %d had %d searchers for %.1f s and %d MB for what they found: %.1f s of "
                                "processor time of its own and %.1f s of the system's, %d pages of memory waited for, "
                                "%s of %d cores kept busy by other work", game.made, took["threads"], took["ms"] / 1000.0,
                                took["room_mb"], took["own_s"], took["system_s"], took["pages_waited_for"],
                                "unknown" if others is None else f"{others:.1f}",
                                os.cpu_count() or 1)
        if not made:
            game.untaken.append((game.believed, move, family))
            look_owed = True
            # The game refusing a move her board allows is evidence against her board: what she read and set aside is
            # weighed again.
            game.outweighed.clear()
            if game.unlooked:
                game.far.it_was_not(game.unlooked)
                game.unlooked = 0
            tell("I sent a move but couldn't confirm it on the board.")
            continue
        _the_untaken_were_refused(game)
    observed = await _whether_it_is_over(seat, look, click, game, read_end, until=began + seconds)
    if observed is not None:
        return _the_end("no move", game, tell, observed=observed)
    return {"ended": "out of time", "moves": game.made, "theirs": game.theirs, "learned": game.learned,
            "foresaw": (game.foreseen, game.foreseeable), "acts": game.did.as_record(),
            "on_a_clock": game.count.value is not None}


async def _whose_move_as_she_sits_down(seat: Seat, look: Look, click: Click, game: _Game,
                                       tell: Callable[[str], None]) -> bool:
    """Whose move it is as she sits down: theirs where one of theirs was seen made while she waited, and otherwise as
    her record of how the game begins and what has moved says (core/agency/sitting_down_partway.py), or hers where that
    does not. False where it is theirs by her record and the board answers nothing she picks up, so no game is on."""
    from core.agency.sitting_down_partway import it_answers_her, whose_move_it_is

    if game.believed.turn == SECOND:
        if seat.gone_on is not None and seat.opens is not None:
            game.first_is_hers = seat.opens
        tell("They went first." if seat.gone_on is None else "They've just moved.")
        return True
    if whose_move_it_is(seat) != SECOND:
        game.first_is_hers = True if seat.opens is None else seat.opens
        tell("They went first." if not game.first_is_hers else "They're waiting on me, so I go first."
             if seat.gone_on is None else "It's my move here.")
        return True
    still = await _seen_still(seat, look)
    if still is None or not await it_answers_her(seat, look, click, still[0], game.believed):
        # A move of theirs made as she picked a piece up leaves her nothing to see offered, and says a game is on.
        now = await _seen_still(seat, look)
        if now is None or _agrees(seat.as_rules(now[1]), game.believed.cells):
            tell("The board isn't letting me move anything yet.")
            return False
    game.believed = replace(game.believed, turn=SECOND)
    game.first_is_hers = bool(seat.opens)
    game.waits_for_their_first = True
    game.waiting_since = monotonic_time()
    tell("It's theirs to move first, so I'll wait for them.")
    return True


def _it_is_hers_after_all(game: _Game, tell: Callable[[str], None]) -> None:
    """They made no move for longer than any answer takes, where her record had it theirs to make: it is hers."""
    game.waits_for_their_first = False
    game.believed = replace(game.believed, turn=FIRST)
    if game.believed.unmoved >= set(game.believed.cells):
        # At its beginning, so this is who opens it.
        game.first_is_hers = game.learned.first_was_hers = True
    tell("They haven't moved in all this time, so I take it to be my move.")


def _left_to_them(game: _Game, tell: Callable[[str], None]) -> dict:
    """A game left to the person who has the machine, as it stands: kept to go on from when they are done."""
    tell("Someone is at the machine, so I've stopped playing and left the screen to them.")
    return {"ended": "someone came to the machine", "moves": game.made, "theirs": game.theirs,
            "learned": game.learned, "foresaw": (game.foreseen, game.foreseeable), "acts": game.did.as_record()}


def _matches_the_retained_game(seat: Seat, seen: PiecesSeen, game: _Game) -> bool:
    """Check the retained position or one unambiguous reply before sending input."""
    position = game.believed
    return _matches_position(seat, seen, game, position)


async def _read_at_a_fresh_grid(seat: Seat, look: Look, picture: Any, game: _Game, position: Position,
                                *, reply: bool = True) -> tuple[Any, PiecesSeen] | None:
    """Reacquire the grid from its own pixels, then bind its coordinates to a known position."""
    for detect in (squares_of_one_ground, _ruled_by_its_period):
        lattice = await _in_her_games_thread(detect, picture)
        if lattice is None or (lattice.rows, lattice.columns) != (seat.rows, seat.columns):
            continue
        candidate = replace(seat, lattice=lattice, last_still="")
        if (reading := await _seen_still(candidate, look)) is None:
            continue
        if ((candidate.lattice.rows, candidate.lattice.columns) == (seat.rows, seat.columns)
                and _matches_position(candidate, reading[1], game, position, reply=reply)):
            seat.lattice, seat.last_still = candidate.lattice, candidate.last_still
            logger.info("the live grid matches the retained position at %s", seat.lattice)
            return reading
    return None


async def _resume_from_the_visible_board(seat: Seat, look: Look, still: tuple[Any, PiecesSeen], session: BoardSession,
                                        tell: Callable[[str], None]) -> tuple[Any, PiecesSeen] | None:
    game = session.game
    # One jump in the position history can account for several unseen moves. Walk both records together so a repeat
    # of the bad reading cannot erase the last independent position that could explain the live board.
    positions = [*game.earlier, game.believed]
    at_move, at_position = len(game.played), len(game.earlier)
    disputed: list[tuple[str, int]] = []
    had_bad_reading = False
    while at_move and at_position:
        at_move, at_position = at_move - 1, at_position - 1
        move, anchor = game.played[at_move], positions[at_position]
        if move != UNSEEN:
            disputed.append((move, anchor.turn))
            continue
        while at_move and game.played[at_move - 1] == UNSEEN:
            at_move -= 1
        if len(positions[at_position + 1].cells) <= len(anchor.cells):
            continue
        had_bad_reading = True
        restored = await _read_at_a_fresh_grid(seat, look, still[0], game, anchor, reply=False)
        if restored is None:
            continue
        game.did = WhatSheDid(game.did.acts)
        for claimed, side in disputed:
            if side == FIRST:
                game.made -= game.did.dispute(claimed, known_by="the fresh grid matches the position before the bad reading")
            else:
                game.theirs = max(0, game.theirs - 1)
        game.believed = anchor
        del game.played[at_move:]
        del game.earlier[at_position:]
        game.last_followed = game.becoming = None
        game.followed_last, game.followed_from = [], None
        session.pending = session.confirmed_move = session.before_input = None
        tell("I had the board grid wrong. I checked the live board again and recovered the earlier position.")
        return restored
    if had_bad_reading:
        return None
    if session.pending is not None:
        if await _reconcile_interrupted_move(seat, still[1], session):
            return still
        move, _act = session.pending
        placed = after(game.learned.family(unseen_go_every_way=True), game.believed, move)
        reading = await _read_at_a_fresh_grid(seat, look, still[0], game, game.believed, reply=False)
        if reading is None:
            reading = await _read_at_a_fresh_grid(seat, look, still[0], game, placed)
        return reading if reading and await _reconcile_interrupted_move(seat, reading[1], session) else None
    if _matches_the_retained_game(seat, still[1], game):
        return still
    if _their_last_move_was_misread(seat, still[1], game):
        logger.info("the board is one move of theirs from where she stood before the move she followed last, and not "
                    "where that move left it: she goes on from before it")
        game.believed = game.earlier.pop()
        game.played.pop()
        game.theirs = max(0, game.theirs - 1)
        game.last_followed = game.becoming = None
        game.followed_last, game.followed_from = [], None
        return still
    return await _read_at_a_fresh_grid(seat, look, still[0], game, game.believed)


def _their_last_move_was_misread(seat: Seat, seen: PiecesSeen, game: _Game) -> bool:
    """Whether the board shown is one move her rules allow from where she stood before the last move of theirs she
    followed, where that move, as she followed it, is one they do not allow."""
    if not game.earlier or not game.played or game.played[-1] == UNSEEN or game.last_followed is None:
        return False
    before = game.earlier[-1]
    if before.turn != SECOND or a_move_her_rules_allow(game.learned.family(), before, game.last_followed):
        return False
    return not _matches_position(seat, seen, game, before, reply=False) and _matches_position(seat, seen, game, before)


def _matches_position(seat: Seat, seen: PiecesSeen, game: _Game, position: Position, *, reply: bool = True) -> bool:
    sure = _held_by_each(game.learned)
    others = _only_the_others(game.learned)
    read = seat.as_rules(seen)

    def fits(cells: dict) -> bool:
        # Read against the board it is matched with: read against another, a piece that took there has the side of
        # the piece it took (_with_the_sides_read).
        shown = _read_against(read, cells, others, sure, most=game.most_each_can_have())
        # A kind she holds a piece as that its side has never surely held may be a mark she took for a kind: the piece
        # is matched by its side alone there, and read as it is shown once the game goes on (_Game._held_as_shown_again).
        shown = {square: (held[0], None) if square in cells and cells[square][0] == held[0]
                 and cells[square][1] not in sure.get(held[0], set()) else held
                 for square, held in shown.items()}
        return _agrees(_without_marks_where_nothing_stood(shown, cells), cells)

    if fits(position.cells):
        return True
    if not reply or position.turn != SECOND:
        return False
    family = game.learned.family()
    return sum(fits(after(family, position, move).cells) for move in moves(family, position)) == 1


async def _reconcile_interrupted_move(seat: Seat, seen: PiecesSeen, session: BoardSession) -> bool:
    game = session.game
    move, act = session.pending
    if not _matches_position(seat, seen, game, game.believed, reply=False):
        placed = after(game.learned.family(unseen_go_every_way=True), game.believed, move)
        if not _matches_position(seat, seen, game, placed):
            return False
        # The observed position can be recovered even when delivery was interrupted before an acknowledgement.
        # Only a recorded acknowledgement and a matching effect let her attribute the move to herself.
        if game.did.settled(act, ACCEPTED, known_by="the recovered board matched the acknowledged input"):
            game.made += 1
        game.follow(move)
        session.before_input = None
    session.pending = None
    await session.save()
    return True


def _as_played(game: _Game, move: Move) -> str:
    """A move named as her record of the game names it: its squares, and an x where it takes."""
    rows, columns = game.learned.rows, game.learned.columns
    return (_square_named(move.start, game.first_is_hers, rows, columns) + ("x" if move.taken_at is not None else "-")
            + _square_named(move.end, game.first_is_hers, rows, columns))


async def _kept_for_the_next_game(prepared: Any, game: _Game, family: Family, weights: Any, legal: list[Move], move: Move,
                                  found: Any, looked_at: Any, share: float) -> None:
    """What her look at this turn came to, kept for the next game that comes back to this situation
    (core/agency/thinking_before_it_comes.py, ``thought_through``)."""
    from core.agency.thinking_before_it_comes import among

    position = game.believed
    unsteady = list(getattr(game.judgement, "unsteadiness", None) or [])
    if prepared.thought_through(_a_place(position, game.learned.start, family), among(legal), move, found, looked_at,
                                share, family, weights, position.count, unsteady[-1] if unsteady else None):
        if prepared.put_down is not None:
            await _in_her_games_thread(prepared.put_down)
        logger.info("what she found at turn %d is kept for the next game that comes back to it", game.made)


def _worked_out_ahead(prepared: Any, game: _Game, family: Family, weights: Any, legal: list[Move],
                      share: float = 0.0) -> Any:
    """Her answer to this situation, where she worked it out ahead among the choices it offers her now. One from a look
    in a game is checked where the ``share`` of seconds she has now would take a look deeper."""
    if prepared is None:
        return None
    from core.agency.searching_by_kind import Found
    from core.agency.thinking_before_it_comes import among

    position = game.believed
    held = prepared.answer(_a_place(position, game.learned.start, family), among(legal),
                           count=position.count, limit=family.count_to_draw)
    move = next((m for m in legal if held is not None and _named(m) == held.get("move")), None)
    if move is None:
        return None
    # A move that brings back a situation of this game was worked out without the game's history, which a repeat
    # can end: it is checked like any hint (suggestions of 23 November 2026: a key that leaves out repetitions).
    there = after(family, position, move)
    repeats = any(key == there.key() for key in there.seen)
    deeper = share > float(held.get("stands_for", "inf"))
    by = "worked out ahead" if prepared.certified(held, family, weights) and not repeats and not deeper else \
        "worked out ahead, to check"
    known = held.get("unsteady")
    return Found(move, int(held.get("score", 0)), int(held.get("depth", 0)), 0, [move], by=by,
                 unsteady=int(known or 0), accounting={} if known is None else {"judged": "in a game"})


def _held_to_what_can_change(game: _Game, family: Family, legal: list[Move], set_aside: list[Move], found: Any,
                             search_only: Callable[..., Any]) -> Any:
    """Her search's move, held to what can still change after it. A position after which nothing that decides a game
    can ever happen is a draw, whatever her judgement of it: worth a half for certain. Where her judgement of the
    position has turned out worth less than a half (her own curve, or, before she has one, her judgement below even),
    a move after which nothing can change is taken in place of the search's; where it has turned out worth more, a
    move of the search's after which nothing can change is set aside for the best of the rest, kept where that is
    still worth more than a half (suggestions of 23 November 2026, item 18)."""
    from core.agency.searching_by_kind import Found
    from core.agency.what_cannot_change_on_a_board import what_can_change

    if found.move is None:
        return found
    open_moves = [m for m in legal if m not in set_aside]

    def worth(score: int) -> float:
        chance = game.held.chance(score)
        return chance if chance is not None else 0.5 + 0.5 * ((score > 0) - (score < 0))

    def settled_after(move: Move) -> bool:
        return not what_can_change(family, after(family, game.believed, move)).can

    if not what_can_change(family, game.believed).can:
        return found
    here = worth(int(found.score))
    if here < 0.5:
        for move in sorted(open_moves, key=lambda m: m != found.move):
            if settled_after(move):
                logger.info("a move after which nothing can change, a sure draw, over a judgement worth %.2f", here)
                return Found(move, 0, int(found.depth), int(found.nodes), [move], by="nothing can change after it")
    elif here > 0.5 and settled_after(found.move) and len(open_moves) > 1:
        other = search_only([*set_aside, found.move])
        if other.move is not None and worth(int(other.score)) > 0.5:
            logger.info("her move would leave nothing that can change, a sure draw, from a judgement worth %.2f: "
                        "another kept", here)
            return other
    return found


def _checked(hint: Any, now: Any, legal: list[Move], search_only: Callable[..., Any]) -> Any:
    """Keep a proposed move when the current search agrees or measures it at the same depth.

    The restricted search can finish at a different depth. Compare its score
    at the main search's completed depth, within the main search's last
    score change. When the depths cannot be aligned, use the main result.

    The restricted search stops at that depth, since no deeper score is read.
    LIVE 13 December 2026, against Stockfish, it ran for all of its time,
    half her share of the turn: 43 s, once or twice a turn. On one thread,
    on eight positions after 20 s main searches, it reached the main
    search's depth after 0 to 16.9 s, median 7.2.

    It is asked only whether the move is worth as much as the main search's
    within that change, not what it is worth. LIVE 19 December 2026, against
    Stockfish, working the worth out took 29 of her 148 minutes over 44 turns
    and changed the move on 13. MEASURED 20 December 2026 at 80 positions of
    three such games where the two disagreed: asked, it looked at 99 million
    positions for 480. It came to another verdict at 10. Stockfish held the
    two moves level at 8 of those, and at the others 0.01 and 0.02 of a pawn
    apart, one each way. The position keeps the worth the main search found,
    since what comes back is a bound.
    """
    from dataclasses import replace

    origin = str(getattr(hint, "by", "") or "worked out ahead").removesuffix(", to check")
    if now.move is None:
        return replace(hint, by=f"{origin}, not checked")
    if now.move == hint.move:
        return replace(now, by=f"{origin}, checked")
    mark = int(now.score) - max(0, int(now.unsteady))
    alone = search_only([m for m in legal if m != hint.move], deepest=int(now.depth), at_least=mark)
    if alone.move != hint.move:
        return replace(now, by=f"{origin}, not checked at the same depth")
    comparable = alone.score_at_depth(now.depth)
    if comparable is None:
        return replace(now, by=f"{origin}, not checked at the same depth")
    if comparable >= mark:
        return replace(alone, score=now.score, unsteady=now.unsteady, by=f"{origin}, checked")
    return replace(now, by=f"{origin}, and a look now found better")


def _expect_back(game: _Game, family: Family, move: Move, found: Any, prepared: Any = None) -> None:
    """What she expects back from the move she has made: what they answered before in the position it leaves, where
    she has met it, else what a copy of their program answered there most often, run as the world runs it, where she
    prepared it (core/agency/thinking_before_it_comes.py), else the reply her search found best for them; and where it
    leaves her. Nothing when none of these says."""
    game.expected = None
    game.also_expected = None
    mine = after(family, game.believed, move)
    place = _a_place(mine, game.learned.start, family)
    named = game.they_answered.most_often(place)
    if named is None and prepared is not None:
        from core.agency.thinking_before_it_comes import among

        named = prepared.foretold_most(place, among(moves(family, mine)))
    before = next((m for m in moves(family, mine) if _named(m) == named), None) if named else None
    line = list(getattr(found, "line", None) or [])
    strongest = line[1] if getattr(found, "by", "") != "the only move" and len(line) >= 2 and line[0] == move else None
    if before is not None:
        game.expected = (before, after(family, mine, before), family)
        if strongest is not None and _named(strongest) != _named(before):
            # Their best answer, as her search found it, where it is not the one they gave before: looked at too.
            game.also_expected = (strongest, after(family, mine, strongest), family)
        return
    if strongest is None:
        return
    game.expected = (strongest, after(family, mine, strongest), family)


def _think_on_their_time(game: _Game, rehearsing: _Rehearsing, pool: Any, thinks_s: float) -> None:
    """While they think, a look at the position she expects to face after their answer
    (core/agency/thinking_on_their_time.py), with the weights and rules her own turn will search with, so that what it
    finds is in her search's table when her turn comes."""
    if pool is None or game.pondering.busy() or game.expected is None:
        return
    expected, facing, _family = game.expected
    family = game.learned.family(unseen_go_every_way=True)
    if facing.turn != FIRST or not moves(family, facing):
        return
    also = game.also_expected[1] if game.also_expected is not None else None
    if also is not None and (also.turn != FIRST or not moves(family, also)):
        also = None
    game.pondering.start(pool, family, facing, seconds=game.pondering.look_for(game.answers_s, game.last_share or thinks_s),
                         weights=rehearsing.weights_to_play(family), earlier=[*game.earlier, game.believed],
                         threads=max(1, _cores_free() - 1), also=also)


def _held_to_the_areas(game: _Game, areas: Any, found: Any, legal: list[Move],
                       search_only: Callable[..., Any]) -> Any:
    """Give the exact finite-horizon composition a voice in any decision it covered. A better move in its ranking
    is checked against the deep search at the same depth. The approximate area reading can still suggest waiting."""
    from dataclasses import replace

    from core.agency.searching_by_kind import Found

    if areas is None or found.move is None or found.by == "nothing can change after it":
        return found
    if areas.played is not None:
        hers = areas.played[0]
        candidates = set(legal)
        scores = {move: score for _part, move, score in hers.each if move in candidates}
        if hers.complete and hers.deep > 0 and scores.keys() == candidates and found.move in scores:
            best = max(scores, key=scores.__getitem__)
            if scores[best] > scores[found.move]:
                hint = Found(best, 0, hers.deep, 0, [best], by="worked out by the small solver, to check")
                checked = _checked(hint, found, legal, search_only)
                if checked.by == "worked out by the small solver, checked":
                    found = checked
            rank = 1 + sum(score > scores[found.move] for score in scores.values())
            logger.info("small solver compared %d moves at %d plies, best %s (%.2f); played candidate %s (%.2f), "
                        "rank %d", len(scores), hers.deep, _named(best), scores[best], _named(found.move),
                        scores[found.move], rank)
            return replace(found, accounting={**found.accounting,
                                              "small_solver": {"moves": len(scores), "depth": hers.deep, "rank": rank}})

    if areas.choice.weighed is None:
        return found
    from core.cognition.what_each_area_comes_to import changes_nothing, weigh_acts

    choice = areas.choice
    if choice.kind not in ("wait", "neutral"):
        return found
    move = next((m for m in legal if m == choice.weighed.act), None)
    if move is None or move == found.move:
        return found
    # Her own look already chose a move that changes nothing: which of two such moves, the reading cannot say.
    if any(weighed.act == found.move and changes_nothing(weighed, areas.readings)
           for weighed in weigh_acts(areas.readings)):
        return found
    hint = Found(move, int(found.score), int(found.depth), 0, [move], by="worked out area by area, to check")
    held = _checked(hint, found, legal, search_only)
    if held.by == "worked out area by area, checked":
        game.area_kind, game.area_outlasts = choice.kind, choice.outlasts
        logger.info("the board read area by area chose to %s, and her look found it no worse: %s", choice.kind,
                    _named(move))
    return held


def _work_out_what_they_can_do(game: _Game, rehearsing: _Rehearsing, pool: Any, thinks_s: float) -> None:
    """While they think: every move they can make in each area of the board she left them, and her answer to each,
    worked out as deep as the time they are likely to take allows (core/cognition/what_each_area_comes_to.py
    ``what_can_happen``). Not what they will do: what they can, so that whichever they choose, her answer is already
    worked out."""
    if pool is None or game.believed.turn == FIRST:
        return
    key = game.believed.key()
    if game.mapping is not None and game.mapping[0] == key:
        return
    family = game.learned.family(unseen_go_every_way=True)
    worth = dict(rehearsing.weights_for(family).worth)
    seconds = game.pondering.look_for(game.answers_s, game.last_share or thinks_s)
    position = game.believed
    game.mapping = (key, pool.submit(family, position, worth, plies_at_most=10, seconds=seconds))


def _answer_worked_out_on_their_time(game: _Game, family: Family, legal: list[Move]) -> Any:
    """Her answer to the move they made, where she worked it out on their time from the position before it: a hint for
    her look now to check, as an answer worked out before the game is."""
    from core.agency.searching_by_kind import Found

    if game.mapping is None or game.last_followed is None:
        return None
    key, work = game.mapping
    # Worked out from the position their move was made in, and that move the last one followed: else it answers
    # something else.
    if not game.earlier or game.earlier[-1].key() != key or game.believed.turn != FIRST:
        return None
    if not work.done() or work.cancelled():
        return None
    if work.exception() is not None:
        # Worked out in a process of its own: a failure there is said here, or nothing would say it.
        logger.info("what each side could do was not worked out on their time (%s: %s)",
                    type(work.exception()).__name__, work.exception())
        return None
    theirs = game.last_followed
    counters, _found = work.result()
    held = counters.get((theirs.start, theirs.end, theirs.becomes))
    if held is None or held[0] is None:
        return None
    answer, comes_to, deep = held
    move = next((m for m in legal if (m.start, m.end, m.becomes) == (answer.start, answer.end, answer.becomes)), None)
    if move is None:
        return None
    game.counter_deep = deep
    return Found(move, int(comes_to), deep, 0, [move], by="worked out on their time, to check")


def _was_expected(game: _Game, move: Move) -> bool:
    """Whether their move is the one she expected, counted."""
    expected, game.expected = game.expected, None
    if expected is None:
        return False
    game.foreseeable += 1
    if _named(expected[0]) == _named(move):
        game.foreseen += 1
        return True
    return False


#: Her own use of the machine, averaged over the same span as its load: the processor time she had used when last
#: asked, when that was, and how many cores she has kept busy.
def _cores_kept_busy_by_others(took: dict) -> float | None:
    """How many cores the machine kept busy with work other than hers through a look, on average: its processors' busy
    time over the look less her own, over how long the look took. None where the machine's could not be read."""
    import math

    spent_s, busy_s = float(took.get("ms") or 0) / 1000.0, float(took.get("machine_busy_s", math.nan))
    if spent_s <= 0 or not math.isfinite(busy_s):
        return None
    return max(0.0, busy_s - float(took.get("own_s") or 0.0) - float(took.get("system_s") or 0.0)) / spent_s


_HER_OWN: dict[str, float | None] = {"used": None, "at": None, "cores": 0.0}


def _her_own_cores() -> float:
    """How many cores her own process has kept busy, averaged as the machine's one-minute load is: each span since she
    last asked weighs in by how much of the minute it is."""
    import math
    import time

    from core.runtime.cpu_sampler import LOAD_SPAN_S

    used, now = time.process_time(), monotonic_time()
    was_used, was_at = _HER_OWN["used"], _HER_OWN["at"]
    _HER_OWN["used"], _HER_OWN["at"] = used, now
    if was_used is None or was_at is None or now <= was_at:
        return float(_HER_OWN["cores"] or 0.0)
    kept = math.exp(-(now - was_at) / LOAD_SPAN_S)
    _HER_OWN["cores"] = float(_HER_OWN["cores"] or 0.0) * kept + max(0.0, used - was_used) / (now - was_at) * (1 - kept)
    return float(_HER_OWN["cores"])


def _cores_free() -> int:
    """How many of the machine's cores nothing else is using now, to think with: its cores less what others keep busy
    over the last minute (what competes with her for them less her own use: what runs at a lower priority yields to
    her, as the processes do that gather her lessons), and one at the least. LIVE 21 November 2026 her search ran on one
    of eighteen; in a test world four times the time to think took her from 0.396 to 0.708 against Stockfish held to
    depth 4 (24 games each). LIVE 23 November 2026, game 26, her own searchers' load was taken for someone else's: a
    turn on fifteen threads looked at 9.4 million positions, and three turns later one on a single thread at 0.6
    million."""
    import os

    from core.runtime.cpu_sampler import measured_competing_cores

    cores, busy = os.cpu_count() or 1, measured_competing_cores()
    if busy is None:
        return 1
    return max(1, min(cores, int(cores - max(0.0, busy - _her_own_cores()))))


def _would_settle(game: _Game, square: tuple[int, int]) -> int:
    """How many of the ways her rules are unsure of, for the piece of hers on ``square``, one look at what the game
    offers it would settle: those whose first landing from there is on the board and not held by her own side, so the
    game either offers it or withholds it. A belief she cannot rely on is asked of the world where asking is cheap."""
    position = game.believed
    _side, kind = position.cells[square]
    steps = game.learned.family().kinds.get(kind)
    if steps is None:
        return 0
    rows, columns = game.learned.rows, game.learned.columns
    settled = 0
    for step in steps.steps:
        if step.sure or (step.only_unmoved and square not in position.unmoved):
            continue
        for forward, right in step.offsets:
            there = (square[0] + forward, square[1] + right)
            held = position.cells.get(there)
            if 0 <= there[0] < rows and 0 <= there[1] < columns and (held is None or held[0] != FIRST):
                settled += 1
    return settled


def _room_to_learn(game: _Game, spent: float, share: float, probes: int) -> bool:
    """Whether her turn has room to pick up one more piece to learn from: learning and thinking split the turn evenly,
    since nothing says which of the two this move needs more. The first piece of a turn too, once she knows what picking
    one up costs: LIVE 21 November 2026, game 11, late turns with 2.4 s of clock spent 1.6 s of it on one piece."""
    if not probes and not game.probes_timed:
        return True
    return spent + game.probe_s <= share / 2


def _looks_first(game: _Game, *, pressed: bool = False, unseen: bool = False, away: bool = False) -> bool:
    """Whether she picks the piece up to see what the game offers before she moves it: on every move until her rules
    have earned going without (core/cognition/how_far_to_go_before_looking.py), and then on every move they have not.
    Always while her piece that must be kept safe is attacked (``pressed``): that is where a game narrows what it
    offers most, and where her rules have seen it least. Always for a kind she has never seen go, or a move her rules
    allow on fewer than SEEN_TO_BELIEVE sightings of the kind going that way (``unseen``): what she searched it with is
    a guess, and what her rules earned elsewhere says nothing of it. Always on her return from something else she went
    off to while the game waited (``away``): what she saw before she left is a place she marked, and not the board."""
    if not pressed and not unseen and not away and game.unlooked + 1 < game.far.how_many(trusted=game.far.how_often_it_held):
        game.unlooked += 1
        return False
    game.unlooked = 0
    return True


def _the_most_a_look_may_take(thinks: float, on_her_clock: bool, left: float | None) -> float:
    """The most a turn's look may take where another depth is still likely to change her answer. On her clock,
    SPENDS_AT_MOST of what the turn means to take, and never more than LEFT_AT_MOST of what is left on it. With no
    clock to keep, as long as she would wait on theirs: held to what a clock would allow, LIVE 25 November 2026 46 of
    her 173 turns against Stockfish thought for that bound or longer, in games no clock was kept in."""
    if on_her_clock and left is not None:
        return max(thinks, min(SPENDS_AT_MOST * thinks, LEFT_AT_MOST * max(0.0, left)))
    if not on_her_clock:
        return max(SPENDS_AT_MOST * thinks, NO_ANSWER_AFTER_S)
    return thinks


def _time_to_spare(left_s: float, share: float, moves_left: int, thinks: float) -> float:
    """With no clock to keep, the time a turn has beyond her share, as her whole mind is told it and a longer look at a
    hard decision may take: what is left of the time she was given, less her share for the moves still to come, and
    never more than any look of hers may take with no clock (``_the_most_a_look_may_take``). LIVE 30 November 2026, in a
    game against Stockfish with an hour given, a hard decision at her fortieth move was looked at for what was left of
    the hour less her share: no move for over seven minutes, with the other side waiting."""
    beyond_her_share = left_s - share * max(1, moves_left)
    return min(beyond_her_share, _the_most_a_look_may_take(thinks, False, None))


def _their_pace(game: _Game | None, otherwise: float) -> float:
    """With no clock to share, as long as the other side takes, and never less than ``otherwise``: the middle of the
    times it has taken to answer her this game. What they take says how long a turn may run here, not how long hers
    must, since without a clock a slow turn costs her nothing. LIVE 24 November 2026, an untimed game against
    Stockfish 19: it took about five seconds a move and she four, and the moves that lost were tactics thirteen and
    fourteen moves deep that eight seconds of her looking finds. The next game it answered in about a second and a
    half, and her turns, held to that, thought for a fifth of a second."""
    answered = sorted(game.answers_s) if game is not None else []
    if not answered:
        return otherwise
    middle = len(answered) // 2
    pace = answered[middle] if len(answered) % 2 else (answered[middle - 1] + answered[middle]) / 2
    return max(otherwise, pace)


async def _her_share_of_the_turn(clock: Callable[[], Awaitable[float | None]] | None, rehearsing: Any, game: _Game,
                                 thinks_s: float, clock_began: float, *, ends_at: float, goes_on_after: bool,
                                 paced_s: float | None) -> tuple[float, bool, bool]:
    """Her share of this turn, whether it is on her clock, and whether it fits before ``ends_at``.

    A game kept to go on after that end, on a board with no clock, is not hurried to it. LIVE 7 December 2026 a
    practice game against Stockfish was held to the 14 minutes of her practice: her share fell from 13 s a move to 0.2
    s, and at move 36, on half a second, she took a pawn that lost the ending. Looked at for 40 s, her own search keeps
    the king back instead."""
    hurried_to = None if goes_on_after and game.count.value is None else ends_at
    share, on_her_clock = await _time_for_a_move(clock, rehearsing, game.made, thinks_s, game, clock_began,
                                                 ends_at=hurried_to, paced_s=paced_s)
    fits = hurried_to is not None or ends_at - monotonic_time() >= share + game.finish_s
    if on_her_clock:
        game.last_share = share
    elif clock is not None and game.last_share:
        # Her clock went on running while it could not be read. LIVE 21 November 2026, game 10, four late turns read no
        # clock and were given four seconds of thought where the last reading left her one or two.
        share, on_her_clock = game.last_share, True
    return share, on_her_clock, fits


async def _time_for_a_move(clock: Callable[[], Awaitable[float | None]] | None, rehearsing: _Rehearsing, made: int,
                           otherwise: float, game: _Game | None = None,
                           clock_began: float | None = None, ends_at: float | None = None,
                           paced_s: float | None = None) -> tuple[float, bool]:
    """The part of her clock this turn may take, and whether it came from a clock: the time she has left over the
    moves she expects still to make, where the game shows her clock and her rehearsal says how long its games run;
    ``otherwise``, to think for, where it does not. Where the task the game is played in must end by ``ends_at``, that
    end gives her time too (core/cognition/the_time_she_is_given.py), and the tighter of the two is kept.

    Where the game is paced (``paced_s``), that time is hers: it is shared over the moves she expected the game to
    take when it began, less what handling a move has cost her, and the tighter of that and the rest is kept. The time
    the other side takes to answer is theirs and is not taken from it. The share holds steady when the game runs longer
    than she expected. LIVE 5 December 2026 an untimed game against Stockfish was paced against the hour its task had
    left: her share went from 47 s at move 15 to 0.3 s at move 61, and she played her last forty moves on 0.3 s of
    thought each. With no end given, the pace is kept on its own. LIVE 17 December 2026 Stockfish at full strength took
    15 s a move, and each was taken from her pace: an hour over the 57 moves she expected gave her 45 s a move where
    the same hour of her own gives her a minute.

    The time she has left is her own count of her clock, where she keeps one: the clock is read on her turn only where
    she has no count yet, or her count may be off by more than a turn's share and their answers came too fast to read
    it on their time. LIVE 21 November 2026, game 16, reading it took half a second of every turn, and by her
    thirtieth move her turns had a second and a half to think in."""
    from core.cognition.the_time_she_is_given import a_share_of_what_is_left

    read = await _time_on_her_clock(clock, rehearsing, made, otherwise, game, clock_began)
    moves_left = rehearsing.moves_left(made)
    if game is not None:
        game.clock_shown = read[1]
    if (ends_at is None and paced_s is None) or game is None or moves_left <= 0:
        return read
    before_the_end = (None if ends_at is None else
                      a_share_of_what_is_left(ends_at - monotonic_time(), moves_left, game.answers_s, game.handling_s))
    if paced_s is not None:
        if not game.expected_moves:
            game.expected_moves = made + moves_left
        paced = a_share_of_what_is_left(paced_s, game.expected_moves, (), game.handling_s)
        if paced is not None and (before_the_end is None or paced < before_the_end):
            before_the_end = paced
    if before_the_end is not None and (not read[1] or before_the_end < read[0]):
        return before_the_end, True
    return read


def _looks_unhurried(game: _Game, on_her_clock: bool) -> bool:
    """Whether a look of hers this turn is unhurried: no clock the game shows runs on it. A share she set herself, by
    her pace or by what is left before the task's end, is counted as her clock, but nothing is lost where a look gives
    back what it did not need, and the end is already in the share. LIVE 20 December 2026, against Stockfish with no
    clock shown, the four looks of her rehearsal each ran to three times her share, by the rule for a look on a clock:
    the stop for a look no clock runs on, matched against the way she played the night before, was never reached.
    Where the task's end was still taken for a clock, her first look took 213 s again."""
    return not on_her_clock or not game.clock_shown


async def _time_on_her_clock(clock: Callable[[], Awaitable[float | None]] | None, rehearsing: _Rehearsing, made: int,
                             otherwise: float, game: _Game | None = None,
                             clock_began: float | None = None) -> tuple[float, bool]:
    """The part of the game's clock this turn may take, and whether it came from her clock (``_time_for_a_move``)."""
    if clock is None:
        return _their_pace(game, otherwise), False
    moves_left = rehearsing.moves_left(made)
    if moves_left <= 0:
        return _their_pace(game, otherwise), False
    began = monotonic_time() if clock_began is None else clock_began
    if game is not None and game.count.value is not None and not game.count.must_read(game.count.value / moves_left):
        return max(0.2, (game.count.value - (monotonic_time() - began)) / moves_left), True
    try:
        left = await clock()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("her clock was not read (%s)", exc)
        return _their_pace(game, otherwise), False
    if left is None:
        return _their_pace(game, otherwise), False
    if game is not None:
        # Her count begins from it, as the clock showed when it began to run this turn.
        game.count.read(left + (monotonic_time() - began))
    return max(0.2, left / moves_left), True


async def _read_her_clock_while_it_stands(clock: Callable[[], Awaitable[float | None]], rehearsing: _Rehearsing,
                                          game: _Game) -> None:
    """Her clock read on their time, where her count of it may by now be off by more than a turn's share of it: a
    clock that stands still reads exactly, and the reading costs her nothing of it. Only where the reading will be
    done before their answer comes, as their answers have come: an answer that comes while she reads is seen late, on
    her clock."""
    count = game.count
    moves_left = max(1, rehearsing.moves_left(game.made))
    if count.value is not None and not count.must_read(count.value / moves_left):
        return
    waited = monotonic_time() - game.waiting_since
    if game.answers_s and waited + game.read_s > min(game.answers_s):
        return
    began = monotonic_time()
    try:
        left = await clock()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("her clock was not read (%s)", exc)
        return
    finally:
        game.read_s = max(game.read_s, monotonic_time() - began)
    if left is not None:
        if count.value is not None:
            logger.info("her clock read %.1f s where her count said %.1f s", left, count.value)
        count.read(left)


#: The coarsest a game's clock shows its time: a whole second.
A_CLOCK_SHOWS_S = 1.0


def _unseen_between(held: Position, cells: dict, turn: int) -> int:
    """How many moves her record of the game holds as unseen where she lost the thread of them and went by the board:
    none where the board stands on the squares she held (only how pieces look differs: a misreading, not a move), else
    one where whose turn it is changed and two where it did not, the fewest moves that could have made it. What was
    made is not known; that something was, and on which side of the pairs it falls, is. LIVE 25 November 2026 four of
    her ten records since the night before went on past a lost thread as if nothing had been missed, and one had a man
    take from a square no man of theirs had stood on."""
    if set(cells) == set(held.cells):
        return 0
    return 1 if turn != held.turn else 2


async def _whose_turn_by_the_clock(clock: Callable[[], Awaitable[float | None]] | None) -> int:
    """Whose turn it is, where the game shows her clock: hers where it runs. Hers where there is no clock to read, since
    a turn that is not hers is found out the moment the game offers her nothing."""
    if clock is None:
        return FIRST
    try:
        one = await clock()
        # A second apart, and a reading's own time on top: a running clock has shown a change by then.
        await asyncio.sleep(A_CLOCK_SHOWS_S)
        two = await clock()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("her clock was not read (%s)", exc)
        return FIRST
    if one is None or two is None:
        return FIRST
    return FIRST if two < one else SECOND


def _what_arrived_changed(seat: Seat, picture: Any, shown: dict, believed: dict,
                          others: dict[int, set[str]] | None = None, landed: tuple[int, int] | None = None) -> dict:
    """A piece that has just come to its far row with a look like no kind she knows is a kind of its own, the look
    kept as one: a piece the game changed there. LIVE-like 22 November 2026, a man crowned on the far row was read as
    the man it had been, and every move it made after was learned as a man's, backwards and taking backwards.
    ``others`` holds, for each side, the kinds only the other side has held, which a piece of that side is not;
    ``landed`` is where the last move she followed came to, whose piece has just arrived though her board has it."""
    out = dict(shown)
    for square, (side, kind) in shown.items():
        far = seat.rows - 1 if side == FIRST else 0
        if kind is None and square[0] == far and (believed.get(square, (None,))[0] != side or square == landed):
            row, column = seat.seen_square(square)
            among = None
            if others is not None:
                among = {i for i in range(len(seat.looks.kinds)) if str(i) not in others.get(side, set())}
            learned = seat.looks.learn_at(picture, seat.lattice, row, column, among)
            if learned is not None:
                out[square] = (side, str(learned))
    return out


def _from_her_move_shown(seat: Seat, seen: PiecesSeen, game: _Game, session: BoardSession | None,
                         others: dict[int, set[str]]) -> tuple[list[Move], dict] | None:
    """Her move she saw shown, and the answer to it if one has been made, where the board read as her move left it
    shows just that: the moves, and the board so read. None where it does not, and the board is read as it was before.

    A look she cannot read on a square takes its side from the board she reads against, and her move was seen shown
    on the board as her move left it. Read against the board before it, the square her move took on holds the side of
    the piece taken there, so the same picture says two things. LIVE 9 December 2026 her king took on e2, was seen
    there, and was checked there by the answer; drawn under the game's glow, read against the board before her move,
    it was the piece it had taken, and her king was believed gone to g1 and taken. Every move she sent after was one
    the game refused, and the game was given up three times as unconfirmed."""
    confirmed = session.confirmed_move if session is not None else None
    if confirmed is None or game.believed.turn != FIRST:
        return None
    family = game.learned.family()
    made = after(family, game.believed, confirmed)
    # Where her piece landed, a look her side never held is a mark over it, as anywhere else, but on its far row, the
    # one row her rules make a piece another kind on.
    held = made.cells.get(confirmed.end)
    far = held is not None and game.learned._row_from_its_back(held[0], confirmed.end) == game.learned.rows - 1
    shown = _read_against(seat.as_rules(seen), made.cells, others, _held_by_each(game.learned),
                          confirmed.end if far else None, game.most_each_can_have())
    if _agrees(shown, made.cells):
        return [confirmed], shown
    answer = moves_seen(made, shown, made.turn, family)
    if answer is None or len(answer) != 1:
        return None
    return [confirmed, *answer], shown


def _with_the_sides_read(read: dict, shown: dict) -> dict | None:
    """``shown``, the board read against the board she holds, with the side read kept on every square where a look she
    could not read took its side from her board instead: None where there is no such square.

    A piece that takes another stands where the piece it took stood, so the side on that square changes, and the
    piece that took it is drawn on whatever marks the game puts on a square a move came to. Its look unread there,
    its side taken from her board, the piece that took is the piece it took. LIVE 17 December 2026, move 74 against
    Stockfish at full strength in En Croissant: their queen took her pawn beside her king, which stood in check under
    the game's glow. Read on the square the move came to, the queen's look was unread and her side was dark, and
    against her board it read as her pawn. She waited six minutes for an answer already on the board."""
    differs = {square: (side, None) for square, (side, kind) in read.items()
               if kind is None and square in shown and shown[square][0] != side}
    return {**shown, **differs} if differs else None


def _allowed_in_turn(family: Family, position: Position, made: list[Move]) -> bool:
    """Whether her rules allow each of ``made``, each from where the one before it left the board."""
    for move in made:
        if not a_move_her_rules_allow(family, position, move):
            return False
        position = after(family, position, move)
    return True


def _the_same_act(one: Move, other: Move) -> bool:
    """Whether two moves are one act: the same piece from the same square to the same square, taking on the same
    square, with the same partner. What a piece became is read from the board, so it is not compared."""
    return (one.start, one.end, one.taken_at, one.partner, one.via, one.also_taken) == (
        other.start, other.end, other.taken_at, other.partner, other.via, other.also_taken)


def _what_she_did_and_the_sides_read(game: _Game, read: dict, shown: dict, seen_moves: list[Move] | None,
                                     sent: Move | None) -> tuple[list[Move] | None, dict]:
    """The moves that explain the board, and the board as read, checked against what she knows of her own move and
    against the sides she read.

    A move of hers that the board showed made (``sent``) is what she did. A board explained with a different move of
    hers is explained wrongly, whatever else it fits: it is not explained.

    Where no move her rules allow explains the board as read against hers, the board with the sides she read
    (``_with_the_sides_read``) is explained instead, where moves her rules allow explain it, each in turn. Her board's
    side stays first, so a piece under a mark that colours it (the glow round a piece under attack) keeps its side
    wherever her board explains what is seen. LIVE 17 December 2026 her move and their answer landed between two of her
    looks; the answer took on a square she held, and read against her board the square was hers still. "Her royal
    piece stepped and took a queen three squares away" was the only explanation, it went into her record, and from then
    on her board held no queen of theirs and the board as read agreed with it."""
    family = game.learned.family()
    if seen_moves and sent is not None and not _the_same_act(seen_moves[0], sent):
        seen_moves = None
    if seen_moves is not None and _allowed_in_turn(family, game.believed, seen_moves):
        return seen_moves, shown
    with_sides = _with_the_sides_read(read, shown)
    if with_sides is not None:
        found = moves_seen(game.believed, with_sides, game.believed.turn, family)
        if (found and _allowed_in_turn(family, game.believed, found)
                and (sent is None or _the_same_act(found[0], sent))):
            return found, with_sides
    return seen_moves, shown


def _what_her_rules_outweigh(game: _Game, shown: dict, seen_moves: list[Move] | None) -> tuple[list[Move] | None, dict]:
    """The moves that explain the board, and the board as read, where one look is all that keeps a move her rules allow
    from explaining it.

    A piece that has come to a square and is read there as another kind than it was, where her rules make no piece
    another kind, is either a change she has never seen or a look read wrong. Where one move her rules allow explains
    every other square, and the piece that made it is of a kind that could have come there, the look is what is wrong: it
    is read as unread, and remembered, so that the same look of the same piece is not asked about at every turn
    (``_Game.outweighed``). LIVE 17 December 2026 "their rook went from h4 to h2, which becomes a pawn" was believed
    on one look, though a rook goes there and no piece of that game becomes another a row short of its far one."""
    family = game.learned.family()
    if seen_moves is not None and _allowed_in_turn(family, game.believed, seen_moves):
        return seen_moves, shown
    held = game.believed.cells
    ways = []
    for square, (side, kind) in shown.items():
        if kind is None or held.get(square, (None,))[0] == side:
            continue
        if game.learned._row_from_its_back(side, square) == game.learned.rows - 1:
            continue
        unread = {**shown, square: (side, None)}
        found = moves_seen(game.believed, unread, game.believed.turn, family)
        if (not found or square not in {move.end for move in found}
                or not _allowed_in_turn(family, game.believed, found)):
            continue
        position = game.believed
        for move in found:
            position = after(family, position, move)
        stands = position.cells.get(square)
        if stands is not None and stands[0] == side and stands[1] != kind:
            ways.append((found, unread, square, stands, kind))
    if len(ways) != 1:
        return seen_moves, shown
    found, unread, square, piece, kind = ways[0]
    game.outweighed[square] = (piece, kind)
    logger.info("a piece come to %s was read as %s, which no move her rules allow makes it; %s explains the rest of the "
                "board, and she goes by that", square, kind, " and ".join(map(_named, found)))
    return found, unread


def _without_what_was_outweighed(game: _Game, shown: dict) -> dict:
    """The board read, with a look her rules outweighed read as unread for as long as the piece it is of stands there."""
    for square, (piece, kind) in list(game.outweighed.items()):
        if game.believed.cells.get(square) != piece:
            del game.outweighed[square]
        elif shown.get(square) == (piece[0], kind):
            shown = {**shown, square: (piece[0], None)}
    return shown


def _the_last_change_read_with_its_sides(game: _Game, read: dict) -> list[Move] | None:
    """The moves that explain the board as it stands from where she stood before the moves she followed last, with the
    side read kept on every square where a piece whose look went unread took its side from her board instead
    (``_with_the_sides_read``): None where there is no such square, where no moves her rules allow explain it so, or
    where the moves she followed are what explain it.

    Asked where her judgement moved far more than one turn has moved it in this game (``_Game.moved_far``): a board
    read wrongly and explained by moves that fit the wrong reading agrees with her record from then on, and only how
    far it moves her judgement shows it. LIVE 15 to 17 December 2026, in three of her eight costliest moves against
    Stockfish at full strength her judgement jumped by 7 to 8.5 in one turn where the game had not moved, and her own
    look at the board as it stood chose well each time. A move of hers the board showed made stays the one she made
    (``_Game.followed_sent``): no explanation that makes it another is taken."""
    if not game.followed_last or game.followed_from is None:
        return None
    at, _played_at, before = game.followed_from
    if len(game.earlier) != at + len(game.followed_last) or game.earlier[at] is not before:
        return None
    sides = _with_the_sides_read(read, dict(game.believed.cells))
    if sides is None:
        return None
    family = game.learned.family()
    found = moves_seen(before, sides, before.turn, family)
    if not found or not _allowed_in_turn(family, before, found):
        return None
    if len(found) == len(game.followed_last) and all(map(_the_same_act, found, game.followed_last)):
        return None
    if before.turn == FIRST and game.followed_sent is not None and not _the_same_act(found[0], game.followed_sent):
        return None
    return found


def _followed_again(game: _Game, found: list[Move]) -> None:
    """Her record taken back to where she stood before the moves she followed last, and ``found`` followed from there
    instead, as the moves of each side were counted."""
    at, played_at, before = game.followed_from
    theirs_then = sum(1 for position in game.earlier[at:] if position.turn != FIRST)
    game.believed = before
    del game.earlier[at:]
    del game.played[played_at:]
    game.theirs = max(0, game.theirs - theirs_then)
    for move in found:
        if game.believed.turn != FIRST:
            game.theirs += 1
        game.follow(move)
    game.followed_last = list(found)
    game.followed_from = (at, played_at, before)


def _where_it_may_have_become(game: _Game, landed: tuple[int, int] | None) -> tuple[int, int] | None:
    """Where the last move she followed came to, if a piece can have become another kind there: on its far row, the
    only row her rules make one another kind on (how_the_pieces_move.becomings); else None."""
    held = game.believed.cells.get(landed) if landed is not None else None
    if held is None or game.learned._row_from_its_back(held[0], landed) != game.learned.rows - 1:
        return None
    return landed


def _only_the_others(learned: HowThePiecesMove) -> dict[int, set[str]]:
    """For each side, the kinds only the other side has held. In a game whose two sides look different, a look of
    the other side's on a piece is a misreading of it."""
    first, second = learned.kinds_of(FIRST), learned.kinds_of(SECOND)
    return {FIRST: second - first, SECOND: first - second}


def _held_by_each(learned: HowThePiecesMove) -> dict[int, set[str]]:
    """For each side, the kinds it has surely held: those it began with, and what they were seen to become as often
    as a way is believed on. A becoming seen once may be the very mark this tells apart from a piece: LIVE 25 November
    2026 the glow round her royal piece, read once on a square a move had landed on, was counted as her royal kind
    becoming the glow's look, and would have let the glow through again."""
    from core.agency.how_the_pieces_move import SEEN_TO_BELIEVE

    held = {}
    for side in (FIRST, SECOND):
        kinds = {kind for owner, kind in learned.start.values() if owner == side}
        more = set(kinds)
        while more:
            far = learned.rows - 1
            more = {other for kind in more for other, seen in learned.became_at.get(kind, {}).get(far, {}).items()
                    if seen >= SEEN_TO_BELIEVE} - kinds
            kinds |= more
        held[side] = kinds
    return held


def _without_marks_where_nothing_stood(shown: dict, believed: dict) -> dict:
    """The board read without the looks she could not read on squares she held empty."""
    return {square: held for square, held in shown.items() if held[1] is not None or square in believed}


def _a_move_beside_marks(believed: Position, shown: dict, family: Family) -> tuple[list[Move], dict] | None:
    """The board read as one move of the side to move or none, with every look of the other side on a square empty
    before and after it set aside as a mark: where exactly one move, or none, explains the rest of what is seen. A piece
    only comes to an empty square by a move, and the other side has made none, so a look of theirs where nothing stood
    is no piece, though it reads as a kind she knows (the dots a picked-up piece's squares show). LIVE 14
    December 2026, her third move against Stockfish at full strength, a knight of hers showed its squares as Stockfish
    answered, they read as pieces, no move explained the board, and the game was given up 90 s later as out of sight."""
    held = believed.cells
    found = []
    for move in [None, *moves(family, believed)]:
        cells = held if move is None else after(family, believed, move).cells
        kept = {square: look for square, look in shown.items() if square in cells or square in held}
        if any(shown[square][0] == believed.turn for square in set(shown) - set(kept)):
            continue
        if len(kept) < len(shown) and _agrees(kept, cells):
            found.append(([] if move is None else [move], kept))
            if len(found) > 1:
                return None
    return found[0] if found else None


def _read_against(shown: dict, believed: dict, others: dict[int, set[str]] | None = None,
                  held: dict[int, set[str]] | None = None, landed: tuple[int, int] | None = None,
                  most: Counter | None = None) -> dict:
    """The board read, where a piece's look was unread taking its side from the board she holds: a mark that changes
    how a piece looks (a glow round a piece under attack) changes its colour as well, and a piece does not change side
    where it stands. A piece read as a kind only the other side has held (``others``) is read as unread: LIVE-like
    22 November 2026 a dark man crowned on its far row was read as a light man, and the backward moves it made after
    taught her own men to step back.

    Nor does a piece become another kind where it stands: a piece of a side, on a square where she holds a piece of
    that side that did not just land there (``landed``), read as a kind its side has never held (``held``: at the start
    or by becoming), is a mark over it and read as unread. LIVE 25 November 2026 her royal piece, under attack, was
    drawn with a glow her kept looks held as a look of its own; read as that, it was no longer the piece the game
    keeps safe, and twice she moved as if it were not attacked.

    And a side has no more of a kind than it can (``most``, _Game.most_each_can_have): a piece read where it stands as
    one more of a kind than that is read wrong. LIVE 21 December 2026 her queen, come to e1, was read as a bishop at
    every look: a third bishop, where she had begun with two. No move explained the board, and two games lost the
    thread there."""
    out = dict(shown)
    read_of = Counter(believed[at] if look[1] is None and believed.get(at, (None,))[0] == look[0] else look
                      for at, look in shown.items())
    for square, (side, kind) in shown.items():
        if others is not None and kind is not None and kind in others.get(side, set()):
            out[square] = (side, None)
            kind = None
        elif (held is not None and kind is not None and square != landed and square in believed
              and believed[square][0] == side and believed[square][1] != kind and kind not in held.get(side, set())):
            out[square] = (side, None)
            kind = None
        elif (most is not None and kind is not None and square != landed and square in believed
              and believed[square][0] == side and believed[square][1] != kind
              and read_of[(side, kind)] > most[(side, kind)]):
            out[square] = (side, None)
            kind = None
        if kind is None and square in believed:
            out[square] = (believed[square][0], None)
    return out


async def _made_as_offered(seat: Seat, look: Look, click: Click, picture: Any, game: _Game, family: Family,
                           offers: dict[tuple[int, int], set], tell: Callable[[str], None],
                           session: BoardSession | None = None, *, weights: Any = None) -> None:
    """A move the game offers, made where her rules give her none: what the game offers is what the game allows."""
    from core.agency.what_each_area_of_a_board_comes_to import compare_offered_moves

    choices = [Move(start, end, taken_at=end if game.believed.cells.get(end, (FIRST,))[0] != FIRST else None)
               for start, ends in sorted(offers.items()) for end in sorted(ends)]
    move = choices[0]
    because = "the move the game offers me."
    if len(choices) > 1:
        compared = await _in_her_games_thread(compare_offered_moves, family, game.believed, choices, weights,
                                           seconds=max(STILL_S, OFFERS_SHOW_S))
        move = compared.act
        because = f"after comparing the {len(compared.each)} moves the game showed me."
        logger.info("small solver compared offered moves at %d plies: %s", compared.deep,
                    [(_named(candidate), score) for _board, candidate, score in compared.each])
    if not await _as_it_was(seat, look, picture):
        return
    act = game.did.proposed(_as_played(game, move))
    game.did.attempted(act)
    if not await _send_move(seat, click, picture, move, OFFERS_SHOW_S, game, act, session):
        return
    if await _comes_to_show(seat, look, game, move):
        await _record_confirmed_move(game, move, act, session)
        mine = said_of_a_move(family, game.believed, move, game.learned, game.first_is_hers)
        tell(f"I played {mine}, {because}")
        _expect_back(game, family, move, None)
        _goes_on(game, family, move, None, mine, because)
        _the_untaken_were_refused(game)


async def _what_the_game_still_offers(seat: Seat, look: Look, click: Click, picture: Any,
                                      position: Position, *, excluding: set | None = None,
                                      until: float | None = None) -> dict[tuple[int, int], set] | None:
    """Her pieces picked up in turn, those with room around them first, until the game offers one of them anything:
    one is enough to know the game goes on, and her clock is running. None where nothing is known of it: no piece's
    answer could be read, or ``until`` came before every piece was asked after."""
    offered: dict[tuple[int, int], set] = {}
    mine = [square for square, (side, _kind) in position.cells.items() if side == FIRST]
    asked: list[str] = []
    read = 0
    for square in sorted(mine, key=lambda sq: -_room_around(position, sq)):
        if until is not None and monotonic_time() >= until:
            return None
        squares = await _offers_for(seat, look, click, picture, square)
        asked.append(f"{square}: {'unread' if squares is None else len(squares)}")
        read += squares is not None
        if squares and any((square, end) not in (excluding or ()) for end in squares):
            offered[square] = squares
            break
    if not offered:
        logger.info("the game, asked piece by piece, offers her nothing more: %s", "; ".join(asked))
    return offered if read else None


def _agrees(shown: dict, believed: dict) -> bool:
    """Whether the board seen is the board held: the same squares, each with the same side, and the same kind where
    the kind was read."""
    return set(shown) == set(believed) and all(
        shown[sq][0] == believed[sq][0] and shown[sq][1] in (None, believed[sq][1]) for sq in shown)


def _what_differs(believed: dict, shown: dict, seat: Seat) -> str:
    """The squares where the board she holds and the board she sees part, named as the board names them."""
    differ = sorted(sq for sq in set(believed) | set(shown) if believed.get(sq) != shown.get(sq))
    return "; ".join(f"{_square_named(sq, True, seat.rows, seat.columns)} held {believed.get(sq)} seen {shown.get(sq)}"
                     for sq in differ)


def _room_around(position: Position, square: tuple[int, int]) -> int:
    """Empty squares within two of a square."""
    r, c = square
    return sum(1 for dr in range(-2, 3) for dc in range(-2, 3)
               if (dr or dc) and (r + dr, c + dc) not in position.cells)


def _times_offered(learned: HowThePiecesMove, kind: str) -> int:
    ways = learned.seen.get(kind, {})
    return sum(w.moved_to_empty + w.took for w in ways.values())


async def _comes_to_show(seat: Seat, look: Look, game: _Game, move: Move) -> bool:
    """Whether the board comes to show her move made, alone or answered already. It is followed by whoever reads the
    board next, as moves seen."""
    ends_at = monotonic_time() + MOVE_SHOWS_S
    family = game.learned.family(unseen_go_every_way=True)
    expected = after(family, game.believed, move)
    # Where her piece lands, a look of another kind is a mark over it or read wrong, as anywhere else, but on its far
    # row, the one row her rules make a piece another kind on.
    came = expected.cells.get(move.end)
    may_become = (move.end if came is not None
                  and game.learned._row_from_its_back(came[0], move.end) == game.learned.rows - 1 else None)
    while monotonic_time() < ends_at:
        # One look that shows her move's squares as her move leaves them is enough; a board still moving cannot show
        # that. Waiting for it to read the same twice first took 2.1 s a move, a third of game 11's clock.
        picture = await look()
        seen = None if picture is None else seat.looks.read(picture, seat.lattice, settled=True)
        if seen is not None:
            shown = _read_against(seat.as_rules(seen), expected.cells, _only_the_others(game.learned),
                                  _held_by_each(game.learned), may_become, game.most_each_can_have())
            shown = _without_marks_where_nothing_stood(shown, expected.cells)
            if _agrees(shown, expected.cells):
                return True
            # Or her move and the answer to it, already made: what the board shows came of her move first. LIVE 5
            # December 2026, game 6, a look took most of the time her move is given to show, the reply was on the
            # board by then, and three moves in a row were made and answered and never counted as hers. Read against
            # the board her move leaves, her piece is known where it landed, however its look is read there; read
            # against the board before it, below, nothing says what stands there.
            answer = moves_seen(expected, shown, expected.turn, family)
            if answer is not None and len(answer) == 1:
                return True
            shown = _read_against(seat.as_rules(seen), game.believed.cells, _only_the_others(game.learned),
                                  _held_by_each(game.learned), move.end, game.most_each_can_have())
            shown = _without_marks_where_nothing_stood(shown, expected.cells | game.believed.cells)
            if not _agrees(shown, game.believed.cells):
                seen_moves, _shown = _what_she_did_and_the_sides_read(
                    game, seat.as_rules(seen), shown, moves_seen(game.believed, shown, FIRST, family), move)
                if seen_moves and seen_moves[0] == move:
                    return True
        still = await _seen_still(seat, look, within_s=MOVE_SHOWS_S)
        if still is None:
            await asyncio.sleep(0.15)
            continue
        shown = _read_against(seat.as_rules(still[1]), game.believed.cells, _only_the_others(game.learned),
                              _held_by_each(game.learned), move.end, game.most_each_can_have())
        shown = _without_marks_where_nothing_stood(shown, expected.cells | game.believed.cells)
        if not _agrees(shown, game.believed.cells):
            seen_moves, _shown = _what_she_did_and_the_sides_read(
                game, seat.as_rules(still[1]), shown, moves_seen(game.believed, shown, FIRST, family), move)
            if seen_moves and seen_moves[0] == move:
                return True
        await asyncio.sleep(0.15)
    return False


def _landing(move: Move) -> tuple[int, int]:
    """The first square a move lands on, which is what a game offers for it: for a take over again and again, the
    first landing, not the end."""
    return move.via[0] if move.via else move.end


def _withheld_moves(legal: list[Move], offered: dict[tuple[int, int], set]) -> list[Move]:
    """Remove modeled moves contradicted by a piece's positive, settled offer."""
    return [
        move for move in legal
        if (destinations := offered.get(move.start)) and _landing(move) not in destinations
    ]


async def _by_hand(seat: Seat, click: Click, picture: Any, move: Move, wait_s: float) -> bool:
    """A move made as a person makes it: the piece picked up, then each square it lands on in turn."""
    if not await click(*seat.centre_share(move.start, picture)):
        return False
    for square in (*move.via, move.end):
        await asyncio.sleep(wait_s)
        if not await click(*seat.centre_share(square, picture)):
            return False
    return True


async def _send_move(seat: Seat, click: Click, picture: Any, move: Move, wait_s: float, game: _Game, act: int,
                     session: BoardSession | None) -> bool:
    if session is not None:
        session.pending = (move, act)
        await session.save()
    if not await _by_hand(seat, click, picture, move, wait_s):
        return False
    game.did.dispatched(act)
    if session is not None:
        await session.save()
    return True


async def _record_confirmed_move(game: _Game, move: Move, act: int, session: BoardSession | None,
                                 *, search: Any = None) -> None:
    accepted = game.did.settled(act, ACCEPTED, known_by="the board matched the move after my input was sent")
    if accepted and search is not None:
        accounting = getattr(search, "accounting", None) or {}
        game.did.acts[act]["search"] = {
            "nodes": search.nodes, "table_hits": accounting.get("tt_hits", 0),
            "basis": search.by, "short_comparison": accounting.get("small_solver"),
        }
    game.made += 1
    game.waiting_since = monotonic_time()
    if session is not None:
        session.pending = None
        session.confirmed_move = move
        await session.save()


def _a_place(position: Position, start: dict | None = None, family: Family | None = None) -> str:
    """A position as a situation she may come back to: what stands on each square and whose turn it is, and, where
    its history is not the ordinary one, the history that changes what may happen next.

    Two situations with the same pieces can differ in what may be done from them: a piece standing where it began may
    have moved and come back, and a square may be passable for one move. A situation known by its pieces alone shares
    a name with one it is not, and what was worked out or seen in one is used in the other (suggestions of 23 November
    2026). The ordinary history, given ``start``, is every piece standing on its own starting square unmoved, no other
    unmoved, and nothing passable that a move of the side to move can take in passing (given ``family``; without it,
    anything passable counts): there the name is the pieces' alone, as it has always been, and everything kept under
    it stays hers. Any other history is named."""
    placed = ";".join(f"{r},{c}:{side}{kind}" for (r, c), (side, kind) in sorted(position.cells.items())) + \
        f"|{position.turn}"
    if start is None:
        return placed
    ordinary = {square for square, held in position.cells.items() if start.get(square) == held}
    passable = position.passable is not None and (
        family is None or any(m.taken_at not in (None, m.end) and not m.via for m in moves(family, position)))
    if set(position.unmoved) == ordinary and not passable:
        return placed
    unmoved = ",".join(f"{r}.{c}" for r, c in sorted(position.unmoved))
    passing = f"{position.passable[0][0]}.{position.passable[0][1]}" if passable else ""
    return f"{placed}|unmoved:{unmoved}|passable:{passing}"


def _named(move: Move) -> str:
    return f"{move.start[0]},{move.start[1]}-{move.end[0]},{move.end[1]}{move.becomes}"


#: What she is doing when she plays on a board, as she names it to the rest of her mind.
PLAYING = "playing a game on a board"
#: The way her search offers when a decision of hers is hard: bound to the position in front of her.
LOOKING_LONGER = "looking longer at this decision"


async def _at_her_turn(game: _Game, found: Any, spare_s: float, of_s: float,
                       looking_longer: Callable[[float], Any], tell: Callable[[str], None], *,
                       confirm_position: Callable[[], bool] | None = None) -> Any:
    """Her turn with time to spare, as a pause in what she is doing (core/agency/her_judgement_as_it_goes.py): her
    move's look, or what she found instead where she turned to a part of herself for it; and where she put the game
    down, it is marked so. Her judgement is her look's score, and how unsteady it is is how far that score moved between
    its last depths. Looking longer at this decision is the way the game offers, and a game of her own, owed to nobody,
    is hers to put down."""
    from core.agency.her_judgement_as_it_goes import HerJudgement, Reading
    from core.agency.searching_by_kind import Found
    from core.cognition.invoking_herself import AWay, Concern
    from core.runtime.work_somebody_asked_for import under_way

    if game.judgement is None:
        game.judgement = HerJudgement(PLAYING, instance=game.instance)
    elif not isinstance(game.judgement, HerJudgement):
        previous = game.judgement
        game.judgement = HerJudgement(PLAYING, game.instance, previous.unsteadiness, previous.falls, previous.last,
                                     previous.waiting)
    score, unsteady = float(getattr(found, "score", 0) or 0), float(getattr(found, "unsteady", 0) or 0)
    deciding = getattr(found, "move", None) is not None and not getattr(found, "mate", False)

    async def look_longer(at: Concern) -> Any:
        return await _in_her_games_thread(looking_longer, max(0.2, at.has_s))

    way = AWay(LOOKING_LONGER, "Search the position she is to move in for longer and deeper than her usual share of "
                               "time, where her look at it is unsteady or what happened surprised her.", look_longer)

    def put_down() -> None:
        game.put_down = True

    def confirmed(reading: Reading) -> bool:
        return confirm_position is None or not (deciding and reading.moved_far) or confirm_position()

    reading, paused = await game.judgement.at_a_judgement(
        score, unsteady, has_s=spare_s if deciding else 0.0, of_s=of_s, confirm=confirmed,
        situation=(f"{game.made} moves made; her look says {score:.0f} at depth {getattr(found, 'depth', 0)}, "
                   f"moving {abs(unsteady):.0f} between its last depths; {spare_s:.0f} s to spare"),
        offered=(way,), put_down=None if under_way() else put_down, holds_her_hands=True, say=tell,
        details={"moves made": game.made}, then=f"make the move {_named(found.move)}" if deciding else "")
    game.hard = bool(reading.hard) if deciding else None
    game.moved_far = bool(reading.moved_far) and deciding
    if paused is None:
        return found
    game.back = game.back or paused.stepped_away
    longer = paused.found
    if isinstance(longer, Found) and longer.move is not None and longer.depth >= getattr(found, "depth", 0):
        game.judgement.went_on_with(paused, float(longer.score), float(longer.unsteady))
        return longer
    game.judgement.went_on_with(paused, score, unsteady)
    return found


def _her_chance(game: _Game, judgement: float) -> float | None:
    """Her chance of the game at a judgement of this much, read off what her judgements here have come to, where that
    has foretold games it was not fitted on better than a coin does; None where it has not
    (core/cognition/how_far_her_judgement_holds.py)."""
    return game.held.chance(judgement) if game.held.says(judgement) else None


def _comes_back(game: _Game, now: float | None) -> float | None:
    """How likely what her chance has lost since her last turn is to come back before the end, by her own games."""
    return None if game.chance_was is None or now is None else game.held.comes_back(game.chance_was, now)


def _goes_on(game: _Game, family: Family, move: Move, found: Any, mine: str, because: str) -> None:
    """Her turn, as her systems hold it, to where it is felt and perhaps said (core/together/as_it_goes.py): what they
    did and whether she foresaw it, her chance before it and now, her move and her search's reason, and what she
    expects back."""
    chance = _her_chance(game, float(found.score)) if found is not None else None
    if game.goes is not None:
        expects = ""
        if game.expected is not None:
            expects = said_of_a_move(family, after(family, game.believed, move), game.expected[0], game.learned,
                                     game.first_is_hers, whose="their")
        observed = game.their_last
        if not observed and game.made > 1:
            observed = {"unresolved_transition": "No intervening opposing move was verified from the observations."}
        try:
            game.goes(**observed, foresaw=(game.foreseen, game.foreseeable), chance_before=game.chance_was,
                      chance_now=chance, comes_back=_comes_back(game, chance), mine=mine, because=because,
                      expects=expects, hard=game.hard,
                      record=game.held.record())
        except (TypeError, ValueError, RuntimeError) as exc:
            record_degradation("playing_pieces_by_kind", exc, severity="info", action="a turn of the game went unfelt")
    game.chance_was, game.their_last, game.hard = chance, {}, None


def _judged(game: _Game, place: str, move: Move, found: Any) -> None:
    """A turn she searched, kept for finding where a lost game went wrong: only a judgement not yet decided. A fall
    into a mate found is the end being seen, not the answer she least saw coming: LIVE 21 November 2026, game 15, it
    ruled out the move before the mate, at a place no game comes back to, where her judgement had fallen from even to
    4.5 pieces behind at move 9."""
    if not getattr(found, "mate", False):
        game.judged.append((place, _named(move), int(found.score)))


#: Her moves in a lost game suspected of where it went wrong, at most: those after which her judgement fell furthest.
SUSPECTS_A_GAME = 3


def _where_it_went_wrong(game: _Game) -> None:
    """In a game she lost, the moves after which her own judgement fell furthest by her next turn, suspected of where
    it went wrong (WhatFailedWhere): looked into between games, by a longer look at the move against what else was
    open there, before any is ruled out. A fall after a move is a reason to look, not proof the move was the mistake
    (suggestions of 23 November 2026): the move that lost may come earlier, or there may have been nothing better.
    Nothing where her judgement never fell (core/agency/her_judgement_as_it_goes.where_it_fell_furthest)."""
    from core.agency.her_judgement_as_it_goes import where_it_fell_furthest

    for at, drop in where_it_fell_furthest([float(score) for _p, _m, score in game.judged], SUSPECTS_A_GAME):
        place, move, _score = game.judged[at]
        game.went_wrong.suspect(place, move, drop)
        logger.info("suspected of where it went wrong: her move %s, after which she judged herself %d lower by her "
                    "next turn", move, drop)


def _position_from_place(place: str, start: dict) -> Position | None:
    """A situation read back from its name, given where the pieces began: the pieces and whose turn it is, and the
    history its name holds where it is not the ordinary one (``_a_place``), the ordinary one where it is."""
    try:
        parts = place.split("|")
        cells: dict[tuple[int, int], tuple[int, str]] = {}
        for one in filter(None, parts[0].split(";")):
            square, held = one.split(":", 1)
            row, column = square.split(",")
            cells[(int(row), int(column))] = (int(held[0]), held[1:])
        turn = int(parts[1])
        named = {key: value for key, value in (part.split(":", 1) for part in parts[2:])}
        if "unmoved" in named:
            unmoved = frozenset(tuple(int(v) for v in one.split(".")) for one in filter(None, named["unmoved"].split(",")))
        else:
            unmoved = frozenset(square for square, held in cells.items() if start.get(square) == held)
        passable = None
        if named.get("passable"):
            row, column = (int(v) for v in named["passable"].split("."))
            # The square passed over, and the square of the piece that passed: next to it, away from its own side.
            beyond = row + (1 if cells.get((row + 1, column), (None,))[0] is not None else -1)
            passable = ((row, column), (beyond, column))
        return Position(cells=cells, turn=turn, unmoved=unmoved, passable=passable)
    # not a failure: a name that does not read back as a situation is one she cannot look at again.
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def _the_untaken_were_refused(game: _Game) -> None:
    """The board has answered after the moves it did not take and the pick-ups it offered nothing: it was answering,
    and those were its answers."""
    for at, square, rules in game.unshown:
        game.learned.offered(at, square, set(), family=rules)
    for at, move, rules in game.untaken:
        game.learned.refused(at, move, family=rules)
    game.unshown.clear()
    game.untaken.clear()


#: Whether what she is doing has ended is a decision asked of her whole mind
#: (core/cognition/a_decision_asked_of_her_mind.py), and these are the ways it can stand.
ENDED = "whether what she is doing has ended"
GOES_ON = "it goes on"
ENDINGS = ("won", "lost", "drawn")


def _as_an_ending(ended: str) -> str:
    """Her rules' word for how the game stands, as one of the ways it can."""
    if ended.startswith("won:"):
        return "won" if int(ended.split(":", 1)[1]) == FIRST else "lost"
    return "drawn" if ended.startswith("drawn") else GOES_ON


def _as_her_rules_say(option: str) -> str:
    return {"won": f"won:{FIRST}", "lost": f"won:{1 - FIRST}"}.get(option, "drawn: as the game stands")


def _register_what_reads_an_ending() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    others = {GOES_ON, *ENDINGS}

    @answers("what the window says", kinds=(ENDED,))
    def _the_window(asked: Any) -> Any:
        observed = asked.situation.get("window")
        if not observed or observed[0] not in ENDINGS or not observed[1]:
            return None
        # The window's word ends the game: what it says is how it stands, whatever else is said.
        return Answer("what the window says", {observed[0]: 1.0}, rules_out=frozenset(others - {observed[0]}),
                      because=str(observed[1])[:120])

    @answers("her rules", kinds=(ENDED,))
    def _her_rules(asked: Any) -> Any:
        said = asked.situation.get("by_her_rules")
        if said is None:
            return None
        option = _as_an_ending(str(said))
        favours = {option: 1.0} if option == GOES_ON else {option: 1.0, GOES_ON: -1.0}
        return Answer("her rules", favours, because=str(said) or "the game goes on by them")

    @answers("what the game offers", kinds=(ENDED,))
    def _the_offers(asked: Any) -> Any:
        offers = asked.situation.get("offers")
        if offers is None:
            return None
        if offers:
            return Answer("what the game offers", {GOES_ON: 1.0}, rules_out=frozenset(ENDINGS),
                          because=f"it offers {offers} move(s)")
        return Answer("what the game offers", {GOES_ON: -1.0}, because="it offers no move")

    @answers("their silence", kinds=(ENDED,))
    def _their_silence(asked: Any) -> Any:
        silence = asked.situation.get("silence_s")
        if silence is None:
            return None
        if float(silence) < float(asked.situation.get("longer_than_any_s") or 0.0):
            return Answer("their silence", {GOES_ON: 1.0, **{e: -1.0 for e in ENDINGS}},
                          because=f"{silence:.0f} s is within what an answer of theirs could take")
        return Answer("their silence", {GOES_ON: -1.0}, because=f"{silence:.0f} s is longer than any answer of theirs")


_register_what_reads_an_ending()


async def _the_end_as_her_mind_reads_it(game: _Game, situation: dict[str, Any]) -> Any:
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    heard = await ask_her_mind(Asked(kind=ENDED, options=(GOES_ON, *ENDINGS), situation=situation, one_right=True,
                                     within_s=max(STILL_S, 1.0)))
    game.heard_of_the_end = heard
    return heard


def _came_of_the_end(game: _Game, option: str) -> None:
    """How the game stood, once something showed it: each faculty that said otherwise is told so."""
    from core.cognition.a_decision_asked_of_her_mind import DecisionAdjudication, came_of_it

    heard, game.heard_of_the_end = game.heard_of_the_end, None
    if heard is None:
        return
    # Only the window read in this very decision settles its alternatives.
    window = heard.asked.situation.get("window")
    adjudication = None
    if window and window[0] == option and window[1]:
        adjudication = DecisionAdjudication(heard.asked.id, option, "game window", str(window[1]))
    came_of_it(heard, option, True, adjudication=adjudication)


async def _when_the_game_offers_no_move(game: _Game) -> str:
    """How the game stands where the game itself, asked, offers her no move, as her whole mind reads it: her rules,
    by the moves she has seen, where they show the piece the game keeps safe attacked, and the game's offers; the
    ending they come to, else "no move", for the window to say.

    The game's own refusal settles that she has no move, where her rules may still give her some. LIVE 29 November
    2026 the other player mated her in En Croissant; her rules, wrong of how her own piece that must be kept safe
    moves, gave her moves the game did not, and the game was told as "result unconfirmed", picked up again, and her
    account of it was that she could not match the board.
    """
    family = game.learned.family()
    attacked = any(kind.royal for kind in family.kinds.values()) and in_check(family, game.believed)
    heard = await _the_end_as_her_mind_reads_it(game, {
        "offers": 0, "by_her_rules": outcome(family, game.believed, []) if attacked else None})
    return _as_her_rules_say(heard.chosen) if heard.chosen in ENDINGS else "no move"


def _longer_than_any_answer(game: _Game) -> float:
    """Longer than any answer of theirs could take, judged by the longest they have taken this game: ten times it, and
    never less than NO_ANSWER_AFTER_S."""
    return max(NO_ANSWER_AFTER_S, 10 * game.longest_answer_s)


def _they_stopped_answering(game: _Game, now: float) -> bool:
    """Whether the other side, who has answered before, has been silent for longer than any answer of theirs could
    take. LIVE 17 December 2026 the only end a game under way had was its task's hour; with that end where a game's
    moves put it, the game ends at its own end or where it stops going on."""
    return bool(game.theirs) and now - game.waiting_since >= _longer_than_any_answer(game)


async def _how_the_game_stands_while_they_are_silent(game: _Game, read_end: EndReading | None,
                                                     now: float) -> tuple[str, tuple[str, str] | None] | None:
    """What the game is doing while the other side, who has answered before, is silent: the window looked at as a
    person playing looks up from the board, and her whole mind asked how the game stands (her rules, the window's
    words, their silence). At once where her rules leave them no move after her move; else once their silence runs
    past the longest they have taken to answer; each later look after twice as long. The ending to finish on, with
    what the window said, or None while the game goes on.

    A game is a stream of what happens in it, not a turn and its answer: its end is seen when it comes, not waited on
    until something says it. Bryan, 29 November 2026: she "should understand or see in this stream of events that the
    task she was specifically doing is over and then go back to normal". Their silence holds against an ending while
    it is within what an answer of theirs could take, as long as her rules have not earned more than it.
    """
    if read_end is None or not game.theirs:
        return None
    if game.asked_in_wait != game.waiting_since:
        game.asked_in_wait, game.asks_in_wait = game.waiting_since, 0
        family = game.learned.family(unseen_go_every_way=True)
        game.over_by_her_rules = (outcome(family, game.believed)
                                  if any(k.royal or k.wins_arriving for k in family.kinds.values()) else "")
    waited = now - game.waiting_since
    longest = max(game.longest_answer_s, STILL_S)
    first = STILL_S if game.over_by_her_rules else longest
    if waited < first * (2 ** game.asks_in_wait):
        return None
    game.asks_in_wait += 1
    # Not settled by her rules yet: the game may be going on, so nothing is learned of what the window shows now.
    observed = await read_end("", game.first_is_hers)
    shown = observed is not None and observed[0] in ENDINGS and bool(observed[1])
    heard = await _the_end_as_her_mind_reads_it(game, {
        "window": observed if shown else None, "by_her_rules": game.over_by_her_rules, "silence_s": waited,
        "longer_than_any_s": max(NO_ANSWER_AFTER_S, 10 * longest)})
    if heard.chosen in ENDINGS:
        if shown:
            logger.info("after %.0f s of their silence the window says the game is %s", waited, observed[0])
            _came_of_the_end(game, observed[0])
            # The side to move had no move: what the window says of it is learned as it is where she has none.
            return "no move", observed
        logger.info("after %.0f s of their silence her mind reads the game as %s; the window does not say", waited,
                    heard.chosen)
        return _as_her_rules_say(heard.chosen), None
    logger.info("their silence of %.0f s: the game goes on as her mind reads it (%s)", waited, heard.why or heard.chosen)
    return None


async def _whether_it_is_over(seat: Seat, look: Look, click: Click, game: _Game, read_end: EndReading | None, *,
                              until: float) -> tuple[str, str] | None:
    """What the window says of how the game ended, where it has: looked at before a game is put away as unfinished, and
    when she comes back to one. The window's words are not taken alone, for a list of moves has read as a result: the
    game is asked what it still offers her, by ``until``, or on the other side's turn her rules are. None where the game
    goes on, or nothing but the window says it does not.

    LIVE 13 December 2026 the other side's 24th move drew a practice game, her time ran out 0.6 s later, and she put the
    game away to go on with in her next, the window saying "1/2-1/2" and "Draw"."""
    if read_end is None or not game.theirs:
        return None
    observed = await read_end("", game.first_is_hers)
    if observed[0] not in ENDINGS or not observed[1]:
        return None
    asked: dict[str, Any] = {"window": observed}
    if game.believed.turn == FIRST:
        still = await _seen_still(seat, look, within_s=max(0.0, until - monotonic_time()))
        offers = None if still is None else await _what_the_game_still_offers(seat, look, click, still[0],
                                                                              game.believed, until=until)
        if offers is None:
            return None
        asked["offers"] = len(offers)
    else:
        family = game.learned.family(unseen_go_every_way=True)
        if not any(kind.royal or kind.wins_arriving for kind in family.kinds.values()):
            return None
        asked["by_her_rules"] = outcome(family, game.believed)
        if not asked["by_her_rules"]:
            return None
    heard = await _the_end_as_her_mind_reads_it(game, asked)
    if heard.chosen not in ENDINGS:
        return None
    logger.info("the game is over as she leaves it or comes back to it: the window says %s (%s)", *observed)
    return observed


async def _finish_game(ended: str, game: _Game, tell: Callable[[str], None],
                       read_end: EndReading | None) -> dict[str, Any]:
    observed = await read_end(ended, game.first_is_hers) if read_end is not None else None
    if observed is not None and observed[0] in ENDINGS and observed[1]:
        # The window says how it ended: each faculty that read it otherwise is told so.
        _came_of_the_end(game, observed[0])
    return _the_end(ended, game, tell, observed=observed)


def _the_end(ended: str, game: _Game, tell: Callable[[str], None], *,
             observed: tuple[str, str] | None = None) -> dict[str, Any]:
    if game.untaken or game.unshown:
        # The board answered nothing after these: it had stopped answering, and they say nothing of the rules.
        logger.info("%d move(s) the board did not take and %d pick-up(s) it offered nothing, before it answered nothing "
                    "more, are not learned: %s", len(game.untaken), len(game.unshown),
                    ", ".join(_named(move) for _at, move, _rules in game.untaken))
        game.untaken.clear()
        game.unshown.clear()
    draw_record = None
    if observed is not None:
        result, evidence = observed
        if (result == "drawn" and evidence) or (result not in ENDINGS and ended.startswith("drawn:")):
            # Capture the pre-existing rules before the ending trains them.
            # The move history resets if we lose track of the intervening play.
            final = game.believed
            draw_record = {
                "position_occurrences": final.seen.count(final.key()) + 1,
                "repetition_limit": game.learned.repeats_to_draw,
                "half_moves": final.count,
                "half_move_limit": game.learned.count_to_draw,
            }
        if result in ("won", "lost", "drawn") and evidence:
            tell({"won": "The window says I won.", "lost": "The window says I lost.",
                  "drawn": "The window says it was drawn."}[result])
            if result == "lost":
                _where_it_went_wrong(game)
            if ended == "no move":
                game.learned.the_window_said(result, game.believed, game.last_followed, game.earlier)
        elif ended.startswith("won:"):
            # The window says nothing in words, and two readings agree: her rules leave the side to move no move, with
            # the piece the game keeps safe attacked or a piece arrived where it wins, and the game, asked, offers her
            # nothing. That is how the game ended, said as what the board showed. LIVE 25 November 2026 she was mated
            # by a knight against Stockfish in En Croissant, said "I couldn't get another move to register or verify a
            # result", picked the same board up three times more, and the game taught her nothing of how it ended.
            result = "won" if int(ended.split(":", 1)[1]) == FIRST else "lost"
            tell("The game offers me no move, and by its rules as I know them I won; the window doesn't say so in words."
                 if result == "won" else
                 "The game offers me no move, and by its rules as I know them I lost: my piece that must be kept safe "
                 "is attacked with nowhere to go. The window doesn't say so in words.")
            if result == "lost":
                _where_it_went_wrong(game)
        elif ended.startswith("drawn:"):
            # A draw is settled as a win or a loss is: her rules read it, and the game, asked, offers her nothing. LIVE
            # 17 December 2026 a position stood three times against Stockfish at full strength, as her rules hold ends a
            # game of it; the window's words were read two ways, and the draw was told as a result not verified.
            result = "drawn"
            tell(f"The game offers me no move, and by its rules as I know them it's a draw "
                 f"({ended.split(':', 1)[1].strip()}). The window doesn't say so in words I can read.")
        else:
            result = "result unconfirmed"
            tell("I couldn't get another move to register or verify a result. I'll leave the board open.")
    elif ended.startswith("won:"):
        result = "won" if int(ended.split(":", 1)[1]) == FIRST else "lost"
        tell("I won." if result == "won" else "I lost.")
        if result == "lost":
            _where_it_went_wrong(game)
    elif ended in ("no move", "result unconfirmed"):
        # Unconfirmed is not a draw. Under load, a board that stopped taking her moves ended a test game as "It's a
        # draw (result unconfirmed)" after two moves, and the game went into her record as half a point.
        result = "result unconfirmed"
        tell("I couldn't get another move to register or verify a result.")
    else:
        result = "drawn"
        tell(f"It's a draw ({ended.split(':', 1)[-1].strip()}).")
    if game.foreseeable:
        logger.info("she foresaw %d of their %d answers", game.foreseen, game.foreseeable)
    observed_search = [(act["what"], act["search"]) for act in game.did.acts
                       if act["stage"] == ACCEPTED and "search" in act]
    searched = [row for _move, row in observed_search if row["nodes"] > 0]
    prepared_count = sum(row["basis"] in {"worked out ahead", "worked out ahead, checked"}
                         for _move, row in observed_search)
    different = next((
        {"move": move, **comparison} for move, row in observed_search if row["nodes"] > 0
        and (comparison := row["short_comparison"]) and comparison["rank"] > 1
    ), None)
    ended_with = {"ended": result, "moves": game.made, "theirs": game.theirs, "learned": game.learned,
                  "foresaw": (game.foreseen, game.foreseeable), "final": game.believed, "last_move": game.last_followed,
                  "acts": game.did.as_record(), "held": game.held,
                  # Every position she held before the last, for what the window says of how the game ended.
                  "positions": list(game.earlier), "confirmed_search": {
                      "moves": len(searched), "nodes": sum(row["nodes"] for row in searched),
                      "table_hits": sum(row["table_hits"] for row in searched),
                      "prepared_moves": prepared_count, "different_from_short_search": different,
                  }}
    if observed is not None and result in ENDINGS and observed[0] == result and observed[1]:
        ended_with["read_from_the_window"] = observed[1]
    if draw_record is not None:
        ended_with["draw_record"] = draw_record
    outcome = {"won": 1.0, "lost": 0.0, "drawn": 0.5}.get(result)
    if outcome is not None and game.goes is not None:
        # How it ended, to what it is to her, against the chance she gave it at her last move and her record before it.
        try:
            game.goes(ended=result, chance_before=game.chance_was, chance_now=outcome,
                      # It is over, so nothing it took comes back.
                      comes_back=0.0 if game.chance_was is not None and outcome < game.chance_was else None,
                      foresaw=(game.foreseen, game.foreseeable), record=game.held.record())
        except (TypeError, ValueError, RuntimeError) as exc:
            record_degradation("playing_pieces_by_kind", exc, severity="info", action="how the game ended went unfelt")
    if outcome is not None:
        # Where the other side showed her wrong, to be looked at again between games, whatever the game came to.
        from core.agency.where_she_was_shown_wrong import places_shown_wrong

        ended_with["shown_wrong"] = places_shown_wrong(game.judged)
        game.held.came_to([score for _place, _move, score in game.judged], outcome)
        error = game.held.error()
        if error is not None:
            logger.info("what her judgements of this board come to: %d games, error %.3f, %.3f on games each was not "
                        "fitted on", game.held.undertakings, error, game.held.held_out or float("nan"))
    if game.learned.shown is not None:
        # Her rules as they stand, checked against every answer the game has given: what they would have it offer that
        # it did not, and what it offered that they would not. Both should be none.
        checked = game.learned.shown.checked(game.learned.family())
        logger.info("her rules against what the game showed: %s", checked.says())
        ended_with["rules_checked"] = checked.as_dict()
    return ended_with
