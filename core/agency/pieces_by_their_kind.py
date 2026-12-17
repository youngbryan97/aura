"""Games of pieces that move by their kind: the vocabulary she holds how a game's pieces move in, and its moves.

However a game of pieces on a grid goes, each kind moves in a few ways:

* a leap: to a square at a fixed offset, whatever stands between;
* a ride: along a line, square after square, until something stands in the way, as far as it goes or a set number;
* a step that only moves, or only takes;
* a step only a piece that has not moved yet may make;
* a step that leaves the square it passed over open to be taken on, for one move, and the steps that may take there;
* a royal kind: a side may not leave it where it can be taken, and a side that cannot keep it safe has lost;
* a royal that, unmoved, crosses with an unmoved partner;
* a kind that, reaching the far row, becomes another;
* a take over: to an empty square beyond exactly one piece of the other side on the way, which it takes, by a leap of
  a set length or along a line; a kind that, having taken over, may take over again in the same move, and goes on
  while it can; and a game in which a side that can take must;
* a swap: onto a square held by a piece of its own side, the two changing places;
* a kind whose arrival on its far row wins the game for its side.

Which of these a game's kinds have is not written here for any game. She learns it from the game itself: the squares
the game offers when she picks a piece up, the moves she watches made, the moves the game refuses
(core/agency/how_the_pieces_move.py). What she has learned is a ``Family`` in this vocabulary, and this module makes its
moves, so her search (core/agency/searching_by_kind.py) looks ahead by the rules as she understands them. Where they
are wrong the game says so, and she learns again.

Squares are (row, column) in the first side's frame: row 0 is the first side's back row, column 0 its left.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from core.cognition.lattice_motion import lattice_ray, lattice_rays

__all__ = ["FIRST", "SECOND", "Family", "Kind", "Move", "Position", "Step", "after", "all_ways", "in_check",
           "leaves_its_royal_safe", "moves", "outcome", "possible"]

Square = tuple[int, int]
#: Each side's forward direction in the rules' frame: the first side moves toward higher rows.
FIRST, SECOND = 0, 1


def all_ways(*offsets: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    """Every turn and reflection of the offsets given: a knight's (1, 2) gives its eight."""
    found: list[tuple[int, int]] = []
    for f, s in offsets:
        for a, b in ((f, s), (s, f)):
            for one in ((a, b), (-a, b), (a, -b), (-a, -b)):
                if one not in found:
                    found.append(one)
    return tuple(found)


@dataclass(frozen=True)
class Step:
    """One way a kind moves: by offsets of (forward, rightward) as its own side faces, once or along a line."""

    offsets: tuple[tuple[int, int], ...]
    #: How many times the offset repeats: 1 a leap, 0 as far as the way is clear, 2 at most twice.
    rides: int = 1
    #: "either": to an empty square or taking; "moves": only to an empty square; "takes": only taking; "takes over": to
    #: an empty square beyond exactly one piece of the other side on its way, which it takes; "swaps": onto a square
    #: held by a piece of its own side, which goes to the square it left.
    may: str = "either"
    only_unmoved: bool = False
    #: The squares it passes over may be taken on by the other side's very next move, as if it stood there.
    leaves_passable: bool = False
    #: It may take on a passable square, taking the piece that passed over it.
    takes_in_passing: bool = False
    #: Whether the game has shown this way often enough to be relied on. A search for a side that acts in the world does
    #: not count on its own unsure ways past its first move, which is checked before it is made; the other side's count.
    sure: bool = True


@dataclass(frozen=True)
class Kind:
    letter: str
    steps: tuple[Step, ...]
    royal: bool = False
    #: The kinds it may become on the far row; () where it never does.
    becomes: tuple[str, ...] = ()
    #: A move of it, like a take, starts the count toward a draw again: it cannot be undone.
    cannot_go_back: bool = False
    #: A piece of it standing on its side's far row has won the game for its side.
    wins_arriving: bool = False
    #: The kind of partner a royal crosses with, both unmoved, the way between them empty and not attacked.
    crosses_with: str = ""
    #: Having taken over a piece, it may take over again from where it landed, in the same move, and goes on while it
    #: can. A piece the move has taken stays where it stood until the move ends, and is not taken twice.
    takes_again: bool = False
    #: What its players call it.
    name: str = ""


@dataclass(frozen=True)
class Family:
    name: str
    rows: int
    columns: int
    kinds: dict[str, Kind]
    #: Where each piece stood at the start: square to (side, kind).
    start: dict[Square, tuple[int, str]] = field(default_factory=dict)
    #: Moves without a take or an irreversible move after which the game is drawn; 0 where there is no such count.
    count_to_draw: int = 0
    repeats_to_draw: int = 0
    #: A side with no move, its royal not attacked: "draw", or "loses".
    no_move_unattacked: str = "draw"
    #: A side that can take must: where it has a move that takes, its other moves are not moves.
    takes_first: bool = False

    def kind(self, letter: str) -> Kind:
        """The kind of ``letter``. A look these rules hold no kind of is a kind of which nothing is known, as a kind
        never seen to go is: no way of it is relied on. LIVE 25 November 2026 a piece the other side's step became was
        read as such a look, and asking for its kind ended her account of the game, and what the game taught her."""
        held = self.kinds.get(letter)
        return held if held is not None else Kind(letter, steps=())

    def the_start(self) -> Position:
        return Position(cells=dict(self.start), turn=FIRST, unmoved=frozenset(self.start))


def infer_unmoved_home_rows(family: Family) -> dict[tuple[int, str], int]:
    """Identify rows a directional piece can occupy only before its first move."""
    if any(step.may == "swaps" for kind in family.kinds.values() for step in kind.steps):
        return {}
    promoted = {letter for kind in family.kinds.values() for letter in kind.becomes}
    crossing = {letter for kind in family.kinds.values() if kind.crosses_with
                for letter in (kind.letter, kind.crosses_with)}
    rows: dict[tuple[int, str], set[int]] = {}
    for (row, _), piece in family.start.items():
        rows.setdefault(piece, set()).add(row)
    return {
        piece: next(iter(home)) for piece, home in rows.items()
        if len(home) == 1 and piece[1] not in promoted and piece[1] not in crossing
        and (kind := family.kind(piece[1])).cannot_go_back
        and any(step.only_unmoved for step in kind.steps)
        and all(offset[0] > 0 for step in kind.steps for offset in step.offsets)
    }


@dataclass(frozen=True)
class Move:
    start: Square
    end: Square
    becomes: str = ""
    #: The square of the piece taken, where it is not ``end`` (in passing); None where the move takes nothing there.
    taken_at: Square | None = None
    #: The partner's start and end, for a royal crossing.
    partner: tuple[Square, Square] | None = None
    #: For a move that took again: the squares it landed on before its end, in order, and the pieces it took after the
    #: first, which ``taken_at`` holds.
    via: tuple[Square, ...] = ()
    also_taken: tuple[Square, ...] = ()

    def taken(self) -> tuple[Square, ...]:
        """Every square the move takes on."""
        return (() if self.taken_at is None else (self.taken_at,)) + self.also_taken


@dataclass(frozen=True)
class Position:
    cells: dict[Square, tuple[int, str]]
    turn: int
    unmoved: frozenset[Square] = frozenset()
    #: A square that may be taken on in passing this move, and the square of the piece that passed over it.
    passable: tuple[Square, Square] | None = None
    count: int = 0
    seen: tuple[tuple, ...] = field(default=(), compare=False)

    def key(self) -> tuple:
        return tuple(sorted(self.cells.items())), self.turn, tuple(sorted(self.unmoved)), self.passable


def _forward(side: int) -> int:
    return 1 if side == FIRST else -1


def _inside(family: Family, square: Square) -> bool:
    return 0 <= square[0] < family.rows and 0 <= square[1] < family.columns


def _reach(family: Family, position: Position, square: Square, side: int, kind: Kind,
           only_takes: bool = False) -> Iterable[tuple[Square, Step, list[Square]]]:
    """The squares a piece of ``kind`` of ``side`` on ``square`` reaches by its steps, each with the step and the
    squares it passed over."""
    ahead, shape, cells = _forward(side), (family.rows, family.columns), position.cells
    for step in kind.steps:
        if step.only_unmoved and square not in position.unmoved:
            continue
        if step.may == "takes over" or (only_takes and step.may in ("moves", "swaps")):
            continue
        for line in lattice_rays(square, step.offsets, ahead, shape, limit=step.rides):
            passed: list[Square] = []
            for end in line:
                yield end, step, passed.copy()
                if end in cells:
                    break
                passed.append(end)


def _hops(family: Family, position: Position, origin: Square, at: Square, side: int, kind: Kind,
          taken: tuple[Square, ...]) -> Iterable[tuple[Square, Square]]:
    """Each take over a piece of ``kind`` of ``side`` could make from ``at``, having started its move on ``origin``
    (empty now) and taken ``taken`` (still standing until the move ends): the square it lands on, and the one it takes."""
    def empty(square: Square) -> bool:
        return square == origin or square not in position.cells

    ahead = _forward(side)
    for step in kind.steps:
        if step.may != "takes over" or (step.only_unmoved and origin not in position.unmoved):
            continue
        for forward, right in step.offsets:
            length = math.gcd(abs(forward), abs(right)) or 1
            dr, dc = forward // length * ahead, right // length * ahead
            shape = (family.rows, family.columns)
            if step.rides == 1:
                # A leap lands after exactly this many lattice steps.
                path = tuple(lattice_ray(at, (dr, dc), shape, limit=length))
                if len(path) != length or not empty(path[-1]):
                    continue
                standing = [square for square in path[:-1] if not empty(square)]
                if len(standing) == 1 and position.cells[standing[0]][0] != side and standing[0] not in taken:
                    yield path[-1], standing[0]
                continue
            victim: Square | None = None
            for square in lattice_ray(at, (dr, dc), shape, limit=step.rides):
                if not empty(square):
                    if victim is not None or position.cells[square][0] == side or square in taken:
                        break
                    victim = square
                    continue
                if victim is not None:
                    yield square, victim


def _takes_over(family: Family, position: Position, origin: Square, side: int, kind: Kind) -> list[Move]:
    """Every whole move of take overs a piece of ``kind`` on ``origin`` could make: one take over, or, for a kind that
    takes again, takes over one after another until it can take no more. A piece that becomes another on the far row
    stops there."""
    far = family.rows - 1 if side == FIRST else 0
    found: list[Move] = []

    def made(path: tuple[Square, ...], taken: tuple[Square, ...], becomes: str = "") -> Move:
        return Move(origin, path[-1], becomes=becomes, taken_at=taken[0], via=path[:-1], also_taken=taken[1:])

    def walk(at: Square, path: tuple[Square, ...], taken: tuple[Square, ...]) -> None:
        went = False
        for end, victim in _hops(family, position, origin, at, side, kind, taken):
            went = True
            here, took = (*path, end), (*taken, victim)
            if kind.becomes and end[0] == far:
                found.extend(made(here, took, b) for b in kind.becomes)
            elif kind.takes_again:
                walk(end, here, took)
            else:
                found.append(made(here, took))
        if not went and taken:
            found.append(made(path, taken))

    walk(origin, (), ())
    return found


def attacked(family: Family, position: Position, square: Square, by: int) -> bool:
    """Whether a piece of side ``by`` could take on ``square``, or take the piece standing there by taking over it."""
    for there, (side, letter) in position.cells.items():
        if side != by:
            continue
        kind = family.kind(letter)
        for end, step, _passed in _reach(family, position, there, side, kind, only_takes=True):
            if end == square and step.may not in ("moves", "swaps"):
                return True
        if any(step.may == "takes over" for step in kind.steps):
            if any(victim == square for _end, victim in _hops(family, position, there, there, side, kind, ())):
                return True
    return False


def _royal_of(family: Family, position: Position, side: int) -> list[Square]:
    return [sq for sq, (s, letter) in position.cells.items() if s == side and family.kind(letter).royal]


def in_check(family: Family, position: Position, side: int | None = None) -> bool:
    side = position.turn if side is None else side
    return any(attacked(family, position, sq, 1 - side) for sq in _royal_of(family, position, side))


def possible(family: Family, position: Position) -> list[Move]:
    """Every move the pieces of the side to move can make, whether or not it leaves their royal where it can be
    taken."""
    side = position.turn
    far = family.rows - 1 if side == FIRST else 0
    found: list[Move] = []
    for square, (owner, letter) in list(position.cells.items()):
        if owner != side:
            continue
        kind = family.kind(letter)
        for end, step, _passed in _reach(family, position, square, side, kind):
            there = position.cells.get(end)
            taken_at = None
            if step.may == "swaps":
                # Two pieces of one side change places: one move, the other piece its partner.
                if there is not None and there[0] == side:
                    found.append(Move(square, end, partner=(end, square)))
                continue
            if there is not None:
                if there[0] == side or step.may == "moves":
                    continue
                taken_at = end
            elif step.may == "takes":
                if not (step.takes_in_passing and position.passable and position.passable[0] == end):
                    continue
                taken_at = position.passable[1]
            if kind.becomes and end[0] == far:
                found.extend(Move(square, end, becomes=b, taken_at=taken_at) for b in kind.becomes)
            else:
                found.append(Move(square, end, taken_at=taken_at))
        if kind.crosses_with and square in position.unmoved:
            found.extend(_crossings(family, position, square, kind))
        if any(step.may == "takes over" for step in kind.steps):
            found.extend(_takes_over(family, position, square, side, kind))
    unique: dict[tuple, Move] = {}
    for move in found:
        unique.setdefault((move.start, move.end, move.becomes, move.partner, frozenset(move.taken())), move)
    found = list(unique.values())
    if family.takes_first and any(move.taken_at is not None for move in found):
        found = [move for move in found if move.taken_at is not None]
    return found


#: How far a royal goes toward its partner when they cross: the vocabulary's one crossing.
CROSSING_STEP = 2


def _crossings(family: Family, position: Position, square: Square, kind: Kind) -> list[Move]:
    """A royal and an unmoved partner on its row: the royal moves two squares toward it, the partner to the square it
    crossed, if the way between is empty and the royal neither stands, passes nor lands where it could be taken."""
    side = position.turn
    found: list[Move] = []
    row = square[0]
    for partner_at, (owner, letter) in position.cells.items():
        if owner != side or letter != kind.crosses_with or partner_at[0] != row or partner_at not in position.unmoved:
            continue
        way = 1 if partner_at[1] > square[1] else -1
        if abs(partner_at[1] - square[1]) <= CROSSING_STEP:
            # The partner must stand beyond where the royal lands: next to it or on that square, there is no crossing.
            continue
        between = range(square[1] + way, partner_at[1], way)
        if any((row, c) in position.cells for c in between):
            continue
        end = (row, square[1] + CROSSING_STEP * way)
        if not _inside(family, end):
            continue
        crossed = [(row, square[1]), (row, square[1] + way), end]
        if any(attacked(family, position, sq, 1 - side) for sq in crossed):
            continue
        found.append(Move(square, end, partner=(partner_at, (row, square[1] + way))))
    return found


def after(family: Family, position: Position, move: Move) -> Position:
    """The position a move makes."""
    cells = dict(position.cells)
    side, letter = cells.pop(move.start)
    # The partner is lifted before the mover lands: where they change places, it stands on the square the mover takes.
    partner_piece = cells.pop(move.partner[0]) if move.partner is not None else None
    took = move.taken_at is not None
    for square in move.taken():
        cells.pop(square, None)
    cells[move.end] = (side, move.becomes or letter)
    unmoved = set(position.unmoved) - {move.start, move.end}
    for square in move.taken():
        unmoved.discard(square)
    if move.partner is not None and partner_piece is not None:
        start, end = move.partner
        cells[end] = partner_piece
        unmoved.discard(start)
    passable = None
    kind = family.kind(letter)
    distance = max(abs(move.end[0] - move.start[0]), abs(move.end[1] - move.start[1]))
    if distance > 1 and move.partner is None and not took and any(s.leaves_passable for s in kind.steps):
        dr = (move.end[0] - move.start[0]) // distance
        dc = (move.end[1] - move.start[1]) // distance
        passable = ((move.start[0] + dr, move.start[1] + dc), move.end)
    count = 0 if (took or kind.cannot_go_back) else position.count + 1
    made = Position(cells=cells, turn=1 - side, unmoved=frozenset(unmoved), passable=passable, count=count,
                    seen=(*position.seen, position.key()))
    return made


def moves(family: Family, position: Position) -> list[Move]:
    """Every move the side to move may make: its possible moves that do not leave its royal where it can be taken."""
    return [move for move in possible(family, position) if leaves_its_royal_safe(family, position, move)]


def leaves_its_royal_safe(family: Family, position: Position, move: Move) -> bool:
    """Whether the side that makes ``move`` is left with its royal where nothing can take it."""
    return not in_check(family, after(family, position, move), position.turn)


def outcome(family: Family, position: Position, legal: list[Move] | None = None) -> str:
    """"" while the game goes on; "won:0", "won:1" for the side that won; "drawn" and why."""
    if any(kind.wins_arriving for kind in family.kinds.values()):
        for square, (side, letter) in position.cells.items():
            if family.kind(letter).wins_arriving and square[0] == (family.rows - 1 if side == FIRST else 0):
                return f"won:{side}"
    legal = moves(family, position) if legal is None else legal
    if not legal:
        if in_check(family, position):
            return f"won:{1 - position.turn}"
        return "drawn: no move" if family.no_move_unattacked == "draw" else f"won:{1 - position.turn}"
    if family.count_to_draw and position.count >= family.count_to_draw:
        return "drawn: the count"
    if family.repeats_to_draw and sum(1 for k in position.seen if k == position.key()) + 1 >= family.repeats_to_draw:
        return "drawn: repeated"
    return ""


def with_turn(position: Position, turn: int) -> Position:
    return replace(position, turn=turn)
