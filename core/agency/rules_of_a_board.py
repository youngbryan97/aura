"""The rules of a board game, as a family with its variations: what may be moved where, what it does, and what wins.

A person who sits down to a board recognises the family it belongs to (pieces
on the dark squares of eight by eight, two sides facing: draughts) and brings
its rules with them; then they read what the game says is different ("your Big
Shot can swap places with any of your pieces next to it", "get your Big Shot to
king row" wins) and play by the rules so changed. The family is general
knowledge, the variations are read off the place, and both are held to what the
game does: a move the game will not take is not a move.

So the rules here are a family with parameters, not a game. Draughts:

* men move one square diagonally, forward only or either way;
* a jump over a piece of the other side onto the empty square beyond takes it;
  where one is possible, it may have to be made; one jump may go on to another;
* a man reaching the far row may be crowned, after which it moves either way;
* a piece of a special standing may move either way, and may swap places with a
  piece of its own side beside it;
* a side wins by taking every piece of the other, by leaving it no move, and,
  where the game says so, by bringing its special piece to the far row.

Every move is a path of squares: a step, a run of jumps, or a swap. Nothing
here knows a game's name or its pictures (core/perception/a_board_seen.py sees
the board; core/agency/playing_a_board.py plays it).
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain, islice

from core.cognition.lattice_motion import lattice_line_starts, lattice_ray, lattice_window_offsets

__all__ = ["KING", "MAN", "SPECIAL", "Draughts", "Move", "Placing", "Position"]

#: A square: row, column.
Square = tuple[int, int]
#: A move: the squares the piece goes through, first where it starts; ``swap`` where it changes places with another.
Move = tuple[Square, ...]

MAN, KING, SPECIAL = "", "K", "+"


@dataclass(frozen=True, slots=True)
class _PlacingEvidence:
    cells: tuple[tuple[str, ...], ...]
    rule: tuple[int, str, str]
    empty: int
    score: int
    first_win: tuple[Square, int, str] | None


@dataclass(frozen=True)
class Position:
    """Who stands where (``cells[row][column]``: "" empty, else the side and its standing: "a", "aK", "a+"), and whose
    turn it is."""

    cells: tuple[tuple[str, ...], ...]
    turn: str
    _placing: _PlacingEvidence | None = field(default=None, compare=False, repr=False)

    @property
    def rows(self) -> int:
        return len(self.cells)

    @property
    def columns(self) -> int:
        return len(self.cells[0]) if self.cells else 0

    def at(self, square: Square) -> str:
        r, c = square
        return self.cells[r][c] if 0 <= r < self.rows and 0 <= c < self.columns else "#"

    def pieces(self, side: str) -> list[Square]:
        return [(r, c) for r in range(self.rows) for c in range(self.columns) if self.cells[r][c][:1] == side]

    @classmethod
    def from_rows(cls, rows: list[list[str]], turn: str) -> Position:
        return cls(tuple(tuple(cell for cell in row) for row in rows), turn)


@dataclass(frozen=True)
class Draughts:
    """Draughts, with its variations as parameters. ``up`` is the side that moves toward row 0."""

    up: str = "b"
    down: str = "a"
    men_forward_only: bool = True
    must_take: bool = True
    jumps_go_on: bool = True
    crowned: bool = True
    special_both_ways: bool = True
    special_swaps: bool = False
    special_wins_at_far_row: bool = False

    def other(self, side: str) -> str:
        return self.down if side == self.up else self.up

    def _forward(self, side: str) -> int:
        return -1 if side == self.up else 1

    def _far_row(self, side: str, rows: int) -> int:
        return 0 if side == self.up else rows - 1

    def _directions(self, piece: str) -> list[tuple[int, int]]:
        side, standing = piece[:1], piece[1:]
        both = standing == KING or (standing == SPECIAL and self.special_both_ways) or not self.men_forward_only
        rows = (-1, 1) if both else (self._forward(side),)
        return [(dr, dc) for dr in rows for dc in (-1, 1)]

    def _jumps_from(self, position: Position, start: Square, piece: str, taken: frozenset[Square]) -> list[Move]:
        """Every run of jumps from ``start``, as far as jumps go on."""
        runs: list[Move] = []
        for dr, dc in self._directions(piece):
            over, onto = (start[0] + dr, start[1] + dc), (start[0] + 2 * dr, start[1] + 2 * dc)
            if over in taken or position.at(over)[:1] != self.other(piece[:1]) or position.at(onto) != "":
                continue
            further = self._jumps_from(position, onto, piece, taken | {over}) if self.jumps_go_on else []
            runs += [(start, *run) for run in further] if further else [(start, onto)]
        return runs

    def moves(self, position: Position) -> list[Move]:
        """Every move the side whose turn it is may make."""
        side = position.turn
        jumps: list[Move] = []
        steps: list[Move] = []
        swaps: list[Move] = []
        for square in position.pieces(side):
            piece = position.at(square)
            jumps += self._jumps_from(position, square, piece, frozenset())
            for dr, dc in self._directions(piece):
                onto = (square[0] + dr, square[1] + dc)
                if position.at(onto) == "":
                    steps.append((square, onto))
                elif self.special_swaps and piece[1:] == SPECIAL and position.at(onto)[:1] == side:
                    swaps.append((square, onto, square))
        if jumps and self.must_take:
            return jumps
        return jumps + steps + swaps

    def after(self, position: Position, move: Move) -> Position:
        """The position a move leaves, with the turn passed to the other side."""
        cells = [list(row) for row in position.cells]
        start = move[0]
        piece = cells[start[0]][start[1]]
        if len(move) == 3 and move[2] == start:
            # A swap: the special piece and its own beside it change places.
            other = move[1]
            cells[start[0]][start[1]], cells[other[0]][other[1]] = cells[other[0]][other[1]], piece
            return Position(tuple(tuple(row) for row in cells), self.other(position.turn))
        cells[start[0]][start[1]] = ""
        for here, there in zip(move, move[1:], strict=False):
            if abs(there[0] - here[0]) == 2:
                cells[(here[0] + there[0]) // 2][(here[1] + there[1]) // 2] = ""
        end = move[-1]
        side, standing = piece[:1], piece[1:]
        if self.crowned and standing == MAN and end[0] == self._far_row(side, position.rows):
            piece = side + KING
        cells[end[0]][end[1]] = piece
        return Position(tuple(tuple(row) for row in cells), self.other(position.turn))

    def winner(self, position: Position) -> str:
        """The side that has won, "" where none has yet."""
        for side in (self.up, self.down):
            if self.special_wins_at_far_row and any(
                    position.at(sq)[1:] == SPECIAL and sq[0] == self._far_row(side, position.rows)
                    for sq in position.pieces(side)):
                return side
            if not position.pieces(self.other(side)):
                return side
        if not self.moves(position):
            return self.other(position.turn)
        return ""

    def worth(self, position: Position, side: str) -> float:
        """How the position stands for ``side``, from its pieces: men, crowned and special ones, how far on each
        special piece is where reaching the far row wins, and how much each side can do."""
        total = 0.0
        for who, sign in ((side, 1.0), (self.other(side), -1.0)):
            for square in position.pieces(who):
                standing = position.at(square)[1:]
                total += sign * {MAN: 1.0, KING: 1.6, SPECIAL: 2.0}.get(standing, 1.0)
                if standing == MAN:
                    gone = abs(square[0] - self._far_row(self.other(who), position.rows)) / max(1, position.rows - 1)
                    total += sign * 0.1 * gone
                if standing == SPECIAL and self.special_wins_at_far_row:
                    near = 1.0 - abs(square[0] - self._far_row(who, position.rows)) / max(1, position.rows - 1)
                    total += sign * 1.5 * near * near
        return total

    def with_changes(self, **changes: bool) -> Draughts:
        return replace(self, **changes)


_PLACING_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
_MAX_CACHED_LINE_CELLS = 8192


@lru_cache(maxsize=32)
def _placing_lines(rows: int, columns: int, length: int) -> tuple[tuple[Square, ...], ...]:
    lines = []
    for row in range(rows):
        for column in range(columns):
            origin = (row, column)
            for dr, dc in _PLACING_DIRECTIONS:
                end = (row + dr * (length - 1), column + dc * (length - 1))
                if 0 <= end[0] < rows and 0 <= end[1] < columns:
                    path = tuple(lattice_ray(origin, (dr, dc), (rows, columns), limit=length - 1)) if length > 1 else ()
                    lines.append((origin, *path))
    return tuple(lines)


def _placing_lines_fit(rows: int, columns: int, length: int) -> bool:
    vertical_starts = max(0, rows - length + 1)
    horizontal_starts = max(0, columns - length + 1)
    windows = horizontal_starts * rows + vertical_starts * columns + 2 * vertical_starts * horizontal_starts
    return windows * length <= _MAX_CACHED_LINE_CELLS


def _rolling_counts(
    cells: tuple[tuple[str, ...], ...], path: Iterable[Square], length: int,
) -> Iterator[tuple[Square, Counter[str]]]:
    path = iter(path)
    window = deque(islice(path, length))
    if len(window) < length:
        return
    counts = Counter(cells[row][column] for row, column in window)
    yield window[0], counts
    for row, column in path:
        old_row, old_column = window.popleft()
        old = cells[old_row][old_column]
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        counts[cells[row][column]] += 1
        window.append((row, column))
        yield window[0], counts


def _rolling_placing_counts(
    cells: tuple[tuple[str, ...], ...], shape: Square, length: int,
) -> Iterator[tuple[Square, int, Counter[str]]]:
    """Share all but two observations between consecutive line windows."""
    for index, direction in enumerate(_PLACING_DIRECTIONS):
        for origin in lattice_line_starts(direction, shape):
            path = chain((origin,), lattice_ray(origin, direction, shape))
            for start, counts in _rolling_counts(cells, path, length):
                yield start, index, counts


def _changed_placing_counts(position: Position, point: Square, length: int) -> Iterator[tuple[Square, int, Counter[str]]]:
    shape = position.rows, position.columns
    row, column = point
    for index, direction in enumerate(_PLACING_DIRECTIONS):
        offsets = lattice_window_offsets(point, direction, shape, length)
        if offsets:
            dr, dc = direction
            path = ((row + dr * offset, column + dc * offset)
                    for offset in range(-offsets[-1], length - offsets[0]))
            for start, counts in _rolling_counts(position.cells, path, length):
                yield start, index, counts


def _open_line_worth(mine: int, theirs: int) -> int:
    if mine and not theirs:
        return 4 ** mine
    if theirs and not mine:
        return -(4 ** theirs)
    return 0


@dataclass(frozen=True)
class Placing:
    """A family where a move puts one piece of one's own on an empty place, and a line of so many of one side wins:
    noughts and crosses (three, anywhere), four in a row dropped down columns, five in a row anywhere. ``falls`` where
    a piece put in a column falls to the lowest empty place in it."""

    line: int = 3
    falls: bool = False
    first: str = "a"
    second: str = "b"

    def value_key(self, position: Position) -> Position:
        """Canonical frame of a line-placement position for value reuse.

        Reversing columns preserves every winning line and preserves gravity.
        Without gravity we can reverse rows too, and on a square transpose
        also preserves the board shape. Each transformation maps an empty
        cell and every line to another of the same kind, with turn unchanged.
        """
        cells = position.cells
        left_right = tuple(row[::-1] for row in cells)
        frames = (cells, left_right)
        if not self.falls:
            frames += tuple(frame[::-1] for frame in frames)
            if position.rows == position.columns:
                frames += tuple(tuple(zip(*frame, strict=True)) for frame in frames)
        return Position(min(frames), position.turn)

    def other(self, side: str) -> str:
        return self.second if side == self.first else self.first

    def moves(self, position: Position) -> list[Move]:
        if self.winner(position):
            return []
        if self.falls:
            found = []
            for column in range(position.columns):
                row = next((r for r in range(position.rows - 1, -1, -1) if position.cells[r][column] == ""), None)
                if row is not None:
                    found.append(((row, column),))
            # The middle columns first: they take part in the most lines.
            return sorted(found, key=lambda move: abs(move[0][1] - (position.columns - 1) / 2))
        middle = ((position.rows - 1) / 2, (position.columns - 1) / 2)
        empty = [((r, c),) for r in range(position.rows) for c in range(position.columns) if position.cells[r][c] == ""]
        return sorted(empty, key=lambda move: abs(move[0][0] - middle[0]) + abs(move[0][1] - middle[1]))

    def _evidence(self, position: Position) -> _PlacingEvidence | None:
        held = position._placing
        if held is not None and held.cells is position.cells and held.rule == (self.line, self.first, self.second):
            return held
        return None

    def with_line_evidence(self, position: Position) -> Position:
        """Measure one board once so its legal children can reuse everything they leave alone."""
        if self._evidence(position) is not None:
            return position
        shape = position.rows, position.columns
        score = 0
        winner = None
        for square, direction, counts in _rolling_placing_counts(position.cells, shape, self.line):
            score += _open_line_worth(counts[self.first], counts[self.second])
            if len(counts) == 1 and "" not in counts:
                found = square, direction, next(iter(counts))
                winner = found if winner is None else min(winner, found)
        empty = sum(not cell for row in position.cells for cell in row)
        return replace(position, _placing=_PlacingEvidence(
            position.cells, (self.line, self.first, self.second), empty, score, winner,
        ))

    def after(self, position: Position, move: Move) -> Position:
        r, c = move[0]
        row = position.cells[r]
        previous = row[c]
        r, c = r % position.rows, c % len(row)
        marked = row[:c] + (position.turn,) + row[c + 1:]
        cells = position.cells[:r] + (marked,) + position.cells[r + 1:]
        next_turn = self.other(position.turn)
        held = self._evidence(position)
        if held is None or previous or not position.turn:
            return Position(cells, next_turn)
        # All changed windows contain the mark before and after the move.
        # Existing winning lines cannot contain the formerly empty square.
        score = held.score
        winner = held.first_win
        first_marked = int(position.turn == self.first)
        second_marked = int(position.turn == self.second)
        for square, direction, before in _changed_placing_counts(position, (r, c), self.line):
            first, second = before[self.first], before[self.second]
            score += _open_line_worth(first + first_marked, second + second_marked) - _open_line_worth(first, second)
            if before[position.turn] == self.line - 1:
                found = square, direction, position.turn
                winner = found if winner is None else min(winner, found)
        return Position(cells, next_turn, _PlacingEvidence(cells, held.rule, held.empty - 1, score, winner))

    def _lines(self, position: Position) -> Iterator[list[str]]:
        for line in _placing_lines(position.rows, position.columns, self.line):
            yield [position.cells[row][column] for row, column in line]

    def winner(self, position: Position) -> str:
        held = self._evidence(position)
        if held is not None:
            return held.first_win[2] if held.first_win is not None else "" if held.empty else "-"
        shape = position.rows, position.columns
        if _placing_lines_fit(*shape, self.line):
            for cells in self._lines(position):
                if cells[0] and all(cell == cells[0] for cell in cells):
                    return cells[0]
        else:
            # Preserve the ordinary origin and direction order even when
            # the observed board contains lines for both sides.
            winning = min(
                ((origin, direction, next(iter(counts))) for origin, direction, counts in
                 _rolling_placing_counts(position.cells, shape, self.line) if len(counts) == 1 and "" not in counts),
                default=None,
            )
            if winning is not None:
                return winning[2]
        if all(cell for row in position.cells for cell in row):
            return "-"  # full and no line: drawn
        return ""

    def worth(self, position: Position, side: str) -> float:
        """Open lines: each line holding pieces of one side only is worth more the more it holds."""
        held = self._evidence(position)
        if held is not None and side in (self.first, self.second):
            return (held.score if side == self.first else -held.score) / (4 ** self.line)
        opponent = self.other(side)
        shape = position.rows, position.columns
        if _placing_lines_fit(*shape, self.line):
            counts = ((cells.count(side), cells.count(opponent)) for cells in self._lines(position))
        else:
            counts = ((held[side], held[opponent]) for _, _, held in _rolling_placing_counts(position.cells, shape, self.line))
        return sum(_open_line_worth(mine, theirs) for mine, theirs in counts) / (4 ** self.line)
