"""A press that carries what lies on a board round: four squares about a knob go a quarter round, a row goes along by one and what falls
off its end comes in at the other, two lines change about.

Nothing comes and nothing goes at such a press, so what the board holds is always the same, and a board beside it that holds as many of
each is likely to show how it is to lie. Each way of carrying is a small rule about where the button is: held against every press she
has made there, the simplest that foretells them all is believed, and is taken to hold for the other buttons of its kind on that side.
How to press then is looked for from both ends at once (Pohl, 1971), and the way found is the shortest there is.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches
from core.perception.what_is_laid_in_cells import without_gaps

__all__ = ["CarryingRound"]

#: How many squares wide a cell may be, and how many cells a side a board has.
WIDE, CELLS = range(16, 1, -1), range(2, 9)
#: The most ways of lying that are looked through, and how often she sets out for the same one.
MOST_LOOKED_AT, OFTEN = 60000, 3
#: The ways a board may be shown: as it is, as in a glass beside it or under it, and turned half round.
TURNS: tuple[Callable[[np.ndarray], np.ndarray], ...] = (np.asarray, np.fliplr, np.flipud, lambda part: part[::-1, ::-1])

#: What is done to a board: which cell each cell takes its look from.
Carried = np.ndarray
#: A way of carrying: its name and how it goes.
Way = tuple[str, int, int]
#: The button's kind, and the side of the board it is on.
Button = tuple[tuple[Any, ...], str]


@dataclass(frozen=True)
class Board:
    """Where a board lies in the picture, how large its cells are and how many there are."""

    top: int
    left: int
    cell: int
    rows: int
    columns: int

    def read(self, cells: np.ndarray) -> np.ndarray:
        return cells[self.top:self.top + self.rows * self.cell:self.cell, self.left:self.left + self.columns * self.cell:self.cell]

    def by_cells(self, at: Place) -> tuple[float, float]:
        """A place in the picture counted in cells from the board's corner."""
        return (at[0] + 0.5 - self.top) / self.cell, (at[1] + 0.5 - self.left) / self.cell

    def side(self, at: Place) -> str:
        down, across = self.by_cells(at)
        return ("above" if down < 0 else "below" if down > self.rows else "") + ("left" if across < 0 else "right" if across > self.columns else "") or "on"


def _whole_cells(picture: np.ndarray, cell: int) -> np.ndarray:
    """By its first corner: the colour of the cell that begins there, or -1 where it is of more than one."""
    rows, columns = picture.shape
    found: np.ndarray = np.full(picture.shape, -1, np.int32)
    if rows < cell or columns < cell:
        return found
    windows = np.lib.stride_tricks.sliding_window_view(picture, (cell, cell))
    low, high = windows.min(axis=(2, 3)), windows.max(axis=(2, 3))
    found[:low.shape[0], :low.shape[1]] = np.where(low == high, low, -1)
    return found


def _ways(board: Board, way: Way, at: Place) -> Carried | None:
    """Which cell each takes its look from, by that way of carrying, for a button there."""
    name, how, sense = way
    down, across = board.by_cells(at)
    cells = np.arange(board.rows * board.columns).reshape(board.rows, board.columns)
    out = cells.copy()
    if name == "turn":
        top, left = round(down - how / 2), round(across - how / 2)
        if abs(down - how / 2 - top) > 0.3 or abs(across - how / 2 - left) > 0.3 or top < 0 or left < 0 or top + how > board.rows or left + how > board.columns:
            return None
        out[top:top + how, left:left + how] = np.rot90(cells[top:top + how, left:left + how], sense)
        return out
    line, many = (int(np.floor(down)), board.rows) if name.startswith("row") else (int(np.floor(across)), board.columns)
    if not 0 <= line < many:
        return None
    lines, turned = (out, cells) if name.startswith("row") else (out.T, cells.T)
    lines[line] = turned[line][::-1] if name.endswith("over") else np.roll(turned[line], sense)
    return out


#: The simplest first.
WAYS: list[Way] = [*(("turn", how, sense) for how in (2, 3, 4) for sense in (-1, 1)), *((name, 1, sense) for name in ("row", "column") for sense in (1, -1)),
                   ("row over", 1, 1), ("column over", 1, 1)]


@dataclass
class CarryingRound:
    """What presses carry round, in one world."""

    #: What each button may do, the simplest first, and every press at one in this stage: the board before and after.
    does: dict[Button, list[Way]] = field(default_factory=dict)
    boards: tuple[Board, Board] | None = None
    #: The squares that presses have changed in this stage, and the colours that went about there.
    changed: np.ndarray | None = None
    moved: set[int] = field(default_factory=set)
    #: The presses of this stage: the button, its middle, and the pictures before and after.
    presses: list[tuple[Patch, np.ndarray, np.ndarray]] = field(default_factory=list)
    holds: bool = True
    tried: Counter[bytes] = field(default_factory=Counter)

    def begin(self) -> None:
        self.boards, self.changed = None, None
        self.moved.clear()
        self.presses.clear()
        self.tried.clear()
        self.holds = True

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> None:
        """What a press did. A press that brings something or takes something away carries nothing round."""
        if not self.holds or not ((before != after) & ~counts).any():
            return
        on = next((one for one in patches(before, [int(before[at])]) if at in set(zip(*map(np.ndarray.tolist, one.places), strict=True))), None)
        if on is None or on.colour != ground and (before != after)[on.places].any():
            self.holds = False
            return
        if on.colour != ground:
            before, after = self._without(on, before), self._without(on, after)
        before, after = without_gaps(before, ground), without_gaps(after, ground)
        differ = (before != after) & ~counts
        if sorted(before[differ].tolist()) != sorted(after[differ].tolist()):
            self.holds = False
            return
        self.changed = differ if self.changed is None else self.changed | differ
        self.moved |= set(before[differ].tolist())
        if on.colour != ground:
            # Beside a button there is nothing to know it by again.
            self.presses.append((on, before, after))
        self.boards = next((boards for boards in self._two_boards(before) if self._explains(boards[0])), None)

    @staticmethod
    def _without(button: Patch, picture: np.ndarray) -> np.ndarray:
        """The picture with what is under the buttons in their place, as far as what is beside them tells: they may lie over corners."""
        from scipy import ndimage

        lies_over = np.zeros(picture.shape, bool)
        for one in patches(picture, [button.colour]):
            if one.kind == button.kind:
                lies_over[one.places] = True
        _far, (down, across) = ndimage.distance_transform_edt(lies_over, return_indices=True)
        colours: np.ndarray = np.asarray(picture[down, across])
        return colours

    def _two_boards(self, picture: np.ndarray) -> Iterator[tuple[Board, Board]]:
        """The board that presses change and one beside it that holds as many of each: of the largest cells, with the most of them."""
        if self.changed is None or not self.changed.any():
            return
        rows, columns = np.nonzero(self.changed.any(axis=1))[0], np.nonzero(self.changed.any(axis=0))[0]
        first, last = (int(rows[0]), int(columns[0])), (int(rows[-1]) + 1, int(columns[-1]) + 1)
        for cell in WIDE:
            if (last[0] - first[0]) % cell or (last[1] - first[1]) % cell:
                continue
            cells = _whole_cells(picture, cell)
            # Of what lies about, only what has been seen to go is of a board.
            cells[~np.isin(cells, list(self.moved))] = -1
            least = (last[0] - first[0]) // cell, (last[1] - first[1]) // cell
            sizes = sorted((size for size in product(CELLS, CELLS) if size[0] >= least[0] and size[1] >= least[1]), key=lambda size: -size[0] * size[1])
            for tall, wide in sizes:
                for own in self._over(first, least, cell, (tall, wide), cells):
                    if (other := self._alike(own, cells)) is not None:
                        yield own, other

    @staticmethod
    def _over(first: Place, least: tuple[int, int], cell: int, size: tuple[int, int], cells: np.ndarray) -> Iterator[Board]:
        """Every board of that size, all of whole cells, that has in it what presses changed."""
        for down, across in product(range(size[0] - least[0] + 1), range(size[1] - least[1] + 1)):
            board = Board(first[0] - down * cell, first[1] - across * cell, cell, *size)
            if board.top >= 0 and board.left >= 0 and board.top + size[0] * cell <= cells.shape[0] and board.left + size[1] * cell <= cells.shape[1] and (
                    board.read(cells) >= 0).all():
                yield board

    @staticmethod
    def _alike(own: Board, cells: np.ndarray) -> Board | None:
        """A board of the same size beside it, with as many cells of each colour, that lies otherwise."""
        looks = own.read(cells)
        colours, often = np.unique(looks, return_counts=True)
        if len(colours) < 2:
            return None
        tall, wide = own.rows * own.cell, own.columns * own.cell
        room = cells.shape[0] - tall + 1, cells.shape[1] - wide + 1
        if min(room) < 1:
            return None
        fits = np.ones(room, bool)
        for colour, many in zip(colours, often, strict=True):
            there = (cells == colour).astype(np.int32)
            total = sum(there[down * own.cell:down * own.cell + room[0], across * own.cell:across * own.cell + room[1]]
                        for down, across in product(range(own.rows), range(own.columns)))
            fits &= total == many
        places = [(int(down), int(across)) for down, across in np.argwhere(fits)
                  if abs(down - own.top) >= tall or abs(across - own.left) >= wide]
        nearest = min(places, key=lambda at: abs(at[0] - own.top) + abs(at[1] - own.left), default=None)
        return None if nearest is None else Board(*nearest, own.cell, own.rows, own.columns)

    def _explains(self, own: Board) -> bool:
        """Whether every press so far carried that board round in some way she knows of, the same at the same kind of button. What that
        leaves of the ways each may do it is what she goes by."""
        does = dict(self.does)
        for button, before, after in self.presses:
            what = button.kind, own.side(button.middle)
            was, now = (own.read(_whole_cells(picture, own.cell)).ravel() for picture in (before, after))
            does[what] = [way for way in does.get(what, WAYS) if (carried := _ways(own, way, button.middle)) is not None and (was[carried.ravel()] == now).all()]
            if not does[what] or (now < 0).any():
                return False
        self.does = does
        return True

    def next(self, picture: np.ndarray, ground: int) -> tuple[list[Place], str] | None:
        """The presses that bring the board to lie as the other does, or one that shows what a button on another side does."""
        if not self.holds or not self.does:
            return None
        kinds = {what[0] for what in self.does}
        there = [one for one in patches(picture, [kind[0] for kind in kinds]) if one.kind in kinds and one.colour != ground]
        if self.boards is None:
            pressed = {button.middle for button, _before, _after in self.presses}
            new = next((one for one in there if one.middle not in pressed), None)
            return None if new is None else ([new.middle], "which board this one carries round")
        own, shown = self.boards
        cells = _whole_cells(without_gaps(self._without(there[0], picture) if there else picture, ground), own.cell)
        now, wanted = own.read(cells), shown.read(cells)
        if (now < 0).any() or (wanted < 0).any():
            return None
        new = next((one for one in there if (one.kind, own.side(one.middle)) not in self.does), None)
        if new is not None:
            return [new.middle], "what a button on this side carries round is not known"
        carries = []
        for one in there:
            ways = self.does[one.kind, own.side(one.middle)]
            carried = next((carried for way in ways if (carried := _ways(own, way, one.middle)) is not None), None)
            if carried is not None:
                carries.append((one.middle, carried.ravel()))
        for turned in TURNS:
            goal = turned(wanted)
            if goal.shape != now.shape or (goal == now).all():
                continue
            what = now.tobytes() + goal.tobytes()
            if self.tried[what] >= OFTEN:
                continue
            self.tried[what] += 1
            if way := _way_there(now.ravel(), goal.ravel(), [carried for _at, carried in carries]):
                return [carries[number][0] for number in way], f"{len(way)} presses that carry one board round to lie as another"
        return None


def _way_there(now: np.ndarray, goal: np.ndarray, carries: list[np.ndarray]) -> list[int] | None:
    """The fewest presses from the one to the other, looked for from both ends at once."""
    back = [np.argsort(carried) for carried in carries]
    ends = [{now.tobytes(): None}, {goal.tobytes(): None}]
    came: list[dict[bytes, tuple[bytes, int] | None]] = [dict(end) for end in ends]
    edges = [deque([now]), deque([goal])]
    while edges[0] and edges[1] and len(came[0]) + len(came[1]) < MOST_LOOKED_AT:
        side = 0 if len(edges[0]) <= len(edges[1]) else 1
        for _one in range(len(edges[side])):
            here = edges[side].popleft()
            key = here.tobytes()
            for number, carried in enumerate(carries if side == 0 else back):
                then = here[carried]
                name = then.tobytes()
                if name in came[side]:
                    continue
                came[side][name] = key, number
                if name in came[1 - side]:
                    return _along(name, came)
                edges[side].append(then)
    return None


def _along(met: bytes, came: list[dict[bytes, tuple[bytes, int] | None]]) -> list[int]:
    """The presses to where the two ends met, and on from there."""
    first, last = [], []
    at = met
    while (step := came[0][at]) is not None:
        at, number = step
        first.append(number)
    at = met
    while (step := came[1][at]) is not None:
        at, number = step
        last.append(number)
    return first[::-1] + last
