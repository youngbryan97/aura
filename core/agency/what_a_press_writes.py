"""What a press writes into a part of the picture, cell by cell, and the presses that make it look as another part shows.

A press may put a colour in at one end of a row and push the rest along, paint a whole row, or turn a corner of a board about. All of
these are one thing seen from the cells: each cell keeps what it holds, or is given a colour, or is given what another cell held. That is
read from what the same press has done so far. The simplest reading that fits all of it is believed until a press does otherwise, and
then it is read anew with that press among the rest. A button like one that is known is taken to do the same, as far along as it lies.

With every button read so, nothing has to be tried to know what comes of a row of presses, and the shortest that serves is looked for
from what is to what is shown.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.agency.what_is_to_be_copied import TURNS, Box, Copying
from core.agency.what_is_to_look_alike import AS_WIDE
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["Writing"]

#: How many presses of one button are kept, and how often she sets out for the same look, learning each time where it came out otherwise.
KEPT, OFTEN = 12, 6
#: The most cells a part may have, and the most looks that are gone through, counted in cells.
MOST_CELLS, MOST_LOOKED_AT = 600, 1_500_000
#: What one look costs beside its cells, counted in cells.
OVERHEAD = 100
#: The largest share of a picture that is a part of it, and the share of a part that may be some speck that has nothing to do with it.
A_PART, SPECKS = 0.5, 0.02

#: For each cell, where what it holds after the press comes from: a cell by its number, or a colour by the number of cells and itself on top.
Comes = np.ndarray


def _comes(before: np.ndarray, after: np.ndarray) -> Comes | None:
    """The simplest reading of what one press does, from pictures of the part before and after (press, rows, columns)."""
    presses, rows, columns = before.shape
    many, here = rows * columns, np.arange(rows * columns)
    was, now = before.reshape(presses, many), after.reshape(presses, many)
    comes = here.copy()
    same = (was == now).all(axis=0)
    given = ~same & (now == now[0]).all(axis=0)
    comes[given] = many + now[0][given]
    left, moved = np.flatnonzero(~same & ~given), np.zeros(many, bool)
    while len(left):
        # Which cells held before, at every press, what each of these held after: and how far off they lie, of all of them the way that serves most.
        fits = (now[:, left, None] == was[:, None, :]).all(axis=0)
        fits[np.arange(len(left)), left] = False
        to, of = np.nonzero(fits)
        if not len(to):
            break
        down, across = of // columns - left[to] // columns, of % columns - left[to] % columns
        ways, serves = np.unique(np.stack([down, across]), axis=1, return_counts=True)
        best = max(range(len(serves)), key=lambda one: (serves[one], -abs(ways[0, one]) - abs(ways[1, one])))
        down, across = (int(one) for one in ways[:, best])
        inside = (0 <= here // columns + down) & (here // columns + down < rows) & (0 <= here % columns + across) & (here % columns + across < columns)
        source = np.where(inside, here + down * columns + across, here)
        fits_on = inside & (now == was[:, source]).all(axis=0)
        # What had to be read as going along tells more than a colour that only happens to have been the same each time.
        along = fits_on & (comes != here)
        along[left] = fits_on[left]
        along &= ~moved
        comes[along], moved[along] = source[along], True
        left = left[~fits_on[left]]
        # What goes along by one goes on along: a cell that has shown nothing yet is given what the one before it held, if that one changes.
        while (on := fits_on & (comes == here) & (comes != here)[source]).any():
            comes[on] = source[on]
    return comes if len(left) <= SPECKS * many else None


def _as_the_others(does: dict[Place, Comes], cells: dict[Place, tuple[np.ndarray, np.ndarray]]) -> dict[Place, Comes]:
    """The readings, where what one button moves along is taken to be moved so by another too, if that fits all it has done and tells some
    of it: two that put colours into one row push it along alike, though one of them has been pressed only once."""
    read = dict(does)
    for at, own in does.items():
        before, after = (one.reshape(len(one), -1) for one in cells[at])
        here = np.arange(own.size)
        for other in sorted((comes for one, comes in does.items() if one != at), key=lambda comes: -int(((comes != here) & (comes < comes.size)).sum())):
            moved = np.flatnonzero((other != here) & (other < other.size))
            if len(moved) <= int(((own != here) & (own < own.size)).sum()):
                break
            if (after[:, moved] != before[:, other[moved]]).mean() <= SPECKS and (before[:, moved] != after[:, moved]).any():
                read[at] = own.copy()
                read[at][moved] = other[moved]
                break
    return read


def _on(lie: list[Patch], at: Place) -> Patch | None:
    """What lies at a place."""
    return next((patch for patch in lie if patch.top <= at[0] < patch.top + patch.mask.shape[0] and patch.left <= at[1] < patch.left + patch.mask.shape[1]
                 and patch.mask[at[0] - patch.top, at[1] - patch.left]), None)


@dataclass
class Writing:
    """What presses have written, in one world."""

    #: By the place pressed: the picture before and after, for each press of this stage.
    seen: dict[Place, list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)
    tries: Counter[bytes] = field(default_factory=Counter)
    made: set[bytes] = field(default_factory=set)
    #: What the presses she is about to make are to come to: where, in which part, and how it will look.
    foretold: list[tuple[Place, Box, np.ndarray]] = field(default_factory=list)
    #: How often each place has been pressed, and what was read of what a press there does when it had been pressed so often.
    often: Counter[Place] = field(default_factory=Counter)
    known: dict[tuple[Place, Box, int], tuple[int, Comes | None]] = field(default_factory=dict)
    #: How the stage looked before anything was pressed in it.
    first: np.ndarray | None = None

    def begin(self) -> None:
        for kept in (self.seen, self.tries, self.made, self.foretold, self.often, self.known):
            kept.clear()
        self.first = None

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> bool:
        """Keep what a press did. True where it did otherwise than was foretold."""
        if self.first is None:
            self.first = before
        self.often[at] += 1
        kept = self.seen.setdefault(at, [])
        kept.append((np.where(counts, 0, before), np.where(counts, 0, after)))
        del kept[:-KEPT]
        if not self.foretold:
            return False
        where, box, look = self.foretold.pop(0)
        if where == at and (after[box[0]:box[2], box[1]:box[3]] != look).mean() <= SPECKS:
            return False
        self.foretold.clear()
        return where == at

    def from_the_start(self, read: np.ndarray) -> tuple[list[Place], str] | None:
        """The same from how the stage began. What has been written over cannot always be had back."""
        return None if self.first is None else self.next(self.first, read)

    def next(self, picture: np.ndarray, read: np.ndarray) -> tuple[list[Place], str] | None:
        """The fewest presses that make the part they write in look as one cut like it does. ``read`` is the picture as she reads it, in which
        parts may be told apart that are not in the one that was drawn."""
        wrote = [(int(down), int(across)) for kept in self.seen.values() for before, after in kept[-1:] for down, across in np.argwhere(before != after)[:1]]
        if not wrote:
            return None
        for shown, own in dict.fromkeys([*Copying.pairs(read, wrote), *Copying.pairs(picture, wrote), *self._ruled_alike(picture)]):
            mine = picture[own[0]:own[2], own[1]:own[3]]
            # What is written is written upright. A quarter round it would say something else.
            for turn, turned in enumerate(TURNS[:AS_WIDE]):
                theirs = turned(picture[shown[0]:shown[2], shown[1]:shown[3]])
                goal = theirs.tobytes() + repr((own, turn)).encode()
                if (theirs == mine).all():
                    self.made.add(goal)
                if goal in self.made or self.tries[goal] >= OFTEN or (way := self._way(picture, theirs, own)) is None:
                    continue
                if not way:
                    self.made.add(goal)
                    continue
                self.tries[goal] += 1
                self.foretold = [(at, own, look) for at, look in way]
                return [at for at, _look in way], f"{len(way)} presses that write one part as another is"
        return None

    def _ruled_alike(self, picture: np.ndarray) -> list[tuple[Box, Box]]:
        """Where nothing walls a part in: all that presses have written in so far, and buttons like those would, with each place elsewhere that
        has the same lines in it."""
        by_button = {at: wrote for at, kept in self.seen.items() if (wrote := np.any([before != after for before, after in kept], axis=0)).any()}
        if not by_button:
            return []
        written = np.any(list(by_button.values()), axis=0)
        found = self._with_the_same_lines(picture, written)
        lie = patches(picture)
        likely = written.copy()
        for at, wrote in by_button.items():
            on = _on(lie, at)
            for patch in lie:
                if on is not None and patch.kind == on.kind:
                    by = patch.middle[0] - on.middle[0], patch.middle[1] - on.middle[1]
                    rows, columns = np.nonzero(wrote)
                    if (0 <= rows + by[0]).all() and (rows + by[0] < len(picture)).all() and (0 <= columns + by[1]).all() and (columns + by[1] < picture.shape[1]).all():
                        likely[rows + by[0], columns + by[1]] = True
        return found if (likely == written).all() else [*self._with_the_same_lines(picture, likely), *found]

    @staticmethod
    def _with_the_same_lines(picture: np.ndarray, written: np.ndarray) -> list[tuple[Box, Box]]:
        rows, columns = np.nonzero(written)
        own = int(rows.min()), int(columns.min()), int(rows.max()) + 1, int(columns.max()) + 1
        tall, wide = own[2] - own[0], own[3] - own[1]
        if tall * wide > picture.size * A_PART:
            return []
        mine, still = picture[own[0]:own[2], own[1]:own[3]], ~written[own[0]:own[2], own[1]:own[3]]
        lines = {int(colour): (mine == colour) for colour in np.unique(mine[still]) if (picture[written] != colour).all()}
        found = []
        for line in lines.values():
            if not line.any(axis=0).all() or not line.any(axis=1).all():
                # Lines go through from side to side one way, and from top to bottom the other.
                continue
            colour = int(mine[line][0])
            windows = np.lib.stride_tricks.sliding_window_view(picture == colour, (tall, wide))
            alike = (windows == line).all(axis=(2, 3))
            for top, left in np.argwhere(alike).tolist():
                if not written[top:top + tall, left:left + wide].any() and (top >= own[2] or top + tall <= own[0] or left >= own[3] or left + wide <= own[1]):
                    found.append(((top, left, top + tall, left + wide), own))
        return found

    def _way(self, picture: np.ndarray, theirs: np.ndarray, own: Box) -> list[tuple[Place, np.ndarray]] | None:
        """The fewest presses from how the part looks to how it is to look, each with what it will look like then."""
        mine = picture[own[0]:own[2], own[1]:own[3]]
        drawn = {at: np.array([[one[own[0]:own[2], own[1]:own[3]] for one in two] for two in kept]) for at, kept in self.seen.items()}
        drawn = {at: two for at, two in drawn.items() if (two[:, 0] != two[:, 1]).any()}
        cell = self._cell([mine, theirs, *(one for two in drawn.values() for one in two.reshape(-1, *mine.shape))])
        rows, columns = mine.shape[0] // cell, mine.shape[1] // cell
        if not drawn or rows * columns > MOST_CELLS:
            return None
        cells = {at: (two[:, 0, ::cell, ::cell], two[:, 1, ::cell, ::cell]) for at, two in drawn.items()}
        does = _as_the_others({at: comes for at, two in cells.items() if (comes := self._read(at, own, cell, two)) is not None}, cells)
        does |= dict(self._those_like(picture, does, cell, (rows, columns)))
        # Two buttons that do the same are one.
        buttons = list({comes.tobytes(): (at, comes) for at, comes in reversed(does.items()) if (comes != np.arange(comes.size)).any()}.values())
        first: np.ndarray = mine[::cell, ::cell].ravel().astype(np.int64)
        goal: np.ndarray = theirs[::cell, ::cell].ravel().astype(np.int64)
        if not buttons:
            return None
        never = ~np.any([comes != np.arange(comes.size) for _at, comes in buttons], axis=0) & (first != goal)
        if never.mean() > SPECKS:
            return None
        goal[never] = first[never]
        if (first == goal).all():
            return []
        colours = np.arange(max(int(first.max()), int(goal.max()), *(int(comes.max()) - comes.size for _at, comes in buttons), 0) + 1)
        what = [comes for _at, comes in buttons]
        lay = first
        if all(((comes >= comes.size) | (comes == np.arange(comes.size))).all() for comes in what):
            # Where nothing is moved along, cells that hold the same, are to hold the same and are given the same by every button are one.
            alike = np.stack([first, goal, *(np.where(comes >= comes.size, comes, -1) for comes in what)])
            _kinds, one_of = np.unique(alike, axis=1, return_index=True)
            first, goal = first[one_of], goal[one_of]
            what = [np.where(comes[one_of] >= comes.size, comes[one_of] - comes.size + len(one_of), np.arange(len(one_of))) for comes in what]
        looks, came, edge = [first], [(-1, -1)], [0]
        known = {first.tobytes()}
        while edge and len(looks) * (first.size + OVERHEAD) < MOST_LOOKED_AT:
            then = []
            for number in edge:
                holds = np.concatenate([looks[number], colours])
                for button, comes in enumerate(what):
                    look = holds[comes]
                    if (name := look.tobytes()) in known:
                        continue
                    known.add(name)
                    then.append(len(looks))
                    looks.append(look)
                    came.append((number, button))
                    if (look == goal).all():
                        return self._back(lay, came, buttons, (rows, columns), cell)
            edge = then
        return None

    def _read(self, at: Place, own: Box, cell: int, two: tuple[np.ndarray, np.ndarray]) -> Comes | None:
        """What a button does, read once for as long as nothing more has been seen of it."""
        name = at, own, cell
        if name not in self.known or self.known[name][0] != self.often[at]:
            self.known[name] = self.often[at], _comes(*two)
        return self.known[name][1]

    @staticmethod
    def _back(look: np.ndarray, came: list[tuple[int, int]], buttons: list[tuple[Place, Comes]], size: tuple[int, int], cell: int) -> list[tuple[Place, np.ndarray]]:
        """The presses that led to the last look that was come to, each with how the part will look after it."""
        order, number = [], len(came) - 1
        while number:
            number, button = came[number]
            order.append(button)
        way = []
        for button in reversed(order):
            at, comes = buttons[button]
            look = np.concatenate([look, np.arange(max(int(comes.max()) - comes.size, 0) + 1)])[comes]
            way.append((at, np.kron(look.reshape(size), np.ones((cell, cell), np.int64))))
        return way

    @staticmethod
    def _cell(parts: list[np.ndarray]) -> int:
        """The largest square that everything the part has been seen to hold is made up of."""
        tall, wide = parts[0].shape
        for cell in range(min(tall, wide), 1, -1):
            if tall % cell == 0 and wide % cell == 0 and all((np.kron(part[::cell, ::cell], np.ones((cell, cell), part.dtype)) == part).all() for part in parts):
                return cell
        return 1

    @staticmethod
    def _those_like(picture: np.ndarray, does: dict[Place, Comes], cell: int, size: tuple[int, int]) -> Iterator[tuple[Place, Comes]]:
        """What buttons that have not been pressed are taken to do, each as the nearest one drawn like it does, as far along as it lies."""
        rows, columns = size
        lie = patches(picture)
        known = [(patch.middle, patch.kind, comes) for at, comes in does.items() if (patch := _on(lie, at)) is not None]
        for patch in lie:
            alike = [(at, comes) for at, kind, comes in known if kind == patch.kind]
            if not alike or any(at == patch.middle for at, _comes_so in alike):
                continue
            at, comes = min(alike, key=lambda one: (abs(one[0][0] - patch.middle[0]) + abs(one[0][1] - patch.middle[1]), one[0]))
            by = patch.middle[0] - at[0], patch.middle[1] - at[1]
            if by[0] % cell or by[1] % cell:
                continue
            down, across = by[0] // cell, by[1] // cell
            taken, inside = np.arange(rows * columns), True
            for number in np.flatnonzero(comes != np.arange(comes.size)).tolist():
                to = number // columns + down, number % columns + across
                of = int(comes[number]) // columns + down, int(comes[number]) % columns + across
                inside = inside and 0 <= to[0] < rows and 0 <= to[1] < columns and (comes[number] >= comes.size or (0 <= of[0] < rows and 0 <= of[1] < columns))
                if inside:
                    taken[to[0] * columns + to[1]] = comes[number] if comes[number] >= comes.size else of[0] * columns + of[1]
            if inside:
                yield patch.middle, taken
