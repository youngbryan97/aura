"""One part of the picture that her acts set, and another that shows how it is to be set.

A wheel turned to the figure that hangs over it, as many dots put into a box as stand above it, a bar brought to the length of the one
beside it: what is to be alike differs, and that something is to be alike does not. So for every part that her acts change she reads
how it looks, how many pieces it holds and how large it is, and reads the same of what stays as it is and lies in line with it. Each
act at a button, or by a key at a place, is kept as what it made of what was there. How to get from what is to what is shown is then a
way through those (Dijkstra, 1959), and where the numbers go on by the same step every time they are taken to go on so.

What has been made alike with nothing coming of it was not what was wanted, and what ended a stage is tried first in the next.
Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["Control", "Matching"]

Box = tuple[int, int, int, int]
Value = Hashable

#: How much of the picture a part may be, how many parts one act may change, and how many of her acts are kept.
MOST, PARTS, KEPT = 0.25, 3, 200
#: How often she sets out from one and the same picture, how many places are tried for another setting, and the longest way looked for.
OFTEN, OTHERS, LONGEST = 2, 12, 40
FAR = 1e6


@dataclass(frozen=True)
class Control:
    """What she acts by: a button of a kind, or a key; and where."""

    name: Any
    at: Place


@dataclass
class Area:
    """A part that acts of hers set."""

    box: Box
    colours: set[int]
    by: set[Control] = field(default_factory=set)
    #: The colour of the one piece in it that goes, and whether it goes down or across.
    goes: tuple[int, int] | None = None

    def middle(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


@dataclass(frozen=True)
class Shown:
    """A part that stays as it is."""

    box: Box
    content: bytes
    shape: tuple[int, int]
    colour: int

    @property
    def mask(self) -> np.ndarray:
        lies: np.ndarray = np.frombuffer(self.content, bool).reshape(self.shape)
        return lies


def _look(mask: np.ndarray) -> Value:
    return mask.shape, mask.tobytes()


def _number(mask: np.ndarray) -> Value:
    from scipy import ndimage

    return int(ndimage.label(mask)[1])


def _size(mask: np.ndarray) -> Value:
    return int(mask.sum())


def _pieces(mask: np.ndarray) -> set[tuple[int, int, bytes]]:
    return {one.shape for one in patches(mask.astype(np.int16), [1])}


#: In what two parts may be meant to be alike, and whether two parts can be compared in it at all.
ALIKE: dict[str, tuple[Callable[[np.ndarray], Value], Callable[[np.ndarray, np.ndarray], bool]]] = {
    "look": (_look, lambda mine, theirs: mine.shape == theirs.shape),
    "number": (_number, lambda mine, theirs: len(both := _pieces(mine) | _pieces(theirs)) == 1 and max(next(iter(both))[:2]) * 2 <= max(*mine.shape, *theirs.shape)),
    "size": (_size, lambda mine, theirs: bool(mine.all() and theirs.all()) and (mine.shape[0] == theirs.shape[0] or mine.shape[1] == theirs.shape[1])),
}


#: Where the one piece that goes stands, by twice its middle. It is read from the picture, not from what the part holds.
PLACE = "place"


def _together(mask: np.ndarray, gap: int = 1) -> tuple[np.ndarray, list[Box]]:
    """The squares numbered by the lots they lie in, a lot being all that is no further apart than that, and the box of each lot."""
    from scipy import ndimage

    near, _many = ndimage.label(ndimage.binary_dilation(mask, np.ones((3, 3)), gap) if gap else mask)
    near = np.where(mask, near, 0)
    return near, [(where[0].start, where[1].start, where[0].stop, where[1].stop) for where in ndimage.find_objects(near) if where is not None]


def _meet(one: Box, two: Box) -> bool:
    return one[0] < two[2] and two[0] < one[2] and one[1] < two[3] and two[1] < one[3]


def _cropped(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
    return mask[:0, :0] if not len(rows) else mask[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]


@dataclass
class Matching:
    """What her acts set in one world, and what it may be meant to be like."""

    areas: list[Area] = field(default_factory=list)
    log: list[tuple[Control, np.ndarray, np.ndarray]] = field(default_factory=list)
    #: What each kind of control made of what was there, by what is compared: kept from stage to stage.
    makes: dict[tuple[str, Any, str], dict[Value, Value]] = field(default_factory=dict)
    ended_by: list[str] = field(default_factory=list)
    refuted: set[str] = field(default_factory=set)
    at: str = ""
    tries: Counter[tuple[str, bytes]] = field(default_factory=Counter)
    others: set[Control] = field(default_factory=set)
    #: Where things have changed with no act of hers for it.
    loose: set[Box] = field(default_factory=set)

    def ended(self) -> None:
        """A stage has ended: by the way she was at, if she was at one."""
        if self.at:
            self.ended_by = [self.at, *(one for one in self.ended_by if one != self.at)]

    def begin(self) -> None:
        self.areas.clear()
        self.log.clear()
        self.tries.clear()
        self.others.clear()
        self.loose.clear()
        self.at = ""

    def acted(self, control: Control, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> None:
        """What an act set. A press that changes what it is on, or draws a ring about it, is no button's: it took something up, put it
        down, turned it or marked it."""
        if before.shape != after.shape:
            return
        differ = (before != after) & ~counts
        self.others.add(control)
        if not differ.any():
            return
        near, boxes = _together(differ, 2)
        if any(box[0] <= control.at[0] < box[2] and box[1] <= control.at[1] < box[3] for box in boxes):
            return
        found = []
        for number, box in zip(np.unique(near[near > 0]).tolist(), boxes, strict=True):
            if any(_meet(box, one) for one in self.loose):
                continue
            squares = near == number
            colours = set(np.unique(before[squares]).tolist()) | set(np.unique(after[squares]).tolist())
            found.append(self._grown(box, colours - {ground}, (before, after)))
        if not 0 < len(found) <= PARTS or any((box[2] - box[0]) * (box[3] - box[1]) > MOST * before.size for box, _colours in found):
            return
        self.log.append((control, before, after))
        del self.log[:-KEPT]
        for box, colours in found:
            same = [area for area in self.areas if _meet(area.box, box)]
            whole = Area((min([box[0], *(one.box[0] for one in same)]), min([box[1], *(one.box[1] for one in same)]),
                          max([box[2], *(one.box[2] for one in same)]), max([box[3], *(one.box[3] for one in same)])),
                         colours.union(*(one.colours for one in same)), {control}.union(*(one.by for one in same)),
                         next((one.goes for one in same if one.goes), None))
            self.areas = [area for area in self.areas if area not in same] + [whole]
        for area in self.areas:
            for by, was, now in self.log:
                if by in area.by:
                    self._learn(area, by, was, now)

    def passed(self, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> None:
        """What changed while she only went from one place to another goes by itself. No act of hers sets it."""
        differ = (before != after) & ~counts
        if before.shape != after.shape or not differ.any():
            return
        self.loose |= set(_together(differ, 2)[1])
        self.areas = [area for area in self.areas if not any(_meet(area.box, box) for box in self.loose)]

    @staticmethod
    def _grown(box: Box, colours: set[int], pictures: Iterable[np.ndarray]) -> tuple[Box, set[int]]:
        """The part with all that lies close about it and is of the same colours: what an act adds to is as much of it as what it adds."""
        for picture in pictures:
            for other in _together(np.isin(picture, list(colours)))[1]:
                if _meet(other, (box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2)):
                    box = min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])
        return box, colours

    @staticmethod
    def _content(area: Area, picture: np.ndarray) -> np.ndarray:
        return _cropped(np.isin(picture[area.box[0]:area.box[2], area.box[1]:area.box[3]], list(area.colours)))

    def _learn(self, area: Area, by: Control, was: np.ndarray, now: np.ndarray) -> None:
        before, after = self._content(area, was), self._content(area, now)
        for what, (value, _can) in ALIKE.items():
            self.makes.setdefault((what, by.name, self._side(by, area)), {})[value(before)] = value(after)
        if area.goes is None:
            area.goes = next(((colour, axis) for colour in sorted(area.colours) for axis in (0, 1)
                              if (one := self._stands(area, colour, was)) is not None and (two := self._stands(area, colour, now)) is not None
                              and one[axis] != two[axis] and one[1 - axis] == two[1 - axis]), None)
        if area.goes is not None and (one := self._stands(area, area.goes[0], was)) is not None and (two := self._stands(area, area.goes[0], now)) is not None:
            self.makes.setdefault((PLACE, by.name, self._side(by, area)), {})[one[area.goes[1]]] = two[area.goes[1]]

    @staticmethod
    def _stands(area: Area, colour: int, picture: np.ndarray) -> Place | None:
        """Twice the middle of the one piece of that colour in the part, if it is one and small."""
        part = picture[area.box[0]:area.box[2], area.box[1]:area.box[3]]
        there = patches(part, [colour])
        if len(there) != 1 or 2 * there[0].mask.size > part.size:
            return None
        top, left, low, right = there[0].box
        return 2 * area.box[0] + top + low, 2 * area.box[1] + left + right

    @staticmethod
    def _side(by: Control, area: Area) -> str:
        """On which side of the part the button is. Two of one kind at its two ends do not do the same."""
        if isinstance(by.name, str):
            return ""
        down, across = by.at[0] - area.middle()[0], by.at[1] - area.middle()[1]
        return ("above" if down < 0 else "below") if abs(down) >= abs(across) else ("left" if across < 0 else "right")

    def next(self, picture: np.ndarray, ground: int, been: Iterable[Place] = ()) -> tuple[list[Control], str] | None:
        """What to act by, one after another, for what she sets to be like what is shown."""
        buttons = self._buttons(picture)
        if not self.areas:
            # What set something in an earlier stage is likely to in this one.
            new = self._another(buttons, been) if self.ended_by else None
            return None if new is None else ([new], "one of the kind that set something before")
        shown = self._shown(picture, ground, buttons)
        order = [*self.ended_by, *(what for what in (*ALIKE, PLACE) if what not in self.ended_by)]
        for what in order:
            if what in self.refuted and what not in self.ended_by:
                continue
            wanted = self._wanted(what, picture, shown)
            left = [(area, now, to) for area, now, to in wanted if now != to]
            if not wanted or (left and self.tries[what, picture.tobytes()] >= OFTEN):
                continue
            self.tries[what, picture.tobytes()] += bool(left)
            self.at = what
            for area, now, to in left:
                way = self._way(what, area, now, to, buttons)
                if way:
                    return way, f"to be of one {what} with what is shown beside it"
            if not left:
                new = self._another(buttons, been)
                if new is not None:
                    return [new], "another like it that may set something"
                self.refuted.add(what)
        self.at = ""
        return None

    def _buttons(self, picture: np.ndarray) -> list[Patch]:
        kinds = {name for _what, name, _side in self.makes if not isinstance(name, str)}
        return [one for one in patches(picture, sorted({kind[0] for kind in kinds})) if one.kind in kinds]

    def _shown(self, picture: np.ndarray, ground: int, buttons: list[Patch]) -> list[Shown]:
        """What lies about, colour by colour, that no act of hers sets and that is no button."""
        left = picture != ground
        for one in buttons:
            left[one.places] = False
        for area in self.areas:
            left[area.box[0]:area.box[2], area.box[1]:area.box[3]] = False
        found = []
        for colour in np.unique(picture[left]).tolist():
            of_it = left & (picture == colour)
            near, boxes = _together(of_it)
            for number, box in zip(np.unique(near[near > 0]).tolist(), boxes, strict=True):
                if (box[2] - box[0]) * (box[3] - box[1]) <= MOST * picture.size:
                    mask = near[box[0]:box[2], box[1]:box[3]] == number
                    found.append(Shown(box, mask.tobytes(), mask.shape, colour))
        return found

    def _wanted(self, what: str, picture: np.ndarray, shown: list[Shown]) -> list[tuple[Area, Value, Value]]:
        """Each part with what it is and what it is to be: like the nearest in line with it that it can be compared with, each its own."""
        from scipy.optimize import linear_sum_assignment

        parts = [(area, self._content(area, picture)) for area in self.areas]
        parts = [(area, mask) for area, mask in parts if mask.size and (what != PLACE or area.goes is not None and self._stands(area, area.goes[0], picture))]
        if not parts or not shown:
            return []
        far = np.full((len(parts), len(shown)), FAR)
        for row, (area, mask) in enumerate(parts):
            down, across = area.middle()
            for column, one in enumerate(shown):
                across_it = area.box[1] < one.box[3] and one.box[1] < area.box[3]
                in_line = area.box[0] < one.box[2] and one.box[0] < area.box[2] or across_it
                if what == PLACE:
                    # What shows how far it is to go lies over or under the way it goes, and is about as large as what goes there.
                    axis = area.goes[1] if area.goes else 0
                    in_line = in_line and across_it == bool(axis) and one.shape[axis] * 2 <= area.box[2 + axis] - area.box[axis]
                if in_line and (what == PLACE or ALIKE[what][1](mask, one.mask)):
                    far[row, column] = abs(down - (one.box[0] + one.box[2]) / 2) + abs(across - (one.box[1] + one.box[3]) / 2)
                    # What is of its own colours may as well be another part that she sets.
                    far[row, column] += sum(picture.shape) * (one.colour in area.colours)
        found = []
        for row, column in zip(*linear_sum_assignment(far), strict=True):
            area, mask = parts[row]
            if far[row, column] >= FAR:
                continue
            if what != PLACE:
                found.append((area, ALIKE[what][0](mask), ALIKE[what][0](shown[column].mask)))
            elif area.goes and (stands := self._stands(area, area.goes[0], picture)):
                axis, box = area.goes[1], shown[column].box
                found.append((area, stands[axis], box[axis] + box[2 + axis]))
        return found

    def _controls(self, area: Area, buttons: list[Patch]) -> dict[tuple[Any, str], Control]:
        """What sets that part: what has, and the nearest of each kind that set another, on the same side of it."""
        mine = {(by.name, self._side(by, area)): by for by in sorted(area.by, key=lambda by: (repr(by.name), by.at))}
        down, across = area.middle()
        taken = {by.at for other in self.areas if other is not area for by in other.by}
        for one in sorted(buttons, key=lambda one: abs(one.middle[0] - down) + abs(one.middle[1] - across)):
            by = Control(one.kind, one.middle)
            what = one.kind, self._side(by, area)
            if what not in mine and by.at not in taken and any((alike, *what) in self.makes for alike in (*ALIKE, PLACE)):
                mine[what] = by
        return mine

    def _way(self, what: str, area: Area, now: Value, to: Value, buttons: list[Patch]) -> list[Control] | None:
        """The fewest acts from the one to the other by what is known, or one that has not been tried on what is there now."""
        controls = self._controls(area, buttons)
        came: dict[Value, tuple[Value, Control] | None] = {now: None}
        edge = deque([(now, 0)])
        while edge:
            here, many = edge.popleft()
            if here == to:
                way = []
                while (step := came[here]) is not None:
                    here, by = step
                    way.append(by)
                return way[::-1]
            for name, by in controls.items():
                then = self._makes(what, name, here)
                if then is not None and then not in came and many < LONGEST:
                    came[then] = here, by
                    edge.append((then, many + 1))
        return next(([by] for name, by in controls.items() if self._makes(what, name, now) is None), None)

    def _makes(self, what: str, name: tuple[Any, str], here: Value) -> Value | None:
        known = self.makes.get((what, *name), {})
        if here in known or not isinstance(here, int):
            return known.get(here)
        steps = {then - was for was, then in known.items() if isinstance(then, int) and isinstance(was, int) and then != was}
        # The same step each time will be so again; nothing has fewer than none.
        return here + next(iter(steps)) if len(steps) == 1 and here + next(iter(steps)) >= 0 else None

    def _another(self, buttons: list[Patch], been: Iterable[Place]) -> Control | None:
        """One more of a kind that sets something, not used yet: a button like those, or the key where she has not used it."""
        if len(self.others) >= OTHERS * max(1, len(self.areas)):
            return None
        keys = {name for _what, name, _side in self.makes if isinstance(name, str)}
        there = [Control(one.kind, one.middle) for one in buttons] + [Control(key, at) for at in been for key in sorted(keys)]
        return next((one for one in there if one not in self.others), None)
