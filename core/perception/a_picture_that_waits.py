"""A drawn picture that stays as it is until she acts: what is in it, and what one act did to it.

What moves by itself is read twenty times a second and by how it goes (core/perception/what_moves_in_the_picture.py). A puzzle
drawn on squares is neither that nor a page of words. It holds still, every square of it is one plain colour, and the only
thing that changes it is an act of hers. So two pictures can be laid over each other exactly, and what differs is what her act
did: this went four squares up, that turned, that one changed colour, and a bar at the edge got shorter.

``patches`` finds what is in one picture: each piece of one colour, with its shape. ``what_changed`` reads two pictures one act
apart. A thing drawn in several colours is found by its going as one, and by nothing else.

Nothing here knows a game, a colour's meaning or a size.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

__all__ = ["Change", "Patch", "Together", "colour_groups", "drawn_on_squares", "ground_colour", "ground_of_the_place", "lies_on", "the_place", "patches", "what_changed", "whole_things"]

#: The most colours a picture drawn on squares has. A photograph, or a picture with shading, has hundreds.
MOST_COLOURS = 32
#: The most squares a side of one is read at.
MOST_SQUARES = 256
#: A piece of fewer squares than this is a dot.
A_DOT = 4
#: How much of what is not frame the place inside it holds. The rest is what stands in the frame: a bar, a few signs.
NEARLY_ALL = 0.75
#: How large a share of the picture a place is at the least that goes from side to side of it, with its frame at two sides only.
FROM_SIDE_TO_SIDE = 0.25


def drawn_on_squares(pixels: np.ndarray, known: int = 0) -> tuple[np.ndarray, np.ndarray, int] | None:
    """A screen picture as squares: which colour each holds, the colours, and how many pixels a square is wide. None where the
    picture is not drawn so. Squares are no wider than those ``known`` from earlier pictures of it: with nothing small left in it,
    a picture alone looks as if it were drawn on larger ones."""
    if pixels.ndim != 3 or min(pixels.shape[:2]) < 2:
        return None
    packed = pixels[..., 0].astype(np.int64) << 16 | pixels[..., 1].astype(np.int64) << 8 | pixels[..., 2].astype(np.int64)
    # Where the colour changes, a square ends. The width of a square divides every such place.
    down: np.ndarray = np.flatnonzero((packed[1:] != packed[:-1]).any(axis=1)) + 1
    across: np.ndarray = np.flatnonzero((packed[:, 1:] != packed[:, :-1]).any(axis=0)) + 1
    wide = int(np.gcd.reduce([*down.tolist(), *across.tolist(), *packed.shape, known]))
    squares = packed[wide // 2::wide, wide // 2::wide]
    colours, index = np.unique(squares, return_inverse=True)
    if len(colours) > MOST_COLOURS or max(squares.shape) > MOST_SQUARES:
        return None
    return index.reshape(squares.shape).astype(np.int16), np.stack([colours >> 16, colours >> 8 & 255, colours & 255], axis=1), wide


@dataclass(frozen=True, eq=False)
class Patch:
    """One piece of one colour."""

    colour: int
    top: int
    left: int
    mask: np.ndarray

    @cached_property
    def size(self) -> int:
        return int(self.mask.sum())

    @cached_property
    def shape(self) -> tuple[int, int, bytes]:
        """Its outline, wherever it is: two patches cut to one shape have the same."""
        return (*self.mask.shape, np.packbits(self.mask).tobytes())

    @property
    def kind(self) -> tuple[int, tuple[int, int, bytes]]:
        return self.colour, self.shape

    @cached_property
    def places(self) -> tuple[np.ndarray, np.ndarray]:
        down, across = np.nonzero(self.mask)
        return down + self.top, across + self.left

    @cached_property
    def middle(self) -> tuple[int, int]:
        """A square of its own, the nearest to its middle: where a hand is put to take hold of it."""
        down, across = self.places
        far = (down - (self.top + (self.mask.shape[0] - 1) / 2)) ** 2 + (across - (self.left + (self.mask.shape[1] - 1) / 2)) ** 2
        at = int(far.argmin())
        return int(down[at]), int(across[at])

    @property
    def box(self) -> tuple[int, int, int, int]:
        """Top, left, and the first row and column past it."""
        return self.top, self.left, self.top + self.mask.shape[0], self.left + self.mask.shape[1]


def patches(picture: np.ndarray, colours: Iterable[int] | None = None) -> list[Patch]:
    """Every piece of one colour in the picture, or of ``colours`` alone. Squares that touch by a side are one piece."""
    from scipy import ndimage

    found: list[Patch] = []
    for colour in (np.unique(picture) if colours is None else colours):
        numbered, _many = ndimage.label(picture == colour)
        found += [Patch(int(colour), where[0].start, where[1].start, numbered[where] == number)
                  for number, where in enumerate(ndimage.find_objects(numbered), start=1)]
    return found


#: So many pieces of one form are tiles, not ground that something cuts through.
SEVERAL_TILES = 4


def lies_on(patch: Patch, picture: np.ndarray) -> int:
    """The colour that most of the squares right round a piece are of."""
    tall, wide = patch.mask.shape
    top, left = max(patch.top - 1, 0), max(patch.left - 1, 0)
    about = picture[top:patch.top + tall + 1, left:patch.left + wide + 1]
    own = np.zeros(about.shape, bool)
    own[patch.top - top:patch.top - top + tall, patch.left - left:patch.left - left + wide] = patch.mask
    round_it = np.zeros(about.shape, bool)
    round_it[1:] |= own[:-1]
    round_it[:-1] |= own[1:]
    round_it[:, 1:] |= own[:, :-1]
    round_it[:, :-1] |= own[:, 1:]
    colours, many = np.unique(about[round_it & ~own], return_counts=True)
    return int(colours[many.argmax()]) if len(colours) else patch.colour


def ground_colour(picture: np.ndarray) -> int:
    """The colour most of the picture is."""
    colours, many = np.unique(picture, return_counts=True)
    return int(colours[many.argmax()])


def _between_the_tiles(picture: np.ndarray, colour: int) -> int | None:
    """What shows between pieces of a colour that is cut up into several of one form, if it is one colour and hangs together: then those
    pieces are tiles laid on it, however much of the picture they are."""
    from scipy import ndimage

    pieces, many = ndimage.label(picture == colour)
    if many < SEVERAL_TILES:
        return None
    boxes = ndimage.find_objects(pieces)
    first = pieces[boxes[0]] == 1
    if any((mask := pieces[box] == number).shape != first.shape or (mask != first).any() for number, box in enumerate(boxes, 1)):
        return None
    beside = set(np.unique(picture[ndimage.binary_dilation(pieces > 0) & (pieces == 0)]).tolist())
    if len(beside) != 1:
        return None
    between = int(beside.pop())
    return between if ndimage.label(picture == between)[1] == 1 else None


def ground_of_the_place(picture: np.ndarray) -> int:
    """The colour that things stand on. That is what most of the picture is, but where a frame goes round the place: then it is what
    most of the place is. A frame lies on every side of one thing that holds most of what is not frame, nothing in there is of its
    colour, and what is in there has a wall round it or a ground that goes from side to side."""
    frame = ground_colour(picture)
    if (between := _between_the_tiles(picture, frame)) is not None:
        return between
    things = whole_things(picture, frame)
    if not things:
        return frame
    down, across = zip(*max(things, key=len), strict=True)
    top, low, left, right = min(down), max(down) + 1, min(across), max(across) + 1
    place = picture[top:low, left:right]
    if not _is_framed(picture, top, left, low, right) or 2 * place.size <= (picture != frame).sum() or (place == frame).any():
        return frame
    ground = ground_colour(place)
    edges = (place[0], place[-1], place[1:-1, 0], place[1:-1, -1])
    walled = np.unique(np.concatenate(edges), return_counts=True)[1]
    return ground if all((edge == ground).any() for edge in edges) or 2 * walled.max() > walled.sum() else frame


def _is_framed(picture: np.ndarray, top: int, left: int, low: int, right: int) -> bool:
    """Whether what lies there leaves room for a frame on every side of it, or, where it goes from side to side of the picture, above and
    below, or left and right of it."""
    up_and_down, across = top > 0 and low < picture.shape[0], left > 0 and right < picture.shape[1]
    return (up_and_down and across) or ((up_and_down or across) and (low - top) * (right - left) >= FROM_SIDE_TO_SIDE * picture.size)


def the_place(picture: np.ndarray) -> tuple[int, int, int, int]:
    """Where the place itself is, inside a frame if it has one: top, left, and the first row and column past it. A frame is one piece
    of one colour that comes to every side of the picture and has a gap in it that is cut square and holds nearly all that is not frame: a wall between two rooms has two."""
    from scipy import ndimage

    tall, wide = picture.shape
    for patch in patches(picture, set(picture[0].tolist()) & set(picture[-1].tolist())):
        if patch.box != (0, 0, tall, wide):
            continue
        numbered, many = ndimage.label(~patch.mask)
        if not many:
            continue
        sizes = np.bincount(numbered.ravel())[1:]
        where = ndimage.find_objects(numbered)[int(sizes.argmax())]
        top, left, low, right = where[0].start, where[1].start, where[0].stop, where[1].stop
        if _is_framed(picture, top, left, low, right) and not patch.mask[where].any() and sizes.max() > NEARLY_ALL * (~patch.mask).sum():
            return top, left, low, right
    return 0, 0, tall, wide


def whole_things(picture: np.ndarray, ground: int, places: tuple[tuple[int, int], tuple[int, int]] | None = None) -> list[dict[tuple[int, int], int]]:
    """What stands on the ground, each thing whole: squares of any colour that touch by a side, and of one colour that touch by a
    corner. Two things of different colours that meet at a corner alone are two, and so are two that meet alone where four of her
    ``places`` do: each fills a place of its own."""
    from scipy import ndimage

    numbered, many = ndimage.label(picture != ground)
    one = list(range(many + 1))

    def whose(number: int) -> int:
        while one[number] != number:
            number = one[number]
        return number

    joined = np.ones((max(picture.shape[0] - 1, 0), max(picture.shape[1] - 1, 0)), bool)
    if places is not None:
        (top, left), (tall, wide) = places
        joined[(top - 1) % tall::tall, (left - 1) % wide::wide] = False
    for here, there in ((np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])):
        meet = (picture[here] == picture[there]) & (picture[here] != ground) & (numbered[here] != numbered[there]) & joined
        for first, second in zip(numbered[here][meet].tolist(), numbered[there][meet].tolist(), strict=True):
            one[whose(second)] = whose(first)
    down, across = np.nonzero(numbered)
    if not len(down):
        return []
    of = np.array([whose(number) for number in one])[numbered[down, across]]
    # Those of one thing side by side, in the order in which they come in the picture, and the things in the order of their first.
    _things, first, which = np.unique(of, return_index=True, return_inverse=True)
    order = np.argsort(first[which], kind="stable")
    squares = list(zip(down[order].tolist(), across[order].tolist(), strict=True))
    colours = picture[down, across][order].tolist()
    ends: list[int] = np.append(np.nonzero(np.diff(first[which][order]))[0] + 1, len(squares)).tolist()
    return [dict(zip(squares[start:stop], colours[start:stop], strict=True)) for start, stop in zip([0, *ends], ends, strict=False)]


def colour_groups(picture: np.ndarray, apart: int = 2) -> list[tuple[int, frozenset[tuple[int, int]]]]:
    """The squares of each colour in groups: a ring of dots is one group, where each dot is no more than ``apart`` from the next."""
    from scipy import ndimage

    near: np.ndarray = np.ones((2 * apart - 1, 2 * apart - 1), bool)
    groups = []
    for colour in np.unique(picture):
        mine = picture == colour
        numbered, _many = ndimage.label(ndimage.binary_dilation(mine, near) if apart > 1 else mine, np.ones((3, 3)))
        numbered[~mine] = 0
        for number, where in enumerate(ndimage.find_objects(numbered), start=1):
            if where is not None:
                down, across = np.nonzero(numbered[where] == number)
                groups.append((int(colour), frozenset((int(y) + where[0].start, int(x) + where[1].start) for y, x in zip(down, across, strict=True))))
    return groups


@dataclass(frozen=True)
class Together:
    """Patches that went by one step, as one thing."""

    patches: tuple[Patch, ...]
    by: tuple[int, int]

    @cached_property
    def drawn(self) -> dict[tuple[int, int], int]:
        """The colour of each of its squares, by the square's place in the picture before it went."""
        return {(int(down), int(across)): patch.colour
                for patch in self.patches for down, across in zip(*patch.places, strict=True)}


@dataclass(frozen=True)
class Change:
    """What one act did to the picture."""

    went: tuple[Together, ...] = ()
    #: Pieces that stayed where they are and changed colour: before and after.
    coloured: tuple[tuple[Patch, Patch], ...] = ()
    #: Pieces that turned or were turned over where they are.
    turned: tuple[tuple[Patch, Patch], ...] = ()
    #: Squares that changed and that none of the above accounts for, with what each was and is.
    left_over: tuple[tuple[int, int, int, int], ...] = field(default=(), repr=False)

    def __bool__(self) -> bool:
        return bool(self.went or self.coloured or self.turned or self.left_over)


def _same_place(patch: Patch, picture: np.ndarray) -> bool:
    """Whether the piece stands in the other picture as it stood in this one, with nothing of its colour added to it."""
    down, across = patch.places
    return bool((picture[down, across] == patch.colour).all())


def _turns(mask: np.ndarray) -> Iterable[np.ndarray]:
    for times in range(4):
        yield np.rot90(mask, times)
        yield np.rot90(mask.T, times)


def what_changed(before: np.ndarray, after: np.ndarray, *, ground: int | None = None) -> Change:
    """What one act did, read from the picture before it and the picture after."""
    if before.shape != after.shape or (before == after).all():
        return Change()
    ground = ground_colour(before) if ground is None else ground
    old, new = patches(before), patches(after)
    stood = {(one.kind, one.top, one.left) for one in old}
    stands = {(one.kind, one.top, one.left) for one in new}
    left = [one for one in old if (one.kind, one.top, one.left) not in stands and one.colour != ground]
    came = [one for one in new if (one.kind, one.top, one.left) not in stood and one.colour != ground]
    coloured = _changed_about(left, came)
    # What had something of its colour added to it, or taken from it, where it is: it went nowhere, though another like it goes from sight.
    more, less = [one for one in left if _same_place(one, after)], [one for one in came if _same_place(one, before)]
    went, left, came = _what_went([one for one in left if one not in more], [one for one in came if one not in less], Counter(one.kind for one in old),
                                  {(one.kind, one.top, one.left): one for one in old if (one.kind, one.top, one.left) in stands})
    under = [thing for thing in went if _was_covered(thing, went)]
    went = [thing for thing in went if thing not in under]
    left = [*left, *more, *(patch for thing in under for patch in thing.patches)]
    came = [*came, *less, *(there for thing in under for patch in thing.patches for there in new
                            if (there.kind, there.top, there.left) == (patch.kind, patch.top + thing.by[0], patch.left + thing.by[1]))]
    for one in list(left):
        there = next((two for two in came if two.shape == one.shape and (two.top, two.left) == (one.top, one.left)), None)
        if there is not None:
            coloured.append((one, there))
            left.remove(one)
            came.remove(there)
    turned = []
    for one in list(left):
        shapes = {(*mask.shape, np.packbits(mask).tobytes()) for mask in _turns(one.mask)}
        middle = (one.box[0] + one.box[2], one.box[1] + one.box[3])
        near = sorted((abs(two.box[0] + two.box[2] - middle[0]) + abs(two.box[1] + two.box[3] - middle[1]), at)
                      for at, two in enumerate(came) if two.colour == one.colour and two.shape in shapes)
        if near and near[0][0] <= 2 * max(one.mask.shape):
            turned.append((one, came.pop(near[0][1])))
            left.remove(one)
    for one in list(left):
        # Something else in the same place, of another colour and cut otherwise: a lamp that is lit has rays.
        there = max((two for two in came if two.colour != one.colour), key=lambda two: _shared(one, two), default=None)
        if there is not None and 2 * _shared(one, there) > max(one.size, there.size):
            coloured.append((one, there))
            left.remove(one)
            came.remove(there)
    return Change(tuple(went), tuple(coloured), tuple(turned), _left_over(before, after, went, coloured, turned))


def _was_covered(thing: Together, went: Sequence[Together]) -> bool:
    """Whether something else came to lie all over it, going another way, and it would have gone further than it is long: it lies under
    that, and what shows elsewhere is another like it. So it is with what shows again where something else lay."""
    rows, columns = zip(*thing.drawn, strict=True)
    if max(map(abs, thing.by)) <= max(max(rows) - min(rows), max(columns) - min(columns)) + 1:
        return False
    way = tuple(np.sign(thing.by))
    to = {(down + thing.by[0], across + thing.by[1]) for down, across in thing.drawn}
    return any(tuple(np.sign(other.by)) != way and (to <= other.drawn.keys() or thing.drawn.keys() <= {
        (down + other.by[0], across + other.by[1]) for down, across in other.drawn}) for other in went if other is not thing)


def _shared(one: Patch, two: Patch) -> int:
    """How many squares two pieces both lie on."""
    top, left = max(one.top, two.top), max(one.left, two.left)
    low = min(one.top + one.mask.shape[0], two.top + two.mask.shape[0])
    right = min(one.left + one.mask.shape[1], two.left + two.mask.shape[1])
    if low <= top or right <= left:
        return 0
    return int((one.mask[top - one.top:low - one.top, left - one.left:right - one.left]
                & two.mask[top - two.top:low - two.top, left - two.left:right - two.left]).sum())


def _changed_about(left: list[Patch], came: list[Patch]) -> list[tuple[Patch, Patch]]:
    """Pieces cut alike that changed colours with one another where they are, as a mark does that goes from one of them to
    another. They are taken out of both lists: nothing of them went anywhere."""
    there = {(two.shape, two.top, two.left): two for two in came}
    pairs = [(one, two) for one in left if (two := there.get((one.shape, one.top, one.left))) is not None]
    ways = {(one.shape, one.colour, two.colour) for one, two in pairs}
    about = [(one, two) for one, two in pairs if (one.shape, two.colour, one.colour) in ways]
    for one, two in about:
        left.remove(one)
        came.remove(two)
    return about


def _what_went(left: list[Patch], came: list[Patch], many: Counter[tuple[Any, ...]], both: dict[tuple[Any, ...], Patch]) -> tuple[list[Together], list[Patch], list[Patch]]:
    """The patches that are in both pictures at another place, put together by the step they went. The step that accounts for the
    most of the picture is taken first, and of two that account for as much, the shorter. ``both`` are those that show in both at the
    one place: in a thing that has like parts a step apart, one part stands where another stood."""
    went: list[Together] = []
    while True:
        worth: dict[tuple[int, int], int] = defaultdict(int)
        by_kind: dict[tuple[Any, ...], list[Patch]] = defaultdict(list)
        for two in came:
            by_kind[two.kind].append(two)
        for one in left:
            for two in by_kind.get(one.kind, ()):
                worth[two.top - one.top, two.left - one.left] += one.size
        if not worth:
            return went, left, came
        by = max(worth, key=lambda step: (worth[step], -abs(step[0]) - abs(step[1]), step))
        moved = []
        for one in list(left):
            there = next((two for two in by_kind.get(one.kind, ()) if (two.top - one.top, two.left - one.left) == by), None)
            if there is not None:
                moved.append(one)
                left.remove(one)
                came.remove(there)
        groups = _touching(moved)
        for group in groups:
            for row, end in _in_each_others_place(left, came, by, both):
                if any(_beside(one, two) for one in row for two in group):
                    group += row
                    left.remove(row[0])
                    came.remove(end)
        stayed = many - Counter(one.kind for group in groups for one in group)
        went += [Together(tuple(part), by) for group in groups for part in _without_loose_ends(group, stayed)]


def _in_each_others_place(left: list[Patch], came: list[Patch], by: tuple[int, int], both: dict[tuple[Any, ...], Patch]) -> list[tuple[list[Patch], Patch]]:
    """Rows of like pieces that went by a step, each to where the next one stood: from one that is no longer where it was to one
    that has come, with those between that show in both pictures."""
    ends, rows = {(two.kind, two.top, two.left): two for two in came}, []
    for one in left:
        row = [one]
        while (there := both.get((one.kind, row[-1].top + by[0], row[-1].left + by[1]))) is not None:
            row.append(there)
        end = ends.get((one.kind, row[-1].top + by[0], row[-1].left + by[1]))
        if len(row) > 1 and end is not None:
            rows.append((row, end))
    return rows


def _touching(moved: Sequence[Patch]) -> list[list[Patch]]:
    """Patches that went by the same step, parted into those that touch: two boxes pushed at once are two things."""
    groups: list[list[Patch]] = []
    for one in moved:
        near = [group for group in groups if any(_beside(one, two) for two in group)]
        for group in near:
            groups.remove(group)
        groups.append([one, *(two for group in near for two in group)])
    return groups


def _without_loose_ends(group: list[Patch], stayed: Counter[tuple[Any, ...]]) -> list[list[Patch]]:
    """A dot that touches a thing from outside went the same way by chance, as the dots of a line do that is drawn anew. A dot
    with the thing all round it is a part of it, and so is one where all there were of its kind went by that step."""
    squares = {(int(down), int(across)) for patch in group for down, across in zip(*patch.places, strict=True)}
    loose = []
    for patch in group:
        if patch.size < A_DOT < len(squares) and stayed[patch.kind] and not all(
                (down + y, across + x) in squares for down, across in zip(*patch.places, strict=True) for y, x in ((-1, 0), (1, 0), (0, -1), (0, 1))):
            loose.append(patch)
    if len(loose) == len(group):
        return [group]
    return [[patch for patch in group if patch not in loose], *([patch] for patch in loose)]


def _beside(one: Patch, two: Patch) -> bool:
    if one.top > two.box[2] or two.top > one.box[2] or one.left > two.box[3] or two.left > one.box[3]:
        return False
    down, across = one.places
    other_down, other_across = two.places
    return bool((np.maximum(abs(down[:, None] - other_down), abs(across[:, None] - other_across)) <= 1).any())


def _left_over(before: np.ndarray, after: np.ndarray, went: Sequence[Together], coloured: Sequence[tuple[Patch, Patch]],
               turned: Sequence[tuple[Patch, Patch]]) -> tuple[tuple[int, int, int, int], ...]:
    """The squares that changed and are neither where something went from, nor where it went to, nor under what changed in place."""
    told = np.zeros(before.shape, bool)
    for thing in went:
        for patch in thing.patches:
            down, across = patch.places
            told[down, across] = True
            told[down + thing.by[0], across + thing.by[1]] = True
    for one, two in (*coloured, *turned):
        told[one.places] = True
        told[two.places] = True
    return tuple((int(down), int(across), int(before[down, across]), int(after[down, across]))
                 for down, across in zip(*np.nonzero((before != after) & ~told), strict=True))
