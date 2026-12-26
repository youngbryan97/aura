"""Two colours that are never seen the one without the other, always set in one another the same way, are one thing to the eye.

A tile with a dot on it is one tile. Where every dot has the tile round it and no tile is without its dot, the dot says nothing that
the tile does not, and whoever looks at pieces of one colour is spared half of them. As soon as the one is seen without the other,
or otherwise than it was, they are two again: what lit up, turned round or went away was news.

A pattern that a floor is laid with is the same many times over. Where something lies on it, what shows round that is still of it.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from core.perception.a_picture_that_waits import (
    Change,
    Patch,
    ground_colour,
    ground_of_the_place,
    patches,
    what_changed,
    whole_things,
)

__all__ = ["AsWholes", "DrawnTogether", "LaidAllOver", "Tile"]

#: The most squares there are on any side between a dot and the edge of what it is on.
FAR = 8
#: At how many of the pieces with least round them something may lie over what is round them.
LEAST_OF = 3
#: How many tiles side by side are a pattern, how many patterns one place has, and how many are looked at of one size.
LAID, MOST_PATTERNS, SEVERAL = 9, 4, 6
#: How many tiles it reaches both ways at the least.
BOTH_WAYS = 3
#: The most of the picture that a thing covers which is taken whole, and what the first look of several colours is numbered.
A_WHOLE, FIRST_LOOK = 0.0625, 100
#: How wide a rim round a board of tiles may be, and how many squares a side of the least that is looked at for tiles.
RIM, A_DOT = 2, 4
#: The least a tile is wide. The half of a small figure is often like its other half, and two squares of it tell nothing.
TILE = 3
#: How many changes fewer one way of looking has to have told of before she goes over to it, and in how many acts.
FEWER, IN_ACTS = 3, 2
#: How many of each figure there are where they are taken whole before she has done anything.
OVER_AND_OVER = 2
#: The least and the most that a place is wide which small things are laid in one by one, and how many things there are then at least.
NARROWEST, WIDEST, A_BOARD = 4, 16, 4
#: How much of the height or the width of its place a thing takes up at the least to stand for it.
STANDS_FOR_IT = 0.5
#: How many pictures looked at whole are kept.
KEPT = 400
#: How much more a larger tile has to account for than a smaller one.
SMALLER = 1.25


@dataclass(frozen=True)
class Setting:
    """How one colour is set in another: how the dot is cut, how much lies round it, and which of that is of the other colour."""

    dot: tuple[Any, ...]
    margins: tuple[int, int, int, int]
    round_it: bytes


@dataclass
class DrawnTogether:
    """Which colours are drawn together in one world."""

    #: By the colour of the dot: the colour it is set in, and how.
    into: dict[int, tuple[int, Setting]] = field(default_factory=dict)
    #: The colours there have been, and those that have stood otherwise.
    met: set[int] = field(default_factory=set)
    apart: set[int] = field(default_factory=set)

    def begins(self, picture: np.ndarray) -> None:
        """A stage begins: colours not met before may be drawn together."""
        new = {int(colour) for colour in np.unique(picture)} - self.met
        self.met |= new
        ground = ground_of_the_place(picture)
        for dot in sorted(new - self.apart - {ground}, key=lambda colour: (int((picture == colour).sum()), colour)):
            if (found := _set_in(picture, dot)) is not None and found[0] in new - self.apart - {ground} and found[0] not in self.into:
                self.into[dot] = found

    def holds(self, picture: np.ndarray) -> bool:
        """Whether everything is still drawn as it was. What is not is taken apart, for good."""
        otherwise = {dot for dot, (ground, how) in self.into.items() if not _all_set(picture, dot, ground, how)}
        for dot in otherwise:
            del self.into[dot]
        self.apart |= otherwise
        self.met |= {int(colour) for colour in np.unique(picture)}
        return not otherwise

    def as_one(self, picture: np.ndarray) -> np.ndarray:
        """The picture with every dot in the colour of what it is on."""
        if not self.into:
            return picture
        picture = picture.copy()
        for dot, (ground, _how) in self.into.items():
            picture[picture == dot] = ground
        return picture


def _set_in(picture: np.ndarray, dot: int) -> tuple[int, Setting] | None:
    """The colour that lies round every piece of this one, and how, where it is never without."""
    pieces = patches(picture, [dot])
    if len({one.shape for one in pieces}) != 1:
        return None
    first = pieces[0]
    ground = _colour_round(picture, first)
    if ground is None:
        return None
    for margins in _margins(picture, pieces, ground):
        how = _setting(picture, first, ground, margins)
        if how is not None and _all_set(picture, dot, ground, how):
            return ground, how
    return None


def _colour_round(picture: np.ndarray, piece: Patch) -> int | None:
    """The one colour that every square beside a piece is of. None where there are several, or it lies at the edge."""
    from scipy import ndimage

    top, left, low, right = piece.top - 1, piece.left - 1, piece.top + piece.mask.shape[0] + 1, piece.left + piece.mask.shape[1] + 1
    if top < 0 or left < 0 or low > picture.shape[0] or right > picture.shape[1]:
        return None
    own = np.pad(piece.mask, 1)
    beside = np.unique(picture[top:low, left:right][ndimage.binary_dilation(own) & ~own])
    return int(beside[0]) if len(beside) == 1 else None


def _margins(picture: np.ndarray, pieces: list[Patch], ground: int) -> list[tuple[int, int, int, int]]:
    """How far what the pieces are set in may reach on every side: as far as it does round the one that has least of it there. Where
    one thing goes over into the next that is seen at the last of them, and where something lies over a few, at the others."""
    of_it, runs = picture == ground, []
    for one in pieces:
        top, left, low, right = one.top, one.left, one.top + one.mask.shape[0], one.left + one.mask.shape[1]
        sides = (of_it[max(top - FAR, 0):top, left:right][::-1], of_it[top:low, max(left - FAR, 0):left].T[::-1], of_it[low:low + FAR, left:right],
                 of_it[top:low, right:right + FAR].T)
        runs.append([int(np.logical_and.accumulate(side.all(axis=1)).sum()) for side in sides])
    by_side = [np.unique(side, return_counts=True) for side in np.array(runs).T]
    ranked = [[int(values[min(rank, len(values) - 1)]) for values, _often in by_side] for rank in range(LEAST_OF)]
    ranked.append([int(values[often.argmax()]) for values, often in by_side])
    return list(dict.fromkeys((up, before, below, after) for up, before, below, after in ranked))


def _setting(picture: np.ndarray, piece: Patch, ground: int, margins: tuple[int, int, int, int]) -> Setting | None:
    """How the piece is set in the other colour as far as the margins go. Past the edge of the picture there is nothing."""
    up, before, down, after = margins
    top, left = piece.top - up + FAR + 1, piece.left - before + FAR + 1
    round_it = np.pad(picture == ground, FAR + 1)[top:top + up + piece.mask.shape[0] + down, left:left + before + piece.mask.shape[1] + after]
    return Setting(piece.shape, margins, np.packbits(round_it).tobytes())


def _all_set(picture: np.ndarray, dot: int, ground: int, how: Setting) -> bool:
    """Whether every dot has the same round it, each its own, and none of the other colour lies elsewhere."""
    pieces = patches(picture, [dot])
    if any(one.shape != how.dot for one in pieces):
        return False
    up, before, down, after = how.margins
    tall, wide, _packed = how.dot
    shape = up + tall + down, before + wide + after
    round_it: np.ndarray = np.unpackbits(np.frombuffer(how.round_it, np.uint8), count=shape[0] * shape[1]).reshape(shape).astype(bool)
    left = np.pad(picture == ground, ((up, down + tall), (before, after + wide)))
    for one in pieces:
        window = left[one.top:one.top + shape[0], one.left:one.left + shape[1]]
        if not window[round_it].all():
            return False
        window[round_it] = False
    return not left.any()


@dataclass(frozen=True)
class Tile:
    """A small pattern that is laid side by side: its side, where the first one begins, its colours, and the one most of it is."""

    side: int
    at: tuple[int, int]
    colours: tuple[int, ...]
    most: int

    @classmethod
    def of(cls, drawn: np.ndarray, at: tuple[int, int]) -> Tile:
        return cls(len(drawn), at, tuple(drawn.ravel().tolist()), ground_colour(drawn))

    def lies(self, picture: np.ndarray) -> np.ndarray:
        """Which squares of the picture are as they would be if it lay all over."""
        drawn: np.ndarray = np.array(self.colours).reshape(self.side, self.side)
        there: list[np.ndarray] = [(np.arange(size) - first) % self.side for size, first in zip(picture.shape, self.at, strict=True)]
        lies: np.ndarray = drawn[np.ix_(*there)]
        return lies

    def whole(self, picture: np.ndarray) -> np.ndarray:
        """Which of the tiles lie there with nothing on them."""
        there: np.ndarray = np.asarray(self.cells(picture == self.lies(picture)).all(axis=(2, 3)))
        return there

    def cells(self, squares: np.ndarray) -> np.ndarray:
        """The squares cut up into tiles as this one is laid: rows and columns of tiles, and the squares of each."""
        down, across = ((size - first) // self.side for size, first in zip(squares.shape, self.at, strict=True))
        cut = squares[self.at[0]:self.at[0] + down * self.side, self.at[1]:self.at[1] + across * self.side]
        return cut.reshape(down, self.side, across, self.side).swapaxes(1, 2)


@dataclass
class LaidAllOver:
    """The patterns that a floor or a wall is laid with, in one world. Where a tile lacks its dot that is news, and it is no
    pattern any more."""

    tiles: list[Tile] = field(default_factory=list)
    apart: set[Tile] = field(default_factory=set)
    #: Where a tile may be one to press: the patterns that are left as they are drawn until a press on one has done nothing.
    perhaps: list[Tile] = field(default_factory=list)

    def begins(self, picture: np.ndarray, to_press: bool = False, known: Collection[Tile] = ()) -> None:
        """A stage begins: what is laid all over it. ``known`` are patterns that were so on an earlier stage. A few tiles of one are enough
        to know it again, where a new one takes many. ``to_press`` says that a new one may be tiles to press, and is left as it is drawn."""
        laid: list[Tile] = []
        left: np.ndarray = picture.astype(int)
        for tile in known:
            again = max((replace(tile, at=(down, across)) for down in range(tile.side) for across in range(tile.side)),
                        key=lambda one: int(one.whole(left).sum()))
            if again not in laid and again.whole(left).sum() >= BOTH_WAYS:
                laid.append(again)
                left = np.where(self._of(again, left), -2 - MOST_PATTERNS - len(laid), left)
        self._begins(left)
        self.perhaps = self.tiles if to_press else []
        self.tiles = laid if to_press else laid + self.tiles

    def did_nothing(self, at: tuple[int, int], before: np.ndarray, after: np.ndarray) -> Tile | None:
        """The pattern this square is of, if there is one and a press there has changed nothing of it. It is one to her from now on."""
        for tile in self.perhaps:
            of_it = self._of(tile, before)
            if of_it[at] and not (of_it & (before != after)).any():
                self.perhaps.remove(tile)
                self.tiles.append(tile)
                return tile
        return None

    def kept_her_out(self, squares: Collection[tuple[int, int]], picture: np.ndarray) -> bool:
        """She was stopped where she would have come onto these squares. What of a pattern lies on them in another colour than the most of
        it is no mark on a floor then: it stands there."""
        stood = {tile for tile in self.tiles if (of_it := self._of(tile, picture)) is not None
                 and any(of_it[place] and picture[place] != tile.most for place in squares)}
        self.tiles = [tile for tile in self.tiles if tile not in stood]
        self.apart |= stood
        return bool(stood)

    def _begins(self, picture: np.ndarray) -> None:
        left: np.ndarray = picture.astype(int)
        self.tiles = []
        while len(self.tiles) < MOST_PATTERNS and (tile := _laid_most(left, self.apart)) is not None:
            self.tiles.append(tile)
            left = np.where(self._of(tile, left), -2 - len(self.tiles), left)

    def holds(self, picture: np.ndarray) -> bool:
        """Whether no tile that lies among others like it has lost what sets it off."""
        bare = set()
        for tile in self.tiles:
            as_laid = tile.lies(picture)
            whole = np.asarray(tile.cells(picture == as_laid).all(axis=(2, 3)))
            plain = np.asarray(tile.cells(picture == tile.most).all(axis=(2, 3)))
            if (plain & _amid(_side_by_side(whole))).any():
                bare.add(tile)
        self.tiles = [tile for tile in self.tiles if tile not in bare]
        self.apart |= bare
        return not bare

    def as_one(self, picture: np.ndarray) -> np.ndarray:
        """The picture with every such floor in one colour."""
        out = picture
        for tile in self.tiles:
            out = np.where(self._of(tile, picture), tile.most, out)
        return out

    @staticmethod
    def _of(tile: Tile, picture: np.ndarray) -> np.ndarray:
        """The squares that are of the pattern: whole tiles, and of the tiles beside those what shows of them round what lies there. Where
        a wall is laid with gaps that the floor shows through, the floor that goes on beside it is not of it."""
        from scipy import ndimage

        fits = picture == tile.lies(picture)
        whole = np.zeros(picture.shape, bool)
        tile.cells(whole)[...] = np.asarray(tile.cells(fits).all(axis=(2, 3)))[:, :, None, None]
        near = ndimage.binary_dilation(whole, np.ones((3, 3), bool), iterations=tile.side)
        of_it: np.ndarray = ndimage.binary_propagation(whole, mask=fits & near)
        loose = of_it & ~whole & (picture != tile.most)
        for colour in np.unique(picture[loose]):
            numbered, _many = ndimage.label(picture == colour)
            goes_on = np.unique(numbered[(numbered > 0) & ~fits])
            of_it &= ~(loose & np.isin(numbered, goes_on))
        # So is what shows of it inside a thing that stands on it, a ring, where all of that lies as the pattern does.
        numbered, _many = ndimage.label(np.isin(picture, tile.colours))
        shut_in: np.ndarray = (numbered > 0) & near & ~np.isin(numbered, np.unique(numbered[(numbered > 0) & ~fits]))
        return of_it | shut_in


def _side_by_side(whole: np.ndarray) -> np.ndarray:
    """The tiles that hang together and reach both ways: a floor does, and a wall that goes round it. An edge or a row does not."""
    from scipy import ndimage

    numbered, many = ndimage.label(whole)
    out: np.ndarray = np.zeros(whole.shape, bool)
    for number, where in enumerate(ndimage.find_objects(numbered, many), start=1):
        own = numbered[where] == number
        if own.sum() >= LAID and min(own.shape) >= BOTH_WAYS:
            out[where] |= own
    return out


def _amid(laid: np.ndarray) -> np.ndarray:
    """Which tiles have two of these at their sides."""
    round_it = np.pad(laid, 1).astype(int)
    amid: np.ndarray = round_it[:-2, 1:-1] + round_it[2:, 1:-1] + round_it[1:-1, :-2] + round_it[1:-1, 2:] >= 2
    return amid


def _is_ways_between_walls(tile: Tile, picture: np.ndarray, laid: np.ndarray) -> bool:
    """Whether what looks like a striped floor is ways that run beside each other, with walls between them: bands, and the band of
    either colour goes on past the pattern."""
    from scipy import ndimage

    drawn = np.array(tile.colours).reshape(tile.side, tile.side)
    if (drawn != drawn[:1]).any() and (drawn != drawn[:, :1]).any():
        return False
    under: np.ndarray = np.zeros(picture.shape, bool)
    tile.cells(under)[...] = laid[:, :, None, None]
    other = picture != tile.lies(picture)
    for colour in set(tile.colours):
        numbered, _many = ndimage.label(picture == colour)
        inside = np.unique(numbered[under & (numbered > 0)])
        if not (np.isin(numbered, inside) & other).any():
            return False
    return True


def _laid_most(picture: np.ndarray, apart: set[Tile]) -> Tile | None:
    """The pattern that the most of the picture is laid with, by the smallest tile that will do."""
    best, most = None, 0
    for side in range(2, FAR + 1):
        rows, columns = picture.shape[0] - side + 1, picture.shape[1] - side + 1
        if min(rows, columns) < side:
            break
        windows = np.lib.stride_tricks.sliding_window_view(picture, (side, side))
        mixed = (windows.max(axis=(2, 3)) != windows.min(axis=(2, 3))) & (windows.min(axis=(2, 3)) >= 0)
        if mixed.sum() < LAID:
            continue
        weights = np.random.default_rng(side).integers(1, 2 ** 40, (side, side))
        code = (windows * weights).sum(axis=(2, 3)) * side * side + (np.arange(rows) % side)[:, None] * side + np.arange(columns) % side
        kinds, first, often = np.unique(code[mixed], return_index=True, return_counts=True)
        places = np.argwhere(mixed)
        for kind in np.argsort(-often, kind="stable")[:SEVERAL]:
            if often[kind] < LAID or often[kind] * side * side <= most * SMALLER:
                break
            down, across = places[first[kind]].tolist()
            tile = Tile.of(windows[down, across], (down % side, across % side))
            whole = np.asarray(tile.cells(picture == tile.lies(picture)).all(axis=(2, 3)))
            beside = _side_by_side(whole)
            laid = int(beside.sum())
            if laid >= LAID and laid * side * side > most * SMALLER and tile not in apart and not _is_ways_between_walls(tile, picture, beside):
                best, most = tile, laid * side * side
    return best


@dataclass
class AsWholes:
    """Small things of several colours, each taken whole: its look is what it is, and another look is another thing in its place.

    A tile that is dark with one mark and lit with another is so many pieces of one colour, and a press that lights it changes them
    all. Looked at whole one thing has changed. Which way of looking tells what her acts do in fewer changes is counted, and that is
    the one she goes by."""

    looks: dict[tuple[Any, ...], int] = field(default_factory=dict)
    #: Whether anything in this world is of several colours.
    several: bool = False
    #: Whether she looks at things so, how many changes fewer it has told of, and in how many acts it was fewer.
    on: bool = False
    fewer: int = 0
    acts: int = 0
    #: How the places lie that small things have been laid in: how wide one is, and where the first begins.
    places: list[tuple[int, int, int]] = field(default_factory=list)
    #: What pictures she has looked at so already looked like.
    _known: dict[tuple[Any, ...], np.ndarray] = field(default_factory=dict)

    def begins(self, picture: np.ndarray, ground: int) -> None:
        """Before anything has been done: where the same few figures of several colours are there over and over, each is one thing."""
        whole = self.seen(picture, ground)
        there = Counter(code for code in map(int, np.unique(whole[whole >= FIRST_LOOK])) for _one in patches(whole, (code,)))
        several = {code for look, code in self.looks.items() if len(set(np.frombuffer(look[1], np.int16).tolist()) - {ground}) > 1}
        figures = [many for code, many in there.items() if code in several]
        self.on = self.on or (sum(figures) >= A_BOARD and sum(figures) >= OVER_AND_OVER * len(figures))

    def seen(self, picture: np.ndarray, ground: int, counts: np.ndarray | None = None) -> np.ndarray:
        """The picture as ``_look`` has it. She goes back over what has come to her many times."""
        same = picture.shape, picture.tobytes(), ground, None if counts is None else counts.tobytes(), self.several, len(self.places)
        if same not in self._known:
            looked = self._look(picture, ground, counts)
            if len(self._known) >= KEPT:
                self._known.pop(next(iter(self._known)))
            # What the look itself has brought to light holds from the next one on.
            self._known[(*same[:4], self.several, len(self.places))] = looked
            return looked
        return self._known[same]

    def _look(self, picture: np.ndarray, ground: int, counts: np.ndarray | None) -> np.ndarray:
        """The picture with every small thing in the one colour that stands for its look, over the whole of its place: a lamp may be
        cut otherwise when it is lit. One that is full and of one colour looks as it did. Tiles that lie against each other are
        taken each for itself. Where nothing is of several colours, how things are cut is what there is to go by."""
        out: np.ndarray = picture.astype(np.int16)
        as_drawn = picture
        if counts is not None and counts.shape == picture.shape:
            # A bar that counts looks otherwise at every act, and is no other thing for that.
            picture = np.where(counts, ground, picture)
        coded: list[tuple[tuple[slice, slice], np.ndarray, np.ndarray]] = []
        small: np.ndarray = np.full(picture.shape, ground, picture.dtype)
        # What goes round the whole place is not part of a thing that touches it, and what lies in it alone is no thing of the place.
        by_the_ground = _next_to(picture == ground)
        picture = np.where(_round_it_all(picture), ground, picture)
        # Nor is a wall, or anything else of one colour that is longer than such a thing can be, with the marks it is drawn with.
        picture = np.where(_walls(picture, ground), ground, picture)
        for thing in whole_things(picture, ground):
            down, across = zip(*thing, strict=True)
            if not by_the_ground[down, across].any():
                continue
            top, left = min(down), min(across)
            # What has other things in it goes round them, and is neither a tile nor a board of tiles.
            inside = picture[top:max(down) + 1, left:max(across) + 1] != ground
            if np.count_nonzero(inside) > len(thing):
                continue
            box = np.s_[top:max(down) + 1, left:max(across) + 1]
            shows = picture[box]
            small[down, across] = picture[down, across]
            side, rim = _cut_up(shows) if shows.size > A_DOT * A_DOT else (0, 0)
            if side:
                for row in range(top + rim, box[0].stop - rim, side):
                    for column in range(left + rim, box[1].stop - rim, side):
                        cell = picture[row:row + side, column:column + side]
                        if cell.min() != cell.max():
                            coded.append((np.s_[row:row + side, column:column + side], cell, np.ones(cell.shape, bool)))
            elif shows.size <= A_WHOLE * picture.size and (len(thing) < shows.size or shows.min() != shows.max()):
                own = np.zeros(picture.shape, bool)
                own[down, across] = True
                coded.append((box, np.where(own[box], shows, ground), own[box] | (out[box] == ground)))
        self.several |= any(np.unique(look[look != ground]).size > 1 for _box, look, _here in coded)
        if self.several:
            for box, look, here in self._place_by_place(small, ground, coded) or coded:
                out[box][here] = self._code(look)
        if counts is not None and counts.shape == picture.shape:
            out[counts] = as_drawn[counts]
        return out

    def _place_by_place(self, small: np.ndarray, ground: int, coded: list[tuple[tuple[slice, slice], np.ndarray, np.ndarray]]
                        ) -> list[tuple[tuple[slice, slice], np.ndarray, np.ndarray]] | None:
        """The small things as they are laid in places of one size side by side, each place whole: whether two that lie beside each other
        touch says nothing then. None where to say it so takes no less than to say it thing by thing."""
        if len(coded) < 2:
            return None
        as_things = _takes([look for _box, look, _here in coded])
        found = next((places for places in self.places if _takes(_laid(small, ground, places)) < as_things), None)
        if found is None:
            sides = [{side.start for box, _look, _here in coded for side in (box[axis],)} for axis in (0, 1)]
            ways = [(wide, down, across) for wide in range(NARROWEST, WIDEST + 1) for down in {start % wide for start in sides[0]} for across in {start % wide for start in sides[1]}]
            takes, found = min(((_takes(_laid(small, ground, places)), places) for places in ways), default=(as_things, None))
            if found is None or takes >= as_things:
                return None
            self.places.append(found)
        wide, first, second = found
        out: list[tuple[tuple[slice, slice], np.ndarray, np.ndarray]] = []
        for row in range(first - wide if first else 0, small.shape[0], wide):
            for column in range(second - wide if second else 0, small.shape[1], wide):
                place = np.s_[max(row, 0):row + wide, max(column, 0):column + wide]
                cell = small[place]
                if cell.min() == cell.max():
                    continue
                lines = [np.flatnonzero((cell != ground).any(axis=axis)) for axis in (1, 0)]
                there = slice(int(lines[0][0]), int(lines[0][-1]) + 1), slice(int(lines[1][0]), int(lines[1][-1]) + 1)
                if max(cell[there].shape) < STANDS_FOR_IT * wide:
                    # A dot in it is only that.
                    out.append(((slice(place[0].start + there[0].start, place[0].start + there[0].stop),
                                 slice(place[1].start + there[1].start, place[1].start + there[1].stop)), cell[there], cell[there] != ground))
                else:
                    out.append((place, cell, np.ones(cell.shape, bool)))
        return out

    def _code(self, look: np.ndarray) -> int:
        return self.looks.setdefault((look.shape, look.astype(np.int16).tobytes()), FIRST_LOOK + len(self.looks))

    def told_by(self, before: np.ndarray, after: np.ndarray, ground: int, counts: np.ndarray | None) -> bool:
        """What an act did, told in both ways. Whether she should look the other way from now on."""
        if before.shape != after.shape or (before == after).all():
            return False
        apart = _changes(what_changed(before, after, ground=ground), counts)
        whole = _changes(what_changed(self.seen(before, ground, counts), self.seen(after, ground, counts), ground=ground), counts)
        better = apart - whole
        self.fewer += better
        self.acts += better > 0 if not self.on else better < 0
        if (self.fewer if not self.on else -self.fewer) >= FEWER and self.acts >= IN_ACTS:
            self.on, self.acts, self.fewer = not self.on, 0, 0
            return True
        return False


def _laid(small: np.ndarray, ground: int, places: tuple[int, int, int]) -> list[np.ndarray]:
    """What lies in each place that anything lies in."""
    wide, down, across = places
    before = (wide - down) % wide, (wide - across) % wide
    after = [-(size + first) % wide for size, first in zip(small.shape, before, strict=True)]
    laid = np.pad(small, ((before[0], after[0]), (before[1], after[1])), constant_values=ground)
    cells = laid.reshape(laid.shape[0] // wide, wide, laid.shape[1] // wide, wide).swapaxes(1, 2).reshape(-1, wide, wide)
    return list(cells[(cells != ground).any(axis=(1, 2))])


def _takes(looks: list[np.ndarray]) -> float:
    """What it takes to say so many looks: each of them once, and which of them it is every time (Rissanen, the shortest description)."""
    sorts = {(look.shape, look.tobytes()): look.size for look in looks}
    return sum(sorts.values()) + len(looks) * float(np.log2(max(len(sorts), 2))) if len(looks) >= A_BOARD else float("inf")


def _next_to(here: np.ndarray) -> np.ndarray:
    """The squares that have one of these beside them."""
    beside: np.ndarray = np.zeros(here.shape, bool)
    beside[1:] |= here[:-1]
    beside[:-1] |= here[1:]
    beside[:, 1:] |= here[:, :-1]
    beside[:, :-1] |= here[:, 1:]
    return beside


def _round_it_all(picture: np.ndarray) -> np.ndarray:
    """Where one piece of one colour comes to every side of the picture: a frame, or the ground itself."""
    tall, wide = picture.shape
    round_it: np.ndarray = np.zeros(picture.shape, bool)
    for patch in patches(picture, set(picture[0].tolist()) & set(picture[-1].tolist())):
        if patch.box == (0, 0, tall, wide):
            round_it[patch.places] = True
    return round_it


def _walls(picture: np.ndarray, ground: int) -> np.ndarray:
    """Where something of one colour is longer than a thing taken whole can be, and where a mark lies that has more of that about it than
    of anything else."""
    there = [patch for patch in patches(picture) if patch.colour != ground]
    long: np.ndarray = np.zeros(picture.shape, bool)
    for patch in there:
        if max(patch.mask.shape) > A_WHOLE ** 0.5 * max(picture.shape):
            long[patch.places] = True
    out = long.copy()
    if not long.any():
        return out
    for patch in there:
        if not long[patch.middle]:
            top, left = max(patch.top - 1, 0), max(patch.left - 1, 0)
            where = np.s_[top:patch.top + patch.mask.shape[0] + 1, left:patch.left + patch.mask.shape[1] + 1]
            own = np.zeros(picture.shape, bool)
            own[patch.places] = True
            beside = _next_to(own[where]) & ~own[where]
            if 2 * np.count_nonzero(long[where] & beside) > np.count_nonzero(beside):
                out[patch.places] = True
    return out


def _cut_up(shows: np.ndarray) -> tuple[int, int]:
    """How wide the tiles are that something is made up of, and the rim round them. 0 where it is one thing: where it takes less to
    say what is there square by square than by a few tiles and which of them lies where (Rissanen, the shortest description)."""
    best, least = (0, 0), float(shows.size)
    for rim in range(RIM + 1):
        inside = shows[rim:shows.shape[0] - rim, rim:shows.shape[1] - rim]
        if min(inside.shape) < 4:
            break
        for side in range(TILE, min(inside.shape) + 1):
            if inside.shape[0] % side or inside.shape[1] % side or inside.size == side * side:
                continue
            tiles = inside.reshape(inside.shape[0] // side, side, inside.shape[1] // side, side).swapaxes(1, 2).reshape(-1, side * side)
            looks = len(np.unique(tiles, axis=0))
            takes = shows.size - inside.size + looks * side * side + len(tiles) * np.log2(max(looks, 2))
            if takes < least:
                best, least = (side, rim), takes
    return best


def _changes(change: Change, counts: np.ndarray | None) -> int:
    """How many things it takes to say what changed."""
    rest = {(was, now) for down, across, was, now in change.left_over if counts is None or not counts[down, across]}
    return len(change.went) + len(change.coloured) + len(change.turned) + len(rest)
