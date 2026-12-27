"""What a thing looks like in a world that waits for her, and the rules she has found for what each kind of thing does."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from core.agency.how_another_goes import HowAnotherGoes
from core.agency.how_she_goes_as_she_looks import GoesAsSheLooks
from core.agency.what_bears_her import WhatBearsHer
from core.agency.what_else_it_becomes import OtherForms
from core.agency.what_opens_it import Taken, WhatOpensThem

__all__ = ["EDGE", "WAYS", "Place", "Rules", "Shape", "Standing", "goes", "square_of", "the_same_in_other_colours"]


Place = tuple[int, int]
#: Past the edge of the picture, where a colour would be.
EDGE = -1
#: Looking at the whole picture once more costs as much as looking at one place in so many of it, and at this many places besides.
FEW = 16
BESIDES = 512
#: So many squares of the picture are taken up in one go.
AT_ONCE = 65536


@dataclass(frozen=True)
class Shape:
    """A thing as it is drawn: the colour of each of its squares, from its top left."""

    drawn: tuple[tuple[Place, int], ...]

    @classmethod
    def of(cls, squares: dict[Place, int]) -> tuple[Shape, Place]:
        top, left = min(down for down, _ in squares), min(across for _, across in squares)
        return cls(tuple(sorted(((down - top, across - left), colour) for (down, across), colour in squares.items()))), (top, left)

    @cached_property
    def hollow(self) -> bool:
        """Whether it is drawn round something that is not of it."""
        own = {place for place, _colour in self.drawn}
        tall, wide = max(down for down, _across in own) + 1, max(across for _down, across in own) + 1
        out = {(down, across) for down in range(-1, tall + 1) for across in range(-1, wide + 1)} - own
        edge = [(-1, -1)]
        while edge:
            down, across = edge.pop()
            for place in ((down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)):
                if place in out:
                    out.discard(place)
                    edge.append(place)
        return bool(out)

    @cached_property
    def _hash(self) -> int:
        return hash(self.drawn)

    def __hash__(self) -> int:
        return self._hash

    @cached_property
    def tall(self) -> int:
        return max(down for (down, _), _ in self.drawn) + 1

    @cached_property
    def wide(self) -> int:
        return max(across for (_, across), _ in self.drawn) + 1

    @cached_property
    def colours(self) -> frozenset[int]:
        return frozenset(colour for _, colour in self.drawn)

    @cached_property
    def main(self) -> int:
        """The colour of most of it."""
        return Counter(colour for _place, colour in self.drawn).most_common(1)[0][0]

    def alike(self, other: Shape) -> bool:
        """Whether the other is the same thing, but for the colour most of it has."""
        return self.outline == other.outline and all(one[1] == two[1] or (one[1], two[1]) == (self.main, other.main)
                                                     for one, two in zip(sorted(self.drawn), sorted(other.drawn), strict=True))

    def in_the_middle_of(self, other: Shape, at: Place) -> Place:
        """Where this would be with its middle where the middle of the other is."""
        return at[0] + (other.tall - self.tall) // 2, at[1] + (other.wide - self.wide) // 2

    @cached_property
    def outline(self) -> frozenset[Place]:
        return frozenset(place for place, _colour in self.drawn)

    @cached_property
    def at_the_ends_of_lines(self) -> tuple[frozenset[Place], ...]:
        """The parts of it that only a line joins, one square thick. Two such are two things, and drawn so they say that they have to do with
        each other. Of one with no line in it, or a line that leads nowhere, nothing."""
        own = self.outline
        thick = {(down + one, across + two) for down, across in own if own >= {(down, across + 1), (down + 1, across), (down + 1, across + 1)}
                 for one in (0, 1) for two in (0, 1)}
        parts = []
        while thick:
            edge = [thick.pop()]
            part = set(edge)
            while edge:
                down, across = edge.pop()
                near = {(down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)} & thick
                thick -= near
                part |= near
                edge += near
            parts.append(frozenset(part))
        return tuple(parts) if len(parts) > 1 else ()

    @cached_property
    def _apart(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The rows, the columns and the colours of its squares."""
        return (np.array([down for (down, _), _ in self.drawn]), np.array([across for (_, across), _ in self.drawn]),
                np.array([colour for _, colour in self.drawn]))

    def all_of_it(self, at: Place) -> set[Place]:
        """Every square from its first to its last where it lies, those between its parts too."""
        return {(at[0] + down, at[1] + across) for down in range(self.tall) for across in range(self.wide)}

    def squares(self, at: Place) -> dict[Place, int]:
        return {(at[0] + down, at[1] + across): colour for (down, across), colour in self.drawn}

    def meets(self, at: Place, other: Shape, where: Place) -> bool:
        """Whether a square of it, standing there, is a square of the other standing where it does."""
        if where[0] >= at[0] + self.tall or at[0] >= where[0] + other.tall or where[1] >= at[1] + self.wide or at[1] >= where[1] + other.wide:
            return False
        by = where[0] - at[0], where[1] - at[1]
        return any((down + by[0], across + by[1]) in self.outline for down, across in other.outline)

    @cached_property
    def _of_like_tiles(self) -> tuple[int, dict[Place, int], set[Place]] | None:
        """Laid out of one tile more than once: how wide the tile is, how it is drawn, and where it lies, in tiles."""
        for wide in range(max(self.tall, self.wide) // 2, 1, -1):
            if self.tall % wide or self.wide % wide or len(self.drawn) <= wide:
                continue
            tiles: dict[Place, dict[Place, int]] = defaultdict(dict)
            for (down, across), colour in self.drawn:
                tiles[down // wide, across // wide][down % wide, across % wide] = colour
            one = next(iter(tiles.values()))
            if len(tiles) > 1 and all(tile == one for tile in tiles.values()):
                return wide, one, set(tiles)
        return None

    def turned(self) -> list[Shape]:
        """Itself first, then itself turned and turned over. What is laid out of one tile may keep each tile upright as it turns."""
        def each_way(squares: dict[Place, int]) -> Iterator[dict[Place, int]]:
            for over in (False, True):
                for _ in range(4):
                    squares = {(across, -down): colour for (down, across), colour in squares.items()}
                    yield {(down, -across) if over else (down, across): colour for (down, across), colour in squares.items()}

        ways = [self]
        if self._of_like_tiles is not None:
            wide, tile, where = self._of_like_tiles
            ways += [Shape.of({(down * wide + y, across * wide + x): colour for down, across in laid for (y, x), colour in tile.items()})[0]
                     for laid in each_way(dict.fromkeys(where, 0))]
        ways += [Shape.of(squares)[0] for squares in each_way(dict(self.drawn))]
        return list(dict.fromkeys(ways))

    def shows(self, picture: np.ndarray, at: Place) -> float:
        """How much of it shows in the picture at the place."""
        rows, columns = picture.shape
        down, across, colours = self._apart
        down, across = down + at[0], across + at[1]
        inside = (down >= 0) & (down < rows) & (across >= 0) & (across < columns)
        return float((picture[down[inside], across[inside]] == colours[inside]).sum()) / len(self.drawn)

    @cached_property
    def _edge(self) -> list[tuple[Place, Place]]:
        """Each of its squares that lies at its edge, with the place past the edge there."""
        own = {place for place, _ in self.drawn}
        return [((down, across), past) for (down, across), _ in self.drawn
                for past in ((down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)) if past not in own]

    @cached_property
    def _laid(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """How far down and across each of its squares lies, and its colour."""
        return np.array([down for (down, _), _ in self.drawn]), np.array([across for (_, across), _ in self.drawn]), np.array([colour for _, colour in self.drawn])

    @cached_property
    def _runs(self) -> list[tuple[int, int, int]]:
        """The squares that lie side by side in one row, taken together: how far down and across they begin, and how many they are."""
        runs: list[tuple[int, int, int]] = []
        for down, across in sorted(place for place, _ in self.drawn):
            if runs and runs[-1][0] == down and runs[-1][1] + runs[-1][2] == across:
                runs[-1] = (down, runs[-1][1], runs[-1][2] + 1)
            else:
                runs.append((down, across, 1))
        return runs

    def least_under(self, worth: np.ndarray) -> np.ndarray:
        """For every place where it could stand in the picture, the least that any of the squares it would cover is worth."""
        rows, columns = worth.shape[0] - self.tall + 1, worth.shape[1] - self.wide + 1
        # The least of one square, of two side by side, of four: any number side by side is two of these that overlap.
        doubled = [worth]
        while 2 ** len(doubled) <= max(many for _, _, many in self._runs):
            last, by = doubled[-1], 2 ** (len(doubled) - 1)
            doubled.append(np.minimum(last[:, :-by], last[:, by:]))
        least = np.full((rows, columns), worth.max(), worth.dtype)
        for down, across, many in self._runs:
            power = many.bit_length() - 1
            for start in {across, across + many - 2 ** power}:
                np.minimum(least, doubled[power][down:down + rows, start:start + columns], out=least)
        return least

    def alone(self, picture: np.ndarray) -> list[Place]:
        """Every place where it is drawn whole and is no part of something larger of the same colour."""
        rows, columns = picture.shape
        return [at for at in self.found(picture)
                if all(not (0 <= at[0] + past[0] < rows and 0 <= at[1] + past[1] < columns)
                       or picture[at[0] + past[0], at[1] + past[1]] != picture[at[0] + own[0], at[1] + own[1]] for own, past in self._edge)]

    def squares_within(self, at: Place) -> set[Place]:
        """Every square from its first row to its last and its first column to its last, drawn or not, when it stands there."""
        return {(at[0] + down, at[1] + across) for down in range(self.tall) for across in range(self.wide)}

    def told_apart(self, picture: np.ndarray) -> list[Place]:
        """Every place where it is sure to be one. What is of a single colour may be a piece of anything it touches; what is of several
        is known by how they lie, against others of its kind too."""
        return self.alone(picture) if len(self.colours) == 1 else self.found(picture)

    def found(self, picture: np.ndarray) -> list[Place]:
        """Every place in the picture where it is drawn whole."""
        rows, columns = picture.shape[0] - self.tall + 1, picture.shape[1] - self.wide + 1
        if rows < 1 or columns < 1:
            return []
        fits, looked_at = np.ones((rows, columns), bool), 0
        for (down, across), colour in self.drawn:
            fits &= picture[down:down + rows, across:across + columns] == colour
            looked_at += 1
            if np.count_nonzero(fits) < BESIDES + fits.size // FEW:
                break
        downs, acrosses = np.nonzero(fits)
        # Where only few places are left, what is still to be looked at is looked at there alone.
        own_downs, own_acrosses, colours = self._laid
        while looked_at < len(colours) and len(downs):
            some = slice(looked_at, looked_at + max(1, AT_ONCE // len(downs)))
            whole = (picture[downs[:, None] + own_downs[some], acrosses[:, None] + own_acrosses[some]] == colours[some]).all(axis=1)
            downs, acrosses, looked_at = downs[whole], acrosses[whole], some.stop
        return list(zip(downs.tolist(), acrosses.tolist(), strict=True))


def the_same_in_other_colours(shape: Shape, picture: np.ndarray, ground: int) -> list[tuple[Shape, Place]]:
    """Things of the shape's outline and make-up whose colours are others: a ring with a dot in it, red here and blue there."""
    rows, columns = picture.shape[0] - shape.tall + 1, picture.shape[1] - shape.wide + 1
    if rows < 1 or columns < 1:
        return []
    fits = np.ones((rows, columns), bool)
    firsts: dict[int, np.ndarray] = {}
    for (down, across), colour in shape.drawn:
        here = picture[down:down + rows, across:across + columns]
        if colour not in firsts:
            fits &= here != ground
            for other in firsts.values():
                fits &= here != other
            firsts[colour] = here
        fits &= here == firsts[colour]
    # What goes on in the same colour past its outline is a part of something larger.
    walled = np.pad(picture, 1, constant_values=EDGE)
    own = {place for place, _ in shape.drawn}
    for (down, across), colour in shape.drawn:
        for step in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            past = down + step[0], across + step[1]
            if past not in own:
                fits &= walled[past[0] + 1:past[0] + 1 + rows, past[1] + 1:past[1] + 1 + columns] != firsts[colour]
    return [(Shape(tuple((place, int(picture[at[0] + place[0], at[1] + place[1]])) for place, _ in shape.drawn)), (int(at[0]), int(at[1])))
            for at in zip(*np.nonzero(fits), strict=True)]


def the_same_painted_anew(shape: Shape, picture: np.ndarray, ground: int) -> list[tuple[Shape, Place]]:
    """Things of the shape's outline with the same mark in the same place, whatever colours the rest of them has: a disc with a white
    dot in its middle, all red here and half blue, half green there."""
    rows, columns = picture.shape[0] - shape.tall + 1, picture.shape[1] - shape.wide + 1
    if rows < 1 or columns < 1 or len(shape.colours) < 2:
        return []
    fits = np.ones((rows, columns), bool)
    walled, own = np.pad(picture, 1, constant_values=EDGE), {place for place, _colour in shape.drawn}
    for (down, across), colour in shape.drawn:
        here = picture[down:down + rows, across:across + columns]
        fits &= here == colour if colour != shape.main else (here != ground) & ~np.isin(here, list(shape.colours - {shape.main}))
        for past in ((down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)):
            if past not in own:
                fits &= walled[past[0] + 1:past[0] + 1 + rows, past[1] + 1:past[1] + 1 + columns] != here
    return [(Shape(tuple((place, int(picture[at[0] + place[0], at[1] + place[1]])) for place, _ in shape.drawn)), (int(at[0]), int(at[1])))
            for at in zip(*np.nonzero(fits), strict=True)]


class Standing(NamedTuple):
    """How things stand: where her thing is, which way it was last sent, what it holds, and where what can be moved is."""

    at: Place
    facing: str = ""
    held: int | None = None
    things: tuple[Place, ...] = ()
    #: How far on in what is foreseen of things that go by themselves.
    moment: int = 0
    #: Where her thing has been, where every place she leaves closes behind her, or the places her tail lies on, the last first.
    trail: frozenset[Place] | tuple[Place, ...] = frozenset()
    #: How each piece looks that acts of hers change from elsewhere.
    shows: tuple[int, ...] = ()
    #: Where each thing is that goes about by itself in a way she knows.
    others: tuple[Place, ...] = ()
    #: What she has taken since, of what something opens by: the numbers it has in the picture.
    has: frozenset[int] = frozenset()
    #: How many acts into the stage, where something goes about by itself at every second or third of them.
    beat: int = 0
    #: Which of her looks she has, where her ways hang on that.
    look: int = 0
    #: How she looks by then, by what she has come onto: which of the looks that something there gives her.
    worn: int = 0


def square_of(colour: int) -> Shape:
    """A colour as a kind of thing: one square of it."""
    return Shape((((0, 0), colour),))


#: So small a share of the times is chance.
HARDLY_EVER = 0.1
#: The way each key goes that is named for one.
WAYS: dict[str, Place] = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def goes(step: Place, way: Place) -> bool:
    return (np.sign(step[0]), np.sign(step[1])) == (np.sign(way[0]), np.sign(way[1]))


@dataclass
class Rules:
    """What she has found out of how one waiting world goes."""

    #: Which way each key takes a thing of hers.
    steps: dict[str, Counter[Any]] = field(default_factory=lambda: defaultdict(Counter))
    #: By colour: how often a thing of hers came into it, and how often it was all that could have kept it out.
    let_in: Counter[Any] = field(default_factory=Counter)
    #: How often a colour that has let her in was all there was before her, and she got no further.
    stopped_after_all: Counter[Any] = field(default_factory=Counter)
    kept_out: Counter[Any] = field(default_factory=Counter)
    #: The colour she leaves behind her where there was another, and the colours that a thing pushed into them makes ground of.
    leaves: int | None = None
    filled: set[int] = field(default_factory=set)
    #: The colours that something has been pushed against, whatever came of it.
    pushed_against: set[int] = field(default_factory=set)
    #: The kinds of thing she has gone onto, those that kept her out, those that go along when gone into, and those that stay
    #: with her once taken hold of, by the key that takes hold.
    entered: set[Shape] = field(default_factory=set)
    #: The kinds that have gone another way than the key goes that was pressed as they went.
    goes_its_own_way: set[Shape] = field(default_factory=set)
    #: How much oftener each of those has gone before her than stood in her way and not done so.
    went_before_her: Counter[Shape] = field(default_factory=Counter)
    #: What has come along from where it lay against her, with nothing done to it: how often, less how often it has stayed.
    clings: Counter[Shape] = field(default_factory=Counter)
    #: By how she looked, how a place looked that she came onto with nothing going before her: whether such a place has let her in
    #: every time.
    onto: dict[tuple[Shape, bytes], bool] = field(default_factory=dict)
    #: The kinds of thing she was sent from to another like it, and where she lay from its place both times.
    sends: dict[Shape, Place] = field(default_factory=dict)
    #: The keys that take her off one side of the picture and in at the other, whether that has been seen of the key, and how far it is where
    #: that is not the size of the picture.
    goes_round: dict[str, tuple[bool, Place | None]] = field(default_factory=dict)
    #: What makes her look otherwise when she comes onto it, and how she looks then.
    changes_her: dict[Shape, Shape] = field(default_factory=dict)
    solid: set[Shape] = field(default_factory=set)
    #: The kinds that were only likened to what had kept her out, and that she means to see for herself.
    to_be_seen: set[Shape] = field(default_factory=set)
    #: By the colours of a thing that has kept her out, those of its colours that she has come against.
    came_against: dict[frozenset[int], set[int]] = field(default_factory=lambda: defaultdict(set))
    #: Of a thing that kept her out, the squares of it that she came against.
    came_against_there: dict[Shape, set[Place]] = field(default_factory=lambda: defaultdict(set))
    #: By how she looked, how what she was to come onto looked and how what she stood on did: which key took her there and which did
    #: not. Where one did and another did not it is a gate.
    by_way: dict[tuple[Shape, bytes, bytes], dict[str, bool]] = field(default_factory=lambda: defaultdict(dict))
    gates: set[tuple[Shape, bytes, bytes]] = field(default_factory=set)
    pushed: set[Shape] = field(default_factory=set)
    #: Whether one that goes along takes the next in the row with it, where she has seen one come up against another.
    in_a_row: bool | None = None
    #: The kinds of which more has gone than she ran against: each of those is one thing, however large.
    of_one_piece: set[Shape] = field(default_factory=set)
    #: Of those that go along when run against, the ones that go on until something stops them, and whether she goes on into their place.
    sent: dict[Shape, bool] = field(default_factory=dict)
    carried: dict[Shape, str] = field(default_factory=dict)
    #: What a stage was lost on when she came into it: colours, and kinds of thing.
    deadly: set[int | Shape] = field(default_factory=set)
    #: How she looked as she came onto each kind and the stage was lost, and how she looked as nothing of the sort came of it.
    undid: dict[Shape, set[Shape]] = field(default_factory=dict)
    met_as: dict[Shape, set[Shape]] = field(default_factory=dict)
    #: Whether she was lost on one that goes about by coming to where it was, though it was to go on from there.
    met_where_it_was: bool = False
    #: Whether she and one that goes about may change places at one act and nothing comes of it, once that has been seen or is to be tried.
    passes_them: bool | None = None
    #: How many of the places behind her are closed to her, where what she leaves there goes again by itself: she has a tail.
    tail: int | None = None
    #: Whether it grows by what she takes.
    grows: bool = False
    #: The keys that leave something where she stands: it shows once she has gone from there.
    puts: set[str] = field(default_factory=set)
    #: The kinds of thing that are gone once she has been on them.
    taken: set[Shape] = field(default_factory=set)
    #: How many of each she has taken on this stage, how many there still are, and what has to be taken for a thing to let her in.
    taken_now: Taken = field(default_factory=Taken)
    opening: WhatOpensThem = field(default_factory=WhatOpensThem)
    #: Specks of the floor: small, many alike, and there again as they were once she has gone over them.
    specks: set[Shape] = field(default_factory=set)
    #: The kinds of thing that go somewhere by no act of hers.
    alive: set[Shape] = field(default_factory=set)
    #: Those of them that have gone with nothing else going.
    goes_alone: set[Shape] = field(default_factory=set)
    #: By which steps of hers each kind has come along while she had hold of it.
    came_in_hand: dict[Shape, set[Place]] = field(default_factory=lambda: defaultdict(set))
    #: The things she can move that others have moved.
    moved_by_others: set[Shape] = field(default_factory=set)
    #: What goes about by itself and takes such things off where they are wanted, and which key makes what she faces go away.
    takes_off: set[Shape] = field(default_factory=set)
    gone_by: dict[Shape, str] = field(default_factory=dict)
    #: The step each of those was last seen to go.
    gaits: dict[Shape, Place] = field(default_factory=dict)
    #: How each of those goes, where it has to do with her.
    ways: dict[Shape, HowAnotherGoes] = field(default_factory=lambda: defaultdict(HowAnotherGoes))
    #: What each of those has gone onto, and what has stopped it where it should have gone: a door may let her in and not them.
    others_onto: dict[Shape, dict[Shape | int, bool]] = field(default_factory=lambda: defaultdict(dict))
    #: What colours showed where a thing of the kind had been, once it had gone: it can lie on those, whatever they do to her.
    seen_on: dict[Shape, set[int]] = field(default_factory=lambda: defaultdict(set))
    #: Whether a key takes her on until something stops her, and the step she goes on by.
    slides: dict[str, Place] = field(default_factory=dict)
    #: How far one step of hers takes her.
    stride: int = 0
    #: How often she was carried on over a colour, and how often she came to rest on it with room before her.
    carried_on: Counter[Any] = field(default_factory=Counter)
    rested: Counter[Any] = field(default_factory=Counter)
    #: What bears her along at every act, whatever the key.
    bears: WhatBearsHer = field(default_factory=WhatBearsHer)
    #: Where the keys take her from each of her looks, where that hangs on how she looks.
    by_look: GoesAsSheLooks = field(default_factory=GoesAsSheLooks)
    #: The keys that turn her thing where it is.
    turns: set[str] = field(default_factory=set)
    #: The keys that make another thing hers.
    hands_on: set[str] = field(default_factory=set)
    #: What such a key has made of each thing, where that is more than a turn of it.
    forms: OtherForms = field(default_factory=OtherForms)
    #: A key and what it was pressed at, where it did nothing or something.
    used: dict[tuple[str, frozenset[Any]], bool] = field(default_factory=dict)
    #: What is thought to be taken hold of as one like it but for its colour is, and has not been yet; and what was not when she tried.
    supposed: set[Shape] = field(default_factory=set)
    not_so: set[Shape] = field(default_factory=set)

    def round_by(self, key: str, step: Place, size: tuple[int, ...]) -> Place:
        """How much further than its step a key that goes round takes her."""
        by = self.goes_round[key][1]
        return by if by is not None else (-int(np.sign(step[0])) * size[0], -int(np.sign(step[1])) * size[1])

    def step(self, key: str) -> Place | None:
        """Where a key takes her thing: as seen, or, of a key named for a way, back the way the key named for the other way took her,
        or as its name says once another so named did."""
        if self.by_look.holds:
            return self.by_look.step(key)
        if self.bears.way is not None and key in self.bears.keys:
            return self.bears.keys[key]
        if (seen := self._seen_to_go(key)) is not None:
            return seen
        if key not in WAYS or key in self.turns:
            return None
        back = next(other for other, way in WAYS.items() if way == (-WAYS[key][0], -WAYS[key][1]))
        if back not in self.turns and (went := self._seen_to_go(back)) is not None:
            return -went[0], -went[1]
        named = [went for other in WAYS if (went := self._seen_to_go(other)) is not None and goes(went, WAYS[other])]
        if not named:
            return None
        far = max(abs(down) + abs(across) for down, across in named)
        return WAYS[key][0] * far, WAYS[key][1] * far

    def _seen_to_go(self, key: str) -> Place | None:
        """The step the key takes her most, or, where she goes on until something stops her, the first of it."""
        return self.slides.get(key) or (went.most_common(1)[0][0] if (went := self.steps.get(key)) else None)

    @property
    def slick(self) -> frozenset[int]:
        """The colours that carry her on over them. On what does she hardly ever comes to rest with room before her."""
        return frozenset(colour for colour, often in self.carried_on.items() if self.rested[colour] <= HARDLY_EVER * often)

    def went_by(self, how: tuple[Shape, bytes, bytes], key: str, came: bool) -> None:
        """Whether the key took her onto what looks so from what looks so."""
        self.by_way[how][key] = came
        if not came:
            self.onto[how[:2]] = False
        (self.gates.add if len(set(self.by_way[how].values())) > 1 else self.gates.discard)(how)

    def closes_behind(self, ground: int) -> bool:
        """Whether she leaves behind her what keeps her out."""
        return self.tail is None and self.leaves is not None and self.opens(self.leaves, ground) is False

    def opens(self, colour: int, ground: int, taken: Taken | None = None) -> bool | None:
        """Whether a thing of hers can come into the colour: yes, no, or not known. Where it has kept her out and let her in, what she
        had taken each time tells."""
        if colour == EDGE or colour in self.deadly:
            return False
        if colour != ground and self.let_in[colour] and self.kept_out[colour] \
                and (opens := self.opening.lets_in(square_of(colour), taken or self.taken_now)) is not None:
            return opens
        if colour == ground or self.let_in[colour]:
            return True
        return False if self.kept_out[colour] else None

    def fears_as(self, look: Shape) -> None:
        """What is the end of her hangs on how she looks. What undid her in one look may do nothing to her once she is larger than in
        any in which it did; and what does nothing to her in one may be the end of her in another."""
        for kind, looks in self.undid.items():
            met = self.met_as.get(kind, set())
            if look in met or (look not in looks and all(len(one.drawn) < len(look.drawn) for one in looks)):
                self.deadly.discard(kind)
            elif met or any(len(look.drawn) <= len(one.drawn) for one in looks):
                self.deadly.add(kind)

    def lets_onto(self, kind: Shape, taken: Taken | None = None) -> bool | None:
        """The same of a thing: by its kind, or, of a kind not met yet, by its colours where every one of them has been met. ``taken``
        is what she will have taken by then, where that is more than she has."""
        if kind in self.deadly:
            return False
        taken = taken or self.taken_now
        if (opens := self.opening.lets_in(kind, taken)) is not None:
            return opens
        if kind in self.solid and self.opening.may_have_changed(kind, taken):
            return None
        if kind in self.entered or kind in self.solid:
            return kind in self.entered
        if kind in self.changes_her:
            return True
        if kind in self.to_be_seen or self.is_formed_as_one_that_lets_her_in(kind):
            return None
        # One in just the colours of some she has met is like those, before it is like any it has but a colour in common with.
        in_the_same = {answer for met, answer in ((self.entered, True), (self.solid, False)) if any(other.colours == kind.colours for other in met)}
        if len(in_the_same) == 1:
            return in_the_same.pop()
        # Of what has kept her out only the colours she came against say anything of another, and of those only the ones that keep her out by
        # themselves where there are such: a lock in a wall is shut for the wall in it. What opens by something is not shut for its colours.
        shut = [frozenset(colour for colour in against if self.kept_out[colour] and not self.let_in[colour]) or against
                for other in self.solid if not self.opening.opened_by(other) for against in (self.came_against.get(other.colours, other.colours),)]
        for met, answer in (([other.colours for other in self.entered], True), (shut, False)):
            if met and kind.colours <= frozenset().union(*met):
                return answer
        return False if all(self.kept_out[colour] and not self.let_in[colour] for colour in kind.colours) else None

    def is_formed_as_one_that_lets_her_in(self, kind: Shape) -> bool:
        """Whether it has the form of something in another colour that let her in, and of nothing that kept her out: a key of a second colour is
        a key, though the door of that colour is shut. The form of a full square says nothing."""
        return len(kind.drawn) < kind.tall * kind.wide and any(other.outline == kind.outline for other in self.entered) and not any(other.outline == kind.outline for other in self.solid)

    def is_only_likened(self, kind: Shape) -> bool:
        """Whether she takes it to keep her out without ever having come against it, or against what looks like the walls."""
        return kind not in self.solid | self.entered | self.deadly | self.to_be_seen and self.lets_onto(kind) is False and not all(
            self.kept_out[colour] and not self.let_in[colour] for colour in kind.colours)


def how_it_looks(picture: np.ndarray, shape: Shape, at: Place, counts: np.ndarray | None = None) -> bytes:
    """The colours of the squares that a shape would cover there, but for those that only count."""
    rows, columns = picture.shape
    looks: np.ndarray = np.array([int(picture[place]) if 0 <= place[0] < rows and 0 <= place[1] < columns and (counts is None or not counts[place]) else EDGE
                                  for place in shape.squares(at)], np.int32)
    return looks.tobytes()
