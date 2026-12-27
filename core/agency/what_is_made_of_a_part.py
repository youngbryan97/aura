"""What her acts make of one part of the picture, by how all the rest of it stands.

A picture is shown, and another part just as large is to come to look like it: by a pot that pours, a stamp that is set down, a brush that goes
about beside it. What such an act does to the part hangs on where the pot is and what is in it, and not on what the part looks like by then. So
the two are kept apart. How the rest goes from one standing to another is learned once, and holds whatever has been painted; and what an act gives
each square of the part is learned once for each standing. What has been seen of a pot of one colour is expected of the same pot in another.

With that she can work the whole of it out from its end: what is done last has to be right wherever it reaches, what is done before it only where
that did not reach. As long as this cannot be done with what she knows, she tries what she does not know yet, the nearest and likeliest first.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice

import numpy as np
from scipy import ndimage

from core.agency.the_rules_of_a_waiting_world import EDGE, Place

__all__ = ["MadeOfAPart"]

#: Top and left of a part, and how tall and wide it is.
Box = tuple[int, int, int, int]
#: A key, or a press and where.
Doing = tuple[str, Place | None]
#: Top and left of what is of one colour, where it ends below, and which squares of that it takes.
Drawn = tuple[int, int, int, bytes]
#: A part, how it is meant to look, and where that is shown.
Shown = tuple[Box, np.ndarray, Box]
#: What a square is given where that is not known, and where it is known to be left as it is.
NOT_KNOWN, LEFT = -1, -2
#: So large a share of what was seen of her acts may gainsay the rest before the part is taken to go by something else.
GAINSAID = 0.2
#: So many of the acts of earlier stages are kept.
KEPT = 500


def _is_whole(was: np.ndarray, now: np.ndarray, about: np.ndarray) -> bool:
    """Whether the largest of what is another there was a thing of one colour and is one of another. What has gone leaves what goes on around it."""
    numbered, many = ndimage.label(was != now)
    many_about = np.bincount(numbered[about], minlength=many + 1)
    many_about[0] = 0
    largest = numbered == int(np.argmax(many_about))
    beside = ndimage.binary_dilation(largest) & ~largest
    return len(np.unique(was[largest])) == len(np.unique(now[largest])) == 1 and not (was[beside] == was[largest][0]).any() and not (now[beside] == now[largest][0]).any()


@lru_cache(maxsize=2048)
def _things_drawn(stood: bytes, shape: tuple[int, int], kind: str) -> dict[Drawn, tuple[int, int]]:
    """What is of one colour in a picture, by where and how it is drawn: how large it is and its colour, the largest first. The same few pictures
    are asked about for every part that may be meant, and again whenever the squares that only count are read anew."""
    picture, drawn = np.frombuffer(stood, kind).reshape(shape), []
    for colour in np.unique(picture[picture != EDGE]).tolist():
        numbered, many = ndimage.label(picture == colour)
        for number, lies in enumerate(ndimage.find_objects(numbered, many), 1):
            whole = numbered[lies] == number
            drawn.append(((lies[0].start, lies[1].start, lies[0].stop, whole.tobytes()), (int(whole.sum()), colour)))
    return dict(sorted(drawn, key=lambda one: (-one[1][0], one[0])))


@dataclass
class _Learned:
    """What has been seen of one part: how the rest stood and went on, and what each act gave the part."""

    box: Box
    hidden: np.ndarray
    rests: dict[bytes, np.ndarray] = field(default_factory=dict)
    goes: dict[bytes, dict[Doing, bytes]] = field(default_factory=dict)
    gives: dict[tuple[bytes, Doing], np.ndarray] = field(default_factory=dict)
    left: dict[tuple[bytes, Doing], dict[int, np.ndarray]] = field(default_factory=dict)
    #: Without what the stages before have shown.
    afresh: bool = False
    told: int = 0
    agreed: int = 0
    gainsaid: int = 0
    #: Whether something has gone into it or out of it: then it is a place like any other, and nothing that keeps still to be painted.
    gone_through: bool = False
    _expected: dict[tuple[bytes, Doing], np.ndarray] = field(default_factory=dict)
    _leads: dict[tuple[bytes, Doing], tuple[bytes, bytes] | None] = field(default_factory=dict)
    #: The standings she has acted in since this stage began, whether what is known of the others still holds, and from where what comes of an act
    #: has been found to be no guide.
    of_this_stage: set[bytes] = field(default_factory=set)
    goes_otherwise: bool = False
    not_so: set[tuple[bytes, Doing]] = field(default_factory=set)
    #: What presses have changed.
    by_press: np.ndarray | None = None
    #: The colour a thing was filled with after each press, and what it was on.
    fills_with: dict[tuple[Doing, tuple[Drawn, int] | None], int] = field(default_factory=dict)
    #: What her keys have changed on the way to each standing and from it: where she is, or what she moves.
    about: dict[bytes, np.ndarray] = field(default_factory=dict)
    _like: dict[tuple[bytes, bytes], tuple[int, tuple[int, int] | None]] = field(default_factory=dict)
    _same: dict[bytes, tuple[int, list[tuple[bytes, tuple[int, int]]]]] = field(default_factory=dict)
    _drawn: dict[bytes, dict[Drawn, tuple[int, int]]] = field(default_factory=dict)
    _filled: dict[bytes, tuple[int, dict[bytes, tuple[int, int]]]] = field(default_factory=dict)

    def rest(self, picture: np.ndarray) -> bytes:
        """How all but the part stands, without what only counts."""
        bare: np.ndarray = np.where(self.hidden, EDGE, picture)
        name = bytes(bare.tobytes())
        self.rests.setdefault(name, bare)
        return name

    def part(self, picture: np.ndarray) -> np.ndarray:
        top, left, tall, wide = self.box
        return picture[top:top + tall, left:left + wide]

    def saw(self, doing: Doing, before: np.ndarray, after: np.ndarray, in_this_stage: bool = True) -> None:
        self.told += 1
        stood = self.rest(before)
        then = self.rest(after)
        expected = self._leads.get((stood, doing))
        # Only what is to be expected of that act may be another now.
        for known in (self._expected, self._leads):
            for one in [one for one in known if one[1] == doing]:
                del known[one]
        if expected is not None and expected[0] != then:
            if expected[1] in self.of_this_stage:
                self.not_so.add((expected[1], doing))
            else:
                # Things go otherwise in this stage than in those before it.
                self.goes_otherwise = True
                self._leads.clear()
        self.goes.setdefault(stood, {})[doing] = then
        if in_this_stage:
            self.of_this_stage.add(stood)
        if doing[1] is not None:
            changed = self.rests[stood] != self.rests[then]
            self.by_press = changed if self.by_press is None else self.by_press | changed
        if doing[1] is None and then != stood:
            for one in (stood, then):
                self.about[one] = self.about.get(one, np.zeros(before.shape, bool)) | (self.rests[stood] != self.rests[then])
        if doing[1] is not None and (filled := self._filled_otherwise(then, stood)) is not None:
            self.fills_with[doing, self._what_lies_at(stood, doing[1])] = filled[0]
        was, now = self.part(before), self.part(after)
        changed = was != now
        if changed.any() and not self._is_new(before, after, now[changed]):
            self.gone_through = True
            return
        given = self.gives.setdefault((stood, doing), np.full(was.shape, NOT_KNOWN, np.int32))
        against = (changed & (given >= 0) & (given != now)) | (~changed & (given >= 0) & (given != was))
        self.gainsaid += bool(against.any())
        self.agreed += bool((given >= 0).any() and not against.any())
        given[changed] = now[changed]
        left = self.left.setdefault((stood, doing), {})
        for colour in np.unique(was[~changed]).tolist():
            left[colour] = left.get(colour, np.zeros(was.shape, bool)) | (~changed & (was == colour))

    @staticmethod
    def _is_new(before: np.ndarray, after: np.ndarray, came: np.ndarray) -> bool:
        """Whether most of what has come into the part has been made, and has not gone there from elsewhere: there is as much more of it in all."""
        colours, many = np.unique(came, return_counts=True)
        more = [int((after == colour).sum()) - int((before == colour).sum()) for colour in colours]
        return 2 * sum(min(max(grown, 0), of) for grown, of in zip(more, many.tolist(), strict=True)) > came.size

    @property
    def holds(self) -> bool:
        return not self.gone_through and self.gainsaid <= GAINSAID * (self.agreed + self.gainsaid)

    def makes(self) -> set[Doing]:
        """What has given the part something, from outside it."""
        top, left, tall, wide = self.box
        return {doing for (_stood, doing), given in self.gives.items() if (given >= 0).any()
                and not (doing[1] is not None and top <= doing[1][0] < top + tall and left <= doing[1][1] < left + wide)}

    @property
    def made_alone(self) -> bool:
        """Whether an act has made something of the part and left all the rest as it was."""
        return any(self.goes[stood][doing] == stood and (given >= 0).any() for (stood, doing), given in self.gives.items())

    def fits(self, stood: bytes, doing: Doing) -> bool:
        """Whether an act that has made something can make something there: a press only where the same lies there."""
        if doing[1] is None:
            return True
        there = self._what_lies_at(stood, doing[1])
        return any(did == doing and (given >= 0).any() and (one == stood or (of := self._what_lies_at(one, doing[1])) is not None and there is not None and of[0] == there[0])
                   for (one, did), given in self.gives.items())

    def _seen(self, stood: bytes, doing: Doing) -> np.ndarray | None:
        """What this act gives each square from there, as far as that has been seen."""
        if (given := self.gives.get((stood, doing))) is None:
            return None
        given = given.copy()
        colours = set(np.unique(given[given >= 0]).tolist())
        for colour, where in self.left[stood, doing].items():
            if colours and colour not in colours:
                given[where & (given == NOT_KNOWN)] = LEFT
        return given

    def gives_there(self, stood: bytes, doing: Doing) -> np.ndarray:
        """The same, with what is to be expected where it has not been seen."""
        if (known := self._expected.get((stood, doing))) is not None:
            return known
        given = self._seen(stood, doing)
        if given is None:
            given = np.full((self.box[2], self.box[3]), NOT_KNOWN, np.int32)
        for other, filled in self._where_it_was_the_same(stood):
            if not (not_known := given == NOT_KNOWN).any():
                break
            if (one := self._in_its_colour(other, doing, *filled)) is not None and not self._is_gainsaid(stood, doing, one):
                given[not_known] = one[not_known]
        self._expected[stood, doing] = given
        return given

    def _is_gainsaid(self, stood: bytes, doing: Doing, expected: np.ndarray) -> bool:
        """Whether it was seen to leave something there as it was that it would have changed."""
        return any((where & (expected >= 0) & (expected != colour)).any() for colour, where in self.left.get((stood, doing), {}).items())

    def _in_its_colour(self, other: bytes, doing: Doing, was: int, now: int) -> np.ndarray | None:
        """What an act gave from another standing, if that was all of the one colour, in the colour that has come in its place."""
        given = self._seen(other, doing)
        if was == now or given is None:
            return given
        if set(np.unique(given[given >= 0]).tolist()) != {was}:
            return None
        given = given.copy()
        given[given == was] = now
        return given

    def _where_it_was_the_same(self, stood: bytes) -> list[tuple[bytes, tuple[int, int]]]:
        """The standings she has acted in, the last first, that look like this one where she is, whatever lies elsewhere; but for the colour one thing is
        filled with: with which, and with which now. Where that colour was about her before, those come after the rest: which of it has changed is
        not as sure. That stays so until she has seen something more."""
        if (known := self._same.get(stood)) is not None and known[0] == self.told:
            return known[1]
        sure, less_sure = [], []
        for other in reversed(self.goes):
            if other != stood and (filled := self._is_the_same_about_her(other, stood)) is not None:
                if filled[0] == filled[1] or not self._was_about(other, filled[1]):
                    sure.append((other, filled))
                else:
                    less_sure.append((other, filled))
        self._same[stood] = self.told, sure + less_sure
        return self._same[stood][1]

    def _was_about(self, stood: bytes, colour: int) -> bool:
        return stood in self.about and bool((self.rests[stood][self.about[stood]] == colour).any())

    def _is_the_same_about_her(self, other: bytes, stood: bytes) -> tuple[int, int] | None:
        if (about := self.about.get(other)) is None:
            return self._filled_otherwise(other, stood)
        known = self._like.get((other, stood))
        if known is None or known[0] != int(about.sum()):
            was, now = self.rests[other], self.rests[stood]
            pairs = {*zip(was[about & (was != now)].tolist(), now[about & (was != now)].tolist(), strict=True)}
            like = (EDGE, EDGE) if not pairs else next(iter(pairs)) if len(pairs) == 1 and _is_whole(was, now, about) else None
            known = self._like[other, stood] = int(about.sum()), like
        return known[1]

    def _alike_but_for_a_colour(self, stood: bytes) -> list[tuple[bytes, tuple[int, int]]]:
        """The standings in which a thing is filled with another colour than it is in this one: with which, and which it is in this one."""
        looked, found = self._filled.get(stood, (0, {}))
        if looked < len(self.rests):
            found.update((other, filled) for other in islice(self.rests, looked, None) if (filled := self._filled_otherwise(other, stood)) is not None)
            self._filled[stood] = len(self.rests), found
        return list(found.items())

    def _filled_otherwise(self, one: bytes, other: bytes) -> tuple[int, int] | None:
        """The colour of the largest thing that is filled otherwise in the other, and its colour there. What has gone from its place has not been: what is
        there then goes on around it."""
        there = self._things_of(one)
        # They come in the order of their size, so the first that is filled otherwise is the largest.
        return next(((was[1], now) for drawn, (_large, now) in self._things_of(other).items() if (was := there.get(drawn)) is not None and was[1] != now), None)

    def _things_of(self, stood: bytes) -> dict[Drawn, tuple[int, int]]:
        """What is of one colour there, by where and how it is drawn: how large it is and its colour, the largest first."""
        if stood not in self._drawn:
            picture = self.rests[stood]
            self._drawn[stood] = _things_drawn(stood, picture.shape, picture.dtype.str)
        return self._drawn[stood]

    def leads(self, stood: bytes, doing: Doing) -> bytes | None:
        """How the rest stands after that, as she has seen it, or as is to be expected: what goes from its place goes there in another colour too, and a
        press that has filled something with a colour fills it with that one again."""
        if (seen := self.goes.get(stood, {}).get(doing)) is not None:
            return seen
        if (stood, doing) not in self._leads:
            self._leads[stood, doing] = self._to_be_expected(stood, doing)
        return None if (expected := self._leads[stood, doing]) is None else expected[0]

    def is_known(self, stood: bytes, doing: Doing) -> bool:
        """Whether it has been seen or is to be expected what comes of it, if only by and large."""
        return self.leads(stood, doing) is not None or any(doing in self.goes[other] for other, _filled in self._where_it_was_the_same(stood)
                                                           if other in self.of_this_stage)

    def _to_be_expected(self, stood: bytes, doing: Doing) -> tuple[bytes, bytes] | None:
        """That, and by which standing."""
        if doing[1] is not None and (fills := self._fills(doing, self._what_lies_at(stood, doing[1]))) is not None:
            return None if (then := self._filled_with(stood, fills)) is None else (then, stood)
        for other, (its, now) in self._where_it_was_the_same(stood):
            if doing not in (did := self.goes[other]) or (other, doing) in self.not_so or (self.goes_otherwise and other not in self.of_this_stage):
                continue
            if its != now and self._was_about(other, now):
                # Which of that colour would be filled otherwise is not known.
                continue
            here, was, then = self.rests[stood], self.rests[other], self.rests[did[doing]]
            changed = was != then
            if (np.where(was[changed] == its, now, was[changed]) != here[changed]).any():
                # Something else lies otherwise there, so that it need not come to the same.
                continue
            expected: np.ndarray = here.copy()
            expected[changed] = np.where(then[changed] == its, now, then[changed])
            name = bytes(expected.tobytes())
            self.rests.setdefault(name, expected)
            return name, other
        return None

    def _fills(self, doing: Doing, what: tuple[Drawn, int] | None) -> int | None:
        """The colour a press there fills something with. As long as each has filled it with the colour in its middle, one on another that is drawn like them
        will."""
        if (known := self.fills_with.get((doing, what))) is not None or what is None or not self.fills_with:
            return known
        if any(of is None or of[1] != colour for (_doing, of), colour in self.fills_with.items()) or doing not in self._alike_among([what[0]]):
            return None
        return what[1]

    def _filled_with(self, stood: bytes, colour: int) -> bytes | None:
        """This standing with the thing that can be filled filled with that."""
        alike = self._alike_but_for_a_colour(stood)
        if any(now == colour for _other, (_its, now) in alike):
            return stood
        here = self.rests[stood]
        # What a press marks besides may lie otherwise there, and nothing else may.
        may: np.ndarray = np.zeros(here.shape, bool) if self.by_press is None else self.by_press
        if (known := next((other for other, (its, _now) in alike if its == colour and not ((self.rests[other] != here) & ~may).any()), None)) is not None:
            return known
        for other, (its, now) in self._where_it_was_the_same(stood):
            if now == colour != its:
                return stood
            if its != now:
                expected: np.ndarray = here.copy()
                expected[self.about[other] & (here == now) if other in self.about else (here == now) & (self.rests[other] == its)] = colour
                name = bytes(expected.tobytes())
                self.rests.setdefault(name, expected)
                return name
        return None

    def _what_lies_at(self, stood: bytes, at: Place) -> tuple[Drawn, int] | None:
        """What is of one colour there, and the colour in its middle: its own, or that of what it goes around."""
        for drawn in self._things_of(stood):
            if self._is_on(at, drawn):
                top, left, low, whole = drawn
                return drawn, int(self.rests[stood][(top + low - 1) // 2, left + (len(whole) // (low - top) - 1) // 2])
        return None

    def alike(self, stood: bytes) -> list[Doing]:
        """A press on each thing there that is drawn like one a press on which has filled something."""
        return self._alike_among(self._things_of(stood))

    def _alike_among(self, things: Iterable[Drawn]) -> list[Doing]:
        drawn = {(key, of[0][2] - of[0][0], of[0][3], at[0] - of[0][0], at[1] - of[0][1]) for (key, at), of in self.fills_with if at is not None and of is not None}
        return sorted(((key, (top + down, left + across)) for top, left, low, whole in things for key, tall, outline, down, across in drawn
                       if tall == low - top and outline == whole), key=str)

    @staticmethod
    def _is_on(at: Place, drawn: Drawn) -> bool:
        top, left, low, whole = drawn
        wide = len(whole) // (low - top)
        return top <= at[0] < low and left <= at[1] < left + wide and bool(whole[(at[0] - top) * wide + at[1] - left])


@dataclass
class MadeOfAPart:
    """What her acts make of the parts of the picture, and what is to be done for one to look as it is shown to. What a stage has shown of it holds
    in those after it, until something there gainsays it."""

    seen: list[tuple[Doing, np.ndarray, np.ndarray]] = field(default_factory=list)
    #: How much of that is of the stages before this one.
    earlier: int = 0
    #: Each part that was to be made, by where it was shown how.
    was_shown: dict[Box, Box] = field(default_factory=dict)
    #: What has been made as it was shown, without the stage ending.
    made: set[tuple[Box, bytes]] = field(default_factory=set)
    #: The picture as the stage began.
    first: np.ndarray | None = None
    _learned: dict[Box, _Learned] = field(default_factory=dict)
    _hid: bytes = b""

    def begin(self, picture: np.ndarray) -> None:
        self.first = picture
        del self.seen[:-KEPT]
        self.earlier = len(self.seen)
        self.made.clear()
        self._learned.clear()

    def saw(self, doing: Doing, before: np.ndarray, after: np.ndarray) -> None:
        self.seen.append((doing, before, after))

    def next(self, picture: np.ndarray, counts: np.ndarray, shown: Iterable[Shown]) -> Doing | None:
        """What to do next for one part to look as it is shown to; nothing where that cannot be worked out from what she has seen."""
        for _box, meant, learned, makes in self._asked_for(picture, counts, shown):
            here = learned.rest(picture)
            far = self._from(learned, here)
            if (first := self._worked_out(learned, learned.part(picture), meant, makes, far)) is not None:
                return self._first(here, *first, far)
        return None

    def could_from_the_first(self, counts: np.ndarray, shown: Iterable[Shown]) -> bool:
        """Whether it could be made from how the stage began, where it cannot be from how things are by now."""
        return self.first is not None and self.next(self.first, counts, shown) is not None

    def to_find_out(self, picture: np.ndarray, counts: np.ndarray, shown: Iterable[Shown], keys: Iterable[str]) -> Doing | None:
        """What to do next to learn what her acts make of such a part; nothing where no act of hers is known to change one."""
        for _box, _meant, learned, makes in self._asked_for(picture, counts, shown):
            here = learned.rest(picture)
            far = self._from(learned, here)
            if (first := self._to_find_out(learned, makes, keys, far)) is not None:
                return self._first(here, *first, far)
        return None

    def is_foretold(self, doing: Doing, picture: np.ndarray, counts: np.ndarray, shown: Iterable[Shown]) -> bool:
        """Whether she knows what will come of an act, by how all but such a part stands."""
        return any(learned.leads(learned.rest(picture), doing) is not None for *_what, learned, _makes in self._asked_for(picture, counts, shown))

    def is_asked_for(self, picture: np.ndarray, counts: np.ndarray, shown: Iterable[Shown]) -> bool:
        """Whether there is such a part, so that what is not known of a key is asked by how the rest stands and not by how everything looks."""
        return next(iter(self._asked_for(picture, counts, shown)), None) is not None

    def _asked_for(self, picture: np.ndarray, counts: np.ndarray, shown: Iterable[Shown]) -> Iterator[tuple[Box, np.ndarray, _Learned, set[Doing]]]:
        """The parts that are not yet as they are shown to be, and that acts of hers from outside are known to change, each time in the same way. One
        of them has to have changed nothing else: the mark that a press leaves, or what goes from one place to another, changes a part too, and makes
        nothing of it."""
        if (hid := bytes(counts.tobytes())) != self._hid:
            self._hid = hid
            self._learned.clear()
        for box, meant, lies in [*shown] or self._as_before():
            learned = self._of(box, lies, counts)
            if not learned.holds or not (makes := learned.makes()) or (box, meant.tobytes()) in self.made:
                continue
            if box not in self.was_shown and not learned.made_alone:
                continue
            if learned.part(picture).shape != meant.shape:
                continue
            if (learned.part(picture) == meant).all():
                self.made.add((box, meant.tobytes()))
                continue
            self.was_shown[box] = lies
            yield box, meant, learned, makes

    def _as_before(self) -> Iterator[Shown]:
        """Where nothing has been painted yet in this stage: the part that was to be made in the last one, as it is shown now."""
        for box, lies in self.was_shown.items():
            if self.first is not None:
                times = box[2] // lies[2]
                small = self.first[lies[0]:lies[0] + lies[2], lies[1]:lies[1] + lies[3]]
                if len(np.unique(small)) > 1:
                    yield box, np.kron(small, np.ones((times, times), small.dtype)), lies

    def _of(self, box: Box, lies: Box, counts: np.ndarray) -> _Learned:
        if (learned := self._learned.get(box)) is None:
            hidden = counts.copy()
            for top, left, tall, wide in (box, lies):
                hidden[top:top + tall, left:left + wide] = True
            learned = self._learned[box] = _Learned(box, hidden)
        for number in range(learned.told, len(self.seen)):
            doing, before, after = self.seen[number]
            if before.shape != counts.shape or after.shape != counts.shape:
                # A stage of another size: nothing in it lies where it does here.
                learned.told += 1
                continue
            learned.saw(doing, before, after, in_this_stage=number >= self.earlier)
        if not learned.holds and self.earlier and not learned.afresh:
            # It goes otherwise in this stage.
            learned = self._learned[box] = _Learned(box, learned.hidden, afresh=True, told=self.earlier)
            for one in self.seen[self.earlier:]:
                learned.saw(*one)
        return learned

    @staticmethod
    def _from(learned: _Learned, here: bytes) -> dict[bytes, tuple[int, bytes, Doing | None]]:
        """How far each standing is from this one, by what she has seen and what is to be expected from it, and by what act from which it is come to."""
        far: dict[bytes, tuple[int, bytes, Doing | None]] = {here: (0, here, None)}
        ahead = deque([here])
        ever = dict.fromkeys([*(doing for did in learned.goes.values() for doing in did), *learned.alike(here)])
        while ahead:
            stood = ahead.popleft()
            for doing in ever:
                if (then := learned.leads(stood, doing)) is not None and then not in far:
                    far[then] = far[stood][0] + 1, stood, doing
                    ahead.append(then)
        return far

    @staticmethod
    def _first(here: bytes, stood: bytes, doing: Doing, far: dict[bytes, tuple[int, bytes, Doing | None]]) -> Doing:
        """The first act of the way to there, or what is to be done there where that is here."""
        while stood != here:
            _far, stood, by = far[stood]
            if by is None:
                break
            doing = by
        return doing

    @staticmethod
    def _worked_out(learned: _Learned, part: np.ndarray, meant: np.ndarray, makes: set[Doing],
                    far: dict[bytes, tuple[int, bytes, Doing | None]]) -> tuple[bytes, Doing] | None:
        """What is to be done first of all that makes the part as it is meant to be, worked out from the last back to the first. Of what can as well
        be done first as later, the nearest."""
        # A square of which it is not known may be given the act's own colour, if that is one, or be left. Where that would do she counts on it: she
        # sees then.
        can = [(stood, doing, given) for stood in far for doing in sorted(makes, key=str) if learned.fits(stood, doing) and ((given := learned.gives_there(stood, doing)) >= 0).any()]
        reached: np.ndarray = np.zeros(part.shape, bool)
        done: list[tuple[int, bytes, Doing, np.ndarray, np.ndarray]] = []
        while (left := (part != meant) & ~reached).any():
            best = None
            for stood, doing, given in can:
                gives = (given >= 0) & ~reached
                if (given[gives] != meant[gives]).any():
                    continue
                gain = int((gives & left).sum())
                if not gain:
                    continue
                open_yet = (given == NOT_KNOWN) & ~reached
                well = open_yet & (meant == given[gives][0]) if (given[gives] == given[gives][0]).all() else np.zeros(part.shape, bool)
                rank = -int((open_yet & ~well).sum()), gain, int((well & left).sum()), -far[stood][0]
                if best is None or rank > best[0]:
                    best = rank, stood, doing, gives | well, given >= 0
            if best is None:
                return None
            rank, *one = best
            done.append((rank[0], *one))
            reached |= one[2]
        return MadeOfAPart._in_turn(learned, done, far)

    @staticmethod
    def _in_turn(learned: _Learned, done: list[tuple[int, bytes, Doing, np.ndarray, np.ndarray]],
                 far: dict[bytes, tuple[int, bytes, Doing | None]]) -> tuple[bytes, Doing] | None:
        """The first of them, if all of it can be done one after the other: from where one has been done the next has to be come to."""
        left, first = dict(enumerate(done)), None
        while left:
            can = [(-sure, far[stood][0], -number) for number, (sure, stood, _doing, gives, _all) in left.items()
                   if stood in far and not any((gives & done[other][4]).any() for other in left if other > number)]
            if not can:
                return None
            _sure, stood, doing, _gives, _all = left.pop(-min(can)[2])
            first = first or (stood, doing)
            if left:
                far = MadeOfAPart._from(learned, learned.leads(stood, doing) or stood)
        return first

    @staticmethod
    def _to_find_out(learned: _Learned, makes: set[Doing], keys: Iterable[str], far: dict[bytes, tuple[int, bytes, Doing | None]]) -> tuple[bytes, Doing] | None:
        """What she has not seen come of what from which standing: the likeliest to tell her something for what it takes to get there."""
        tried: Counter[Doing] = Counter()
        went: Counter[Doing] = Counter()
        for stood, did in learned.goes.items():
            for doing, then in did.items():
                tried[doing] += 1
                went[doing] += then != stood
        best, here = None, next(iter(far))
        for stood, (steps, _by, _doing) in far.items():
            for doing in sorted(makes, key=str):
                if doing not in learned.goes.get(stood, {}) and learned.fits(stood, doing) and not (learned.gives_there(stood, doing) >= 0).any() and (best is None or 1.0 / (steps + 1) > best[0]):
                    best = 1.0 / (steps + 1), stood, doing
            # A key is the way from one place to the next, and is tried from where she has been: of what she only expects the next is guessed twice.
            # What a press does is known once it is, but one on what looks like that may do as much.
            for doing in ((key, None) for key in keys if stood == here or stood in learned.goes):
                if doing not in makes and not learned.is_known(stood, doing) and (worth := (went[doing] + 1) / (tried[doing] + 2) / (steps + 1)) > (best[0] if best else 0.0):
                    best = worth, stood, doing
        for doing in learned.alike(here):
            if not went[doing] and learned.leads(here, doing) is None and (worth := 1.0 / (tried[doing] + 2)) > (best[0] if best else 0.0):
                best = worth, here, doing
        return None if best is None else (best[1], best[2])
