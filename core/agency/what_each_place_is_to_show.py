"""What each of the places that a press turns is to show, where the picture says it and nobody tells it.

Three ways are read from the picture. Each place is to show what stands beside it. Or it is to show what that stands for, and pairs standing
elsewhere say what stands for what. Or some of them do not go together, and which these are is learned from where it has shown: all places are to
be filled, or as many as can be, with none against another. Two are alike by how they look, by their colours, by their outline or by how many pieces
they are, whichever tells the looks of a place apart.

What ended a stage is what is tried first in the next. What has been set so, and ended nothing, is not set again.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from core.agency.places_a_press_turns import (
    HIDDEN,
    LOOKS,
    ONE_PLACE,
    Box,
    PlacesThatTurn,
    Seen,
    Thing,
    box_of,
)
from core.agency.the_rules_of_a_waiting_world import Place
from core.agency.what_solved_ones_show import SolvedOnes
from core.perception.a_picture_that_waits import patches, whole_things

__all__ = ["EachPlace"]

#: Up, left, right and down: the axis, and the way along it.
WAYS = ((0, -1), (1, -1), (1, 1), (0, 1))
#: How far off, in sizes of the larger of the two, what belongs to a place may stand, and how far off in a pair the one from the other.
BESIDE, IN_A_PAIR = 2.0, 1.5
#: How many ways of being two that do not go together are taken at once, how many ways to set a board are tried, and what is looked through for one.
TOGETHER, SETTINGS, LOOKED_THROUGH = 3, 8, 60_000
#: Of how many alike there has to be one that is not, for it to stand out.
ALIKE = 3

#: By what two are compared, where what a place goes by stands, how the pairs are read: one way of telling what each is to show.
Way = tuple[Hashable, ...]
#: What each place is to show, by the number of the look.
Goal = dict[Box, int]
Sign = Callable[[np.ndarray, int, int | None], Hashable]


def _drawn(there: np.ndarray, ground: int, bare: int | None) -> np.ndarray:
    """Where something is drawn: what is not ground, nor the one colour of a place that has nothing on it, if there is more to see."""
    shows = (there != ground) & (there != HIDDEN)
    more = shows & (there != bare)
    return more if bare is not None and more.any() else shows


def _look_of(squares: Thing) -> Hashable:
    top, left = box_of(squares)[:2]
    return tuple(sorted((down - top, across - left, colour) for (down, across), colour in squares.items()))


def _cut(there: np.ndarray, drawn: np.ndarray) -> tuple[slice, slice]:
    rows, columns = np.nonzero(drawn)
    return (np.s_[int(rows.min()):int(rows.max()) + 1], np.s_[int(columns.min()):int(columns.max()) + 1]) if len(rows) else (np.s_[:0], np.s_[:0])


def _as_it_looks(there: np.ndarray, ground: int, bare: int | None) -> Hashable:
    drawn = _drawn(there, ground, bare)
    part = np.where(drawn, there, HIDDEN)[_cut(there, drawn)].astype(np.int32)
    return (*part.shape, part.tobytes())


def _colours(there: np.ndarray, ground: int, bare: int | None) -> Hashable:
    return frozenset(np.unique(there[_drawn(there, ground, bare)]).tolist())


def _outline(there: np.ndarray, ground: int, bare: int | None) -> Hashable:
    drawn = _drawn(there, ground, bare)
    part = drawn[_cut(there, drawn)]
    return (*part.shape, part.tobytes())


def _how_many(there: np.ndarray, ground: int, bare: int | None) -> Hashable:
    drawn = _drawn(there, ground, bare)
    return 0 if bare is not None and set(np.unique(there[drawn]).tolist()) <= {bare} else len([one for one in patches(np.where(drawn, 1, 0)) if one.colour == 1])


SIGNS: dict[str, Sign] = {"look": _as_it_looks, "colour": _colours, "outline": _outline, "number": _how_many}

#: Ways of standing in which two may not go together, and whether that is so only of two that look the same.
LIE: dict[str, Callable[[int, int], bool]] = {
    "in one row": lambda down, _across: down == 0, "in one column": lambda _down, across: across == 0, "side by side": lambda down, across: abs(down) + abs(across) == 1,
    "touching": lambda down, across: max(abs(down), abs(across)) == 1, "aslant": lambda down, across: abs(down) == abs(across)}
ATOMS = [(lies, same) for same in (False, True) for lies in LIE]


def _against(one: tuple[int, int, int], two: tuple[int, int, int], ways: tuple[tuple[str, bool], ...]) -> bool:
    down, across = one[0] - two[0], one[1] - two[1]
    return any(LIE[lies](down, across) and (not same or one[2] == two[2]) for lies, same in ways)


@dataclass
class EachPlace:
    """What presses turn in one world, and what it is to come to."""

    places: PlacesThatTurn = field(default_factory=PlacesThatTurn)
    solved: SolvedOnes = field(default_factory=SolvedOnes)
    ended_by: list[Way] = field(default_factory=list)
    at: Way | None = None
    #: What has been set and ended nothing, in this stage, and in what state one that stood out has been pressed.
    made: set[Hashable] = field(default_factory=set)
    stood_out: set[bytes] = field(default_factory=set)
    #: Where the one that stood out was pressed last, how often that was done, and how often it ended a stage.
    stood_out_at: Place | None = None
    #: Whether a place was to show, by a reading of the picture, what none has shown yet.
    not_shown_yet: bool = False
    #: What a stage has ended by once all was set, a key or a thing by its look; what it is that she has just done so; and what has been tried
    #: with which setting.
    handed_in_by: Hashable = None
    handing: Hashable = None
    handed_in: set[Hashable] = field(default_factory=set)
    pressed_it: int = 0
    paid: int = 0

    def ended(self) -> None:
        """A stage has ended: by the way she was at, if she was at one."""
        if self.at is not None:
            self.ended_by = [self.at, *(one for one in self.ended_by if one != self.at)]
        self.paid += self.stood_out_at is not None
        if self.handing is not None:
            self.handed_in_by = self.handing

    def begin(self) -> None:
        self.places.begin()
        self.at = None
        self.made.clear()
        self.stood_out.clear()
        self.stood_out_at = self.handing = None
        self.handed_in.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> bool:
        """Told of a press. Whether it was the first to turn a place here, where a rule is known for what the places are to show."""
        none = not self.places.turned
        self.places.pressed(at, before, after, counts, ground)
        if at != self.stood_out_at:
            self.stood_out_at = None
        return none and bool(self.places.turned and self.solved.rules)

    def next(self, picture: np.ndarray, ground: int, keys: tuple[str, ...] = (), *, by_those_done: bool = False) -> tuple[list[Place | str], str] | None:
        """The next press, for each place to show what it is to show, and what it is for. Once all is set it may have to be handed in, by a press
        on something else or by one of the ``keys``. ``by_those_done``: only as far as others that are set already show what it is to be."""
        places, self.handing = self.places, None
        if places.wavers or not places.turned and not places.begins or len(places.turned) < places.otherwise:
            return None
        sets = [boxes for boxes in places.sets(picture, ground)]
        if not sets or (by_those_done and not any(True for _way in self.solved.ways(picture, ground, places, sets))):
            return None
        if (one := next((box for box in sorted(places.turned) if (look := places.look_at(picture, box)) is not None and places.round_from(look) is None), None)) is not None:
            if len(places.looks) > LOOKS:
                return None
            return [self._on(picture, one, ground)], "what it turns to is not all known"
        self.not_shown_yet = False
        if by_those_done:
            return self._set(picture, ground, list(self.solved.ways(picture, ground, places, sets)), keys)
        ways = list(self._ways(picture, ground, sets))
        ways.sort(key=lambda one: self.ended_by.index(one[0]) if one[0] in self.ended_by else len(self.ended_by))
        if (found := self._set(picture, ground, ways, keys)) is not None:
            return found
        self.at = None
        if self.not_shown_yet and (one := next((box for box in [*sorted(places.turned), *sets[-1]] if (look := places.look_at(picture, box)) is not None
                                                and look not in places.seen_here), None)) is not None:
            return [self._on(picture, one, ground)], "it may turn to more than it did"
        return self._set(picture, ground, self._all_of_them_on(picture, sets))

    def _set(self, picture: np.ndarray, ground: int, ways: Iterable[tuple[Way, Goal]], keys: tuple[str, ...] | None = None) -> tuple[list[Place | str], str] | None:
        """The next press on the way to the first of these that has not been set and ended nothing. With ``keys`` it is handed in too."""
        places = self.places
        for way, goal in ways:
            stands = {box: look for box in goal if (look := places.look_at(picture, box)) is not None}
            name = way, tuple(sorted(goal.items()))
            if name in self.made:
                continue
            if stands == goal:
                if keys is not None and (by := self._to_hand_it_in(picture, ground, goal, keys)) is not None:
                    self.at = way
                    return [by], "all is set, and is to be handed in"
                self.made.add(name)
                continue
            for box in sorted(goal, key=lambda box: (goal[box] not in places.begins, box)):
                often = places.how_often(stands.get(box, next(iter(places.begins), 0)), goal[box])
                if often:
                    self.at = way
                    return [self._on(picture, box, ground)], f"each to show what it is to, by {way[0]}"
        return None

    def _to_hand_it_in(self, picture: np.ndarray, ground: int, goal: Goal, keys: tuple[str, ...]) -> Place | str | None:
        """What the setting is handed in by: what that was before, or else a button that does something else, a key, or what stands alone and has
        not been pressed."""
        places, stands = self.places, tuple(sorted(goal.items()))
        things = {box_of(squares): _look_of(squares) for squares in whole_things(picture, ground)}
        looks = Counter(things.values())
        by: dict[Hashable, Place | str] = {things[box]: self._on(picture, box, ground) for box in places.does_else if box in things}
        by |= dict(zip(keys, keys, strict=True))
        by |= {look: self._on(picture, box, ground) for box, look in things.items() if looks[look] == 1 and look not in by and box not in goal and box not in places.silent
               and box not in places.turned and (box[2] - box[0]) * (box[3] - box[1]) <= ONE_PLACE * picture.size}
        if self.handed_in_by is not None:
            by = {self.handed_in_by: by[self.handed_in_by]} if self.handed_in_by in by else {}
        for what, how in list(by.items())[:ALIKE]:
            if (stands, what) not in self.handed_in:
                self.handed_in.add((stands, what))
                self.handing = what
                return how
        return None

    @staticmethod
    def _on(picture: np.ndarray, box: Box, ground: int) -> Place:
        """The square of its own that lies nearest to the middle of a place."""
        middle = (box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2
        own = [(down, across) for down in range(box[0], box[2]) for across in range(box[1], box[3])]
        return min(own, key=lambda at: (picture[at] == ground, (at[0] - middle[0]) ** 2 + (at[1] - middle[1]) ** 2, at))

    def _ways(self, picture: np.ndarray, ground: int, sets: list[list[Box]]) -> Iterator[tuple[Way, Goal]]:
        yield from self.solved.ways(picture, ground, self.places, sets)
        yield from self._by_what_does_not_go_together(picture, ground, sets)
        yield from self._by_what_stands_beside(picture, ground, sets)

    # -- what stands beside, and what stands for what --------------------------------------------------------------------------------------

    def _by_what_stands_beside(self, picture: np.ndarray, ground: int, sets: list[list[Box]]) -> Iterator[tuple[Way, Goal]]:
        places = self.places
        things = {box_of(squares): squares for squares in whole_things(picture, ground)}
        pairs: list[tuple[Way, Goal]] = []
        for number, boxes in enumerate(sets):
            look = next((look for box in boxes if (look := places.look_at(picture, box)) is not None and places.round_from(look) is not None), None)
            if look is None:
                continue
            can = places.round_from(look) or []
            bare = self._bare(ground)
            others = {box: squares for box, squares in things.items() if box not in boxes}
            for sign, tells in SIGNS.items():
                shows = {tells(places.looks[one], ground, bare): one for one in reversed(can)}
                if len(shows) < len(can):
                    continue
                for way in WAYS:
                    beside = {box: self._beside(box, way, others, set(boxes), whole=sign == "number") for box in boxes}
                    if not all(beside.values()):
                        continue
                    asked = {box: tells(self._drawn_out(theirs, others, picture, ground), ground, None) for box, theirs in beside.items()}
                    if all(one in shows for one in asked.values()):
                        yield (f"what stands beside it: its {sign}", way, number), {box: shows[one] for box, one in asked.items()}
                    taken = {one for theirs in beside.values() for one in theirs}
                    for how, means in self._what_stands_for_what({box: one for box, one in others.items() if box not in taken}, picture, ground, tells, set(asked.values())):
                        if all(means[one] in shows for one in asked.values()):
                            pairs.append(((f"what that stands for: its {sign}", way, number, how), {box: shows[means[one]] for box, one in asked.items()}))
                        else:
                            self.not_shown_yet = True
        yield from pairs

    def _bare(self, ground: int) -> int | None:
        """The one colour of a place with nothing on it, where that is of one colour."""
        for one in self.places.begins:
            if one < len(self.places.looks) and len(colours := np.unique(self.places.looks[one])) == 1 and int(colours[0]) not in (ground, HIDDEN):
                return int(colours[0])
        return None

    @staticmethod
    def _beside(box: Box, way: tuple[int, int], others: dict[Box, Thing], places: set[Box], *, whole: bool) -> list[Box]:
        """What stands nearest to a place that way, in line with it, with no other place between. ``whole``: all that stands close together there."""
        axis, sense = way

        def off(one: Box) -> int:
            return one[axis] - box[axis + 2] if sense > 0 else box[axis] - one[axis + 2]

        def in_line(one: Box) -> bool:
            return one[1 - axis] < box[3 - axis] and box[1 - axis] < one[3 - axis] and off(one) >= 0

        near = sorted((off(one), one) for one in others if in_line(one))
        if not near or any(in_line(one) and off(one) < near[0][0] for one in places if one != box):
            return []
        first = near[0][1]
        size = max(box[2] - box[0], box[3] - box[1], first[2] - first[0], first[3] - first[1])
        if near[0][0] > BESIDE * size:
            return []
        found = [first]
        for _off, one in near[1:] if whole else ():
            close = max(one[2] - one[0], one[3] - one[1], 2) + 1
            if any(max(one[0] - two[2], two[0] - one[2]) < close and max(one[1] - two[3], two[1] - one[3]) < close for two in found):
                found.append(one)
        return found

    @staticmethod
    def _drawn_out(boxes: list[Box], things: dict[Box, Thing], _picture: np.ndarray, ground: int) -> np.ndarray:
        """The things alone, on the ground."""
        top, left, low, right = min(box[0] for box in boxes), min(box[1] for box in boxes), max(box[2] for box in boxes), max(box[3] for box in boxes)
        there = np.full((low - top, right - left), ground, np.int32)
        for box in boxes:
            for (down, across), colour in things[box].items():
                there[down - top, across - left] = colour
        return there

    def _what_stands_for_what(self, others: dict[Box, Thing], picture: np.ndarray, ground: int, tells: Sign,
                              asked: set[Hashable]) -> Iterator[tuple[Hashable, dict[Hashable, Hashable]]]:
        """What pairs say that stand elsewhere: the one asked for, and what stands beside it, or beyond a sign that is the same in every pair."""
        sign = {box: tells(self._drawn_out([box], others, picture, ground), ground, None) for box in others}
        firsts = [box for box, one in sign.items() if one in asked]
        if {sign[box] for box in firsts} < asked:
            return
        for way in ((1, 1), (0, 1), (1, -1), (0, -1)):
            axis, sense = way
            for over in (0, 1):
                means: dict[Hashable, set[Hashable]] = {}
                for box in firsts:
                    near = sorted((one[axis] - box[axis + 2] if sense > 0 else box[axis] - one[axis + 2], one) for one in others
                                  if one[1 - axis] < box[3 - axis] and box[1 - axis] < one[3 - axis])
                    near = [(off, one) for off, one in near if off >= 0]
                    last = box
                    if len(near) <= over:
                        continue
                    steps = [one for _off, one in near[:over + 1]]
                    for one in steps:
                        gap = one[axis] - last[axis + 2] if sense > 0 else last[axis] - one[axis + 2]
                        if gap >= IN_A_PAIR * max(one[2] - one[0], one[3] - one[1], last[2] - last[0], last[3] - last[1]):
                            break
                        last = one
                    else:
                        means.setdefault(sign[box], set()).add(sign[steps[-1]])
                if means.keys() >= asked and all(len(one) == 1 for one in means.values()):
                    yield (way, over), {one: next(iter(two)) for one, two in means.items()}

    # -- what does not go together ---------------------------------------------------------------------------------------------------------

    def _by_what_does_not_go_together(self, picture: np.ndarray, ground: int, sets: list[list[Box]]) -> Iterator[tuple[Way, Goal]]:
        places = self.places
        if not places.against or not any(against for _stood, against in places.stood):
            return
        board = places.board(picture, ground)
        turn = {box for boxes in sets for box in boxes} & {box for _where, _look, box in board}
        looks = [look for look in places.onward if look not in places.begins]
        bare = next(iter(places.begins), None)
        fixed = [(*where, look) for where, look, box in board if box not in turn and look != bare]
        free = [(where, box) for where, _look, box in board if box in turn]
        for ways in self._that_fit(places.stood, places.begins):
            for number, setting in enumerate(_settings([where for where, _box in free], looks, fixed, ways)):
                if number == SETTINGS:
                    break
                yield ("what does not go together", ways), {box: setting.get(where, bare if bare is not None else 0) for where, box in free}

    @staticmethod
    def _that_fit(stood: list[Seen], begins: set[int]) -> Iterator[tuple[tuple[str, bool], ...]]:
        """What two that do not go together have in common, by all that has shown so far: of the readings that fit, the shortest, and of those the ones
        first that leave the least room."""
        filled = [([one for one in all_of_them if one[2] not in begins], against) for all_of_them, against in stood]
        for many in range(1, TOGETHER + 1):
            for ways in combinations(ATOMS, many):
                if all({one[:2] for one in there if any(two != one and _against(one, two, ways) for two in there)} == against for there, against in filled):
                    yield ways

    # -- nothing is known of them yet ------------------------------------------------------------------------------------------------------

    def _all_of_them_on(self, picture: np.ndarray, sets: list[list[Box]]) -> Iterator[tuple[Way, Goal]]:
        """Each of them turned to what follows on how it began. What several of them do to one another shows then."""
        places = self.places
        if places.against or len(places.begins) != 1:
            return
        first = next(iter(places.begins))
        those = [box for box in sets[0] if box in places.turned or places.look_at(picture, box) == first]
        for look in dict.fromkeys(self.places.round_from(first) or []):
            if look != first:
                yield ("all of them alike", look), dict.fromkeys(those, look)

    # -- one that stands out ---------------------------------------------------------------------------------------------------------------

    def the_one_unlike_the_rest(self, picture: np.ndarray, ground: int) -> tuple[list[Place], str] | None:
        """Of things of one size, the one that is drawn otherwise than all the others."""
        if self.pressed_it >= ALIKE * (1 + self.paid) or (now := picture.tobytes()) in self.stood_out:
            return None
        by_size: dict[tuple[int, int], dict[Box, Hashable]] = {}
        for squares in whole_things(picture, ground):
            box = box_of(squares)
            by_size.setdefault((box[2] - box[0], box[3] - box[1]), {})[box] = _look_of(squares)
        for there in by_size.values():
            looks = Counter(there.values())
            alone = [box for box, look in there.items() if looks[look] == 1]
            if len(looks) == 2 and len(alone) == 1 and len(there) > ALIKE:
                self.stood_out.add(now)
                self.pressed_it += 1
                self.stood_out_at = self._on(picture, alone[0], ground)
                return [self.stood_out_at], "the one that is not like the rest"
        return None


def _settings(free: list[tuple[int, int]], looks: list[int], fixed: list[tuple[int, int, int]], ways: tuple[tuple[str, bool], ...]) -> Iterator[dict[tuple[int, int], int]]:
    """How the places can stand with none against another, and with as many of them filled as can be."""
    can = {where: [look for look in looks if not any(_against((*where, look), one, ways) for one in fixed)] for where in free}
    best, found, seen = 0, [], 0

    def go(left: list[tuple[int, int]], there: dict[tuple[int, int], int], may: dict[tuple[int, int], list[int]]) -> None:
        nonlocal best, found, seen
        seen += 1
        if seen > LOOKED_THROUGH or len(there) + sum(bool(may[one]) for one in left) < max(best, 1) or (len(there) + len(left) == best and len(found) >= SETTINGS):
            return
        if not left:
            if len(there) > best:
                best, found = len(there), []
            if len(found) < SETTINGS:
                found.append(dict(there))
            return
        one = min(left, key=lambda where: (len(may[where]) or len(looks) + 1, where))
        rest = [where for where in left if where != one]
        for look in may[one]:
            then = {where: [other for other in may[where] if not _against((*where, other), (*one, look), ways)] for where in rest}
            go(rest, {**there, one: look}, then)
        go(rest, there, may)

    go(sorted(free), {}, can)
    yield from found
