"""Things that a press somewhere else sends a step: a knob on a rail with a button at either end, a weight on a line, a row that
is shifted from its side.

What is pressed stays as it is and says by where it lies what it sends, since several are often drawn alike. One press at each
tells her which thing it sends and how far, and from then on she has no need to try: how many presses bring the thing to a place
is a sum. Where it is to stand is what it stood level with as an earlier stage ended, or else what lies beside its line.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape
from core.perception.a_picture_that_waits import Change, Patch, Together, patches

__all__ = ["Sending"]

#: How far the middles of two things may be apart along the line for the one to be level with the other.
LEVEL = 0.75
#: The most of the picture that one sent, one pressed or one it is level with covers.
LARGEST = 0.125
#: How many of its own lengths from a thing's line a place it may be wanted at lies at the most.
BESIDE = 2

#: A place she presses, by the kind of piece there and where that lies.
Button = tuple[tuple[Any, ...], Place]
#: What a thing stood level with: the kind of piece, and how far to the side of its line that lay.
Level = tuple[tuple[Any, ...], float]


@dataclass
class Sent:
    """A thing that is sent, where it is, and what sends it by which step."""

    shape: Shape
    at: Place
    by: dict[Button, Place] = field(default_factory=dict)

    @property
    def middle(self) -> tuple[float, float]:
        return self.at[0] + (self.shape.tall - 1) / 2, self.at[1] + (self.shape.wide - 1) / 2

    def line(self) -> int | None:
        """0 where it goes up and down, 1 where it goes from side to side, None where it does both or nothing is known of it."""
        lines = {0 if step[0] else 1 for step in self.by.values() if not (step[0] and step[1])}
        return lines.pop() if len(lines) == 1 else None


def _middle(patch: Patch) -> tuple[float, float]:
    return patch.top + (patch.mask.shape[0] - 1) / 2, patch.left + (patch.mask.shape[1] - 1) / 2


@dataclass
class Sending:
    """What presses send in one world."""

    sent: list[Sent] = field(default_factory=list)
    #: What has been pressed in this stage, and the kinds of piece that have sent something in any.
    pressed_here: set[Button] = field(default_factory=set)
    kinds: set[tuple[Any, ...]] = field(default_factory=set)
    #: How often a kind of piece has sent a thing how far. Once may be anything, twice the same is what it does.
    seen: Counter[Any] = field(default_factory=Counter)
    #: What things stood level with as stages ended: only what held at every end.
    level_with: set[Level] | None = None
    #: How things have stood that nothing came of.
    stood: set[tuple[Place, ...]] = field(default_factory=set)

    def begin(self) -> None:
        self.sent.clear()
        self.pressed_here.clear()
        self.stood.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        """What a press sent, if it sent one thing and left what was pressed as it is."""
        on = _piece_at(before, at)
        if on is None or on.size > LARGEST * before.size:
            return
        button = on.kind, (on.top, on.left)
        self.pressed_here.add(button)
        went = _without_what_was_gone_over(change.went)
        if len(went) != 1 or not (after[on.places] == on.colour).all():
            return
        thing = went[0]
        if len(thing.drawn) > LARGEST * before.size or at in thing.drawn:
            return
        shape, was = Shape.of(thing.drawn)
        one = next((one for one in self.sent if one.shape == shape and one.at == was), None)
        if one is None:
            one = Sent(shape, was)
            self.sent.append(one)
        one.at = was[0] + thing.by[0], was[1] + thing.by[1]
        if max(abs(one.middle[0] - at[0]), abs(one.middle[1] - at[1])) <= max(shape.tall, shape.wide):
            # It came to the press: that is no step it was sent.
            return
        one.by[button] = thing.by
        self.seen[on.kind, shape, abs(thing.by[0]) + abs(thing.by[1])] += 1
        self.kinds |= {kind for (kind, _shape, _far), often in self.seen.items() if often > 1}

    def ended(self, at: Place, before: np.ndarray) -> None:
        """A stage has ended by a press there: what each stood level with is what they are to stand level with."""
        on = _piece_at(before, at)
        if on is None or not self.sent:
            return
        button = on.kind, (on.top, on.left)
        last = next((one for one in self.sent if button in one.by), None)
        if last is None:
            return
        last.at = last.at[0] + last.by[button][0], last.at[1] + last.by[button][1]
        for one in self.sent:
            if (line := one.line()) is None:
                continue
            level = {(patch.kind, aside) for patch, along, aside in self._beside(one, line, before) if abs(along) <= LEVEL}
            if level:
                self.level_with = level if self.level_with is None else self.level_with & level or self.level_with

    def next(self, picture: np.ndarray) -> tuple[list[Place], str] | None:
        """The presses that bring everything that is sent to where it may be wanted, or one that shows what another button sends."""
        if not self.kinds:
            return None
        for patch in patches(picture, [kind[0] for kind in self.kinds]):
            if patch.kind in self.kinds and (patch.kind, (patch.top, patch.left)) not in self.pressed_here:
                return [patch.middle], "what this one sends is not known"
        ways = [list(self._presses(one, picture)) for one in self.sent]
        if not ways or not all(ways):
            return None
        for turn in range(max(map(len, ways), default=0)):
            chosen = [way[min(turn, len(way) - 1)] for way in ways]
            stand = tuple(to for to, _presses in chosen)
            presses = [press for _to, where in chosen for press in where]
            if stand in self.stood:
                continue
            self.stood.add(stand)
            if presses:
                return presses, f"{len(self.sent)} things sent to where they may belong"
        return None

    def _beside(self, one: Sent, line: int, picture: np.ndarray) -> Iterator[tuple[Patch, float, float]]:
        """The pieces near its line that are not sent themselves and send nothing: how far along from it, and how far aside."""
        middle, own = one.middle, max(one.shape.tall, one.shape.wide)
        taken = {place for other in self.sent for place in other.shape.squares(other.at)}
        for patch in patches(picture):
            if patch.size > LARGEST * picture.size or patch.kind in self.kinds or patch.middle in taken:
                continue
            where = _middle(patch)
            along, aside = where[line] - middle[line], where[1 - line] - middle[1 - line]
            if 0 < abs(aside) <= BESIDE * own:
                yield patch, along, aside

    def _presses(self, one: Sent, picture: np.ndarray) -> Iterator[tuple[Place, list[Place]]]:
        """Where it may be wanted, the likeliest first, and the presses that bring it there."""
        if (line := one.line()) is None:
            return
        beside = list(self._beside(one, line, picture))
        known = [found for found in beside if self.level_with and (found[0].kind, found[2]) in self.level_with]
        for _patch, along, _aside in sorted(known or beside, key=lambda found: (abs(found[2]), abs(found[1]))):
            for button, step in one.by.items():
                if (where := _press_on(button, picture)) is None:
                    continue
                many = along / step[line]
                if many > -LEVEL / abs(step[line]) and abs(many - round(many)) * abs(step[line]) <= LEVEL:
                    times = round(many)
                    yield (one.at[0] + times * step[0], one.at[1] + times * step[1]), [where] * times
                    break


def _without_what_was_gone_over(went: Sequence[Together]) -> list[Together]:
    """What went, without the rails. A knob in the middle of its rail has as much of it on the one side before a step as on the other after it,
    and that much seems to have gone the other way. The two have then traded places, and the smaller is the one that went."""
    lay = [(set(one.drawn), {(down + one.by[0], across + one.by[1]) for down, across in one.drawn}) for one in went]
    return [one for one, (was, now) in zip(went, lay, strict=True)
            if not any(len(small_was) < len(was) and small_was <= now and small_now <= was for small_was, small_now in lay)]


def _piece_at(picture: np.ndarray, at: Place) -> Patch | None:
    return next((patch for patch in patches(picture, [int(picture[at])]) if at in set(zip(*map(np.ndarray.tolist, patch.places), strict=True))), None)


def _press_on(button: Button, picture: np.ndarray) -> Place | None:
    """Where to press it, or nothing where it is no longer there."""
    kind, corner = button
    return next((patch.middle for patch in patches(picture, [kind[0]]) if patch.kind == kind and (patch.top, patch.left) == corner), None)
