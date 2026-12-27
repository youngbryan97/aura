"""What else goes when she goes: a mirror image, a twin, something led the other way or twice as far.

Each time she goes a step, some other thing may go one too: the way she went, turned about, or further. What it does at a step of hers is
the same wherever she is, so where she has to be for it to lie on a certain place can be worked out from a step or two. It hangs on which
thing is hers: with one of two in hand it may follow, and with the other keep still.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["GoesAsSheGoes"]

#: How far something goes, for each square she goes down and for each she goes across.
Goes = tuple[Fraction, Fraction]


@dataclass
class GoesAsSheGoes:
    """What has been seen of that on one stage."""

    #: By what was hers and the thing, for each side she went along: how far it went for each square of hers, and how often.
    seen: dict[tuple[Shape, Shape], tuple[Counter[Goes], Counter[Goes]]] = field(default_factory=dict)
    #: Of what thing it is known whether it goes with what was hers.
    known: set[tuple[Shape, Shape]] = field(default_factory=set)
    #: How often she went a step only to see that.
    asked: Counter[tuple[Shape, Shape]] = field(default_factory=Counter)

    def begin(self) -> None:
        self.seen.clear()
        self.known.clear()
        self.asked.clear()

    def saw(self, hers: Shape, by: Place, before: Iterable[tuple[Shape, Place]], after: Iterable[tuple[Shape, Place]]) -> bool:
        """She went ``by``, down or across; what there is one of can be told from the others in both. Whether something has been seen to go
        with her along a side for the first time."""
        if bool(by[0]) == bool(by[1]):
            return False
        new = False
        side, far = (0, by[0]) if by[0] else (1, by[1])
        stood, lies = (self._alone(things) for things in (before, after))
        for kind in stood.keys() & lies.keys() - {hers}:
            self.known.add((hers, kind))
            down, across = lies[kind][0] - stood[kind][0], lies[kind][1] - stood[kind][1]
            if (down, across) != (0, 0) or (hers, kind) in self.seen:
                goes = self.seen.setdefault((hers, kind), (Counter(), Counter()))[side]
                new |= not goes and (down, across) != (0, 0)
                goes[Fraction(down, far), Fraction(across, far)] += 1
        return new

    @staticmethod
    def _alone(things: Iterable[tuple[Shape, Place]]) -> dict[Shape, Place]:
        things = list(things)
        many = Counter(kind for kind, _at in things)
        return {kind: at for kind, at in things if many[kind] == 1}

    def those(self) -> set[Shape]:
        """What has gone as she went, with whatever was hers."""
        return {kind for (_hers, kind), sides in self.seen.items() if any(self._most(side) for side in sides)}

    def with_what(self, kind: Shape) -> list[Shape]:
        """What has been hers as it went."""
        return [hers for (hers, one), sides in self.seen.items() if one == kind and any(self._most(side) for side in sides)]

    @staticmethod
    def _most(side: Counter[Goes]) -> Goes | None:
        """How far it goes at a step along that side: what it has done most of the times it was not kept from going."""
        went = Counter({goes: often for goes, often in side.items() if goes != (0, 0)})
        return went.most_common(1)[0][0] if went and went.total() >= side[Fraction(0), Fraction(0)] else None

    def side_not_gone(self, hers: Shape, kind: Shape) -> int | None:
        """The side along which it has not been seen what it does as she goes: 0 for down and up, 1 for across."""
        sides = self.seen.get((hers, kind))
        return None if sides is None else next((number for number, side in enumerate(sides) if not side), None)

    def where_she_has_to_be(self, hers: Shape, at: Place, kind: Shape, lies: Place, to: Place) -> tuple[Place, bool] | None:
        """Where she has to go from ``at`` for it to come from where it lies to that place, and whether that takes it all the way: where it is
        known along one side only what it does, it is where it comes as near as that side takes it."""
        if (sides := self.seen.get((hers, kind))) is None:
            return None
        down, across = (self._most(side) or (Fraction(0), Fraction(0)) for side in sides)
        far = to[0] - lies[0], to[1] - lies[1]
        whole, all_the_way = down[0] * across[1] - down[1] * across[0], True
        if whole:
            goes = (far[0] * across[1] - far[1] * across[0]) / whole, (far[1] * down[0] - far[0] * down[1]) / whole
        elif not all(sides):
            known = down if down != (0, 0) else across
            along = 0 if abs(known[0]) >= abs(known[1]) else 1
            if not known[along]:
                return None
            goes = (far[along] / known[along], Fraction(0)) if known == down else (Fraction(0), far[along] / known[along])
            all_the_way = self._times(far, known) is not None
        elif (one := self._times(far, down)) is not None:
            goes = one, Fraction(0)
        elif (one := self._times(far, across)) is not None:
            goes = Fraction(0), one
        else:
            return None
        return None if any(step.denominator != 1 for step in goes) else ((at[0] + int(goes[0]), at[1] + int(goes[1])), all_the_way)

    @staticmethod
    def _times(far: Place, step: Goes) -> Fraction | None:
        """How many times that step makes up the whole way, if it does."""
        if step == (0, 0):
            return None
        times = far[0] / step[0] if step[0] else far[1] / step[1]
        return times if (step[0] * times, step[1] * times) == far else None
