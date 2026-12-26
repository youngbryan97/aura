"""What else a thing becomes at a key that takes it nowhere.

The key may turn it. It may also make it longer by a part, or shorter again, or open what was shut: then the thing has several forms, and
the key goes from one to the next until they come round. Which it is shows in the thing alone, as it was and as it is after the key, and
two things may differ in it. So it is kept for each thing, and is taken as known once a form has come up that was there before.

Nothing here knows a game.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["OtherForms"]


@dataclass
class _Forms:
    """The forms of one thing in the order they came, and whether they have come round."""

    seen: list[Shape]
    round: bool = False

    def where(self, shape: Shape) -> int | None:
        return next((number for number, one in enumerate(self.seen) if one.outline == shape.outline), None)


@dataclass
class OtherForms:
    """What the key that takes a thing nowhere has made of each."""

    forms: list[_Forms] = field(default_factory=list)
    #: Outlines that the key has turned, or left as they are.
    turned: set[frozenset[Place]] = field(default_factory=set)

    def _of(self, shape: Shape) -> _Forms | None:
        return next((one for one in self.forms if one.where(shape) is not None), None)

    def saw(self, was: Shape, now: Shape) -> None:
        """The key was used on a thing that looked like the one, and it looks like the other now."""
        kept = self._of(was)
        ways = {one.outline for one in was.turned()[:4]}
        if kept is None and now.outline in ways:
            self.turned |= ways
            return
        if kept is None:
            kept = _Forms([was])
            self.forms.append(kept)
        if kept.where(now) is None:
            kept.seen.append(now)
        else:
            kept.round = True

    def known(self, shape: Shape) -> bool:
        """Whether it is known of a thing what the key makes of it."""
        kept = self._of(shape)
        return shape.outline in self.turned if kept is None else kept.round

    def ways(self, shape: Shape, turns: bool) -> list[Shape]:
        """How a thing can come to look by the key, as it is now first, and then what is nearest to that."""
        kept = self._of(shape)
        if kept is None:
            return shape.turned()[:4 if turns else 1]
        now = kept.where(shape) or 0
        others = sorted((number for number in range(len(kept.seen)) if number != now), key=lambda number: abs(number - now))
        return [shape, *(kept.seen[number] for number in others)]

    def many(self, shape: Shape) -> bool:
        """Whether a thing has forms that are more than turns of it."""
        return self._of(shape) is not None
