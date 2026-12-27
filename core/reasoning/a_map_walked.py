"""Where one is on a map of points after going from point to point, and what was met there before.

On a map in the plane each way to go is the same stretch wherever one is, so a place is the sum of the ways gone. On a ring a place is a
number counted round. What is met at a place is kept with it: come back to the place by any way, and it is there again. Somebody who is put
down at a place nobody can say the whereabouts of goes on in a map of their own, and the two maps are laid together as soon as one thing
is met on both.
"""
from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["DoesNotFitError", "MapWalked", "Place"]

Way = tuple[int, int]


class DoesNotFitError(Exception):
    """Two things were met at one place, or one thing at two: the map was not understood."""


@dataclass(frozen=True, slots=True)
class Place:
    sheet: int
    at: Way


@dataclass(slots=True)
class MapWalked:
    """``round`` is how many points a ring has, None for a map in the plane."""

    round: int | None = None
    here: Place = Place(0, (0, 0))
    met: dict[Place, str] = field(default_factory=dict)
    named: dict[str, Place] = field(default_factory=dict)
    sheets: int = 1

    def _place(self, sheet: int, across: int, up: int) -> Place:
        return Place(sheet, (across, up) if self.round is None else (across % self.round, 0))

    def go(self, way: Way, times: int = 1) -> None:
        self.here = self._place(self.here.sheet, self.here.at[0] + way[0] * times, self.here.at[1] + way[1] * times)

    def put_down(self, name: str = "") -> None:
        """Somewhere, and nobody says where."""
        self.here = self._place(self.sheets, 0, 0)
        self.sheets += 1
        if name:
            self.named[name] = self.here

    def meets(self, thing: str) -> None:
        if (known := self.met.get(self.here)) is not None and known != thing:
            raise DoesNotFitError(thing)
        before = self.place_of(thing)
        if before is not None and before != self.here:
            if before.sheet == self.here.sheet:
                raise DoesNotFitError(thing)
            self._lay_together(before)
        self.met[self.here] = thing

    def place_of(self, thing: str) -> Place | None:
        return next((place for place, one in self.met.items() if one == thing), None)

    def _lay_together(self, before: Place) -> None:
        """Take what was met since one was put down over to the map ``before`` is on, where one now is."""
        sheet, by = self.here.sheet, (before.at[0] - self.here.at[0], before.at[1] - self.here.at[1])

        def moved(place: Place) -> Place:
            return self._place(before.sheet, place.at[0] + by[0], place.at[1] + by[1]) if place.sheet == sheet else place

        laid: dict[Place, str] = {}
        for place, thing in self.met.items():
            if laid.setdefault(moved(place), thing) != thing:
                raise DoesNotFitError(thing)
        self.met, self.named, self.here = laid, {name: moved(place) for name, place in self.named.items()}, moved(self.here)

    def found(self) -> str | None:
        """What is known to be where one is."""
        return self.met.get(self.here)
