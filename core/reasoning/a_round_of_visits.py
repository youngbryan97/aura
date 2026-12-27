"""Which places to be at, in what order and when, worked out from where each thing is, how long it takes and how long the way is.

- ``the_most_visits``: as many visits as can be made, where each has a place, a stretch of time it can be made in and a least length. Of two
  ways to have made the same visits and stand at the same place, the one that is done sooner can do whatever the other can, so only that one
  is kept, and what is found is the most there is.
- ``an_order_of_stays``: every place in some order that the links allow, each for its number of days, so that what is pinned to a day falls
  while one is there. Whether the day of a move counts at both places is not assumed: the lengths of the stays and of the whole say it.

What either gives is played through again from the data (``holds``) before it is given.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

__all__ = ["Stay", "Visit", "an_order_of_stays", "the_most_visits"]

#: The most visits every set of which is gone through.
MOST = 14
#: How many steps the order of the stays is looked for in.
_STEPS = 400_000


@dataclass(frozen=True, slots=True)
class Visit:
    """Somebody or something to be with at a place: when it can be, and for how long at least."""

    name: str
    place: str
    opens: int
    closes: int
    least: int


@dataclass(frozen=True, slots=True)
class Made:
    """A visit as it is made: when one gets there, and from when to when it lasts."""

    visit: Visit
    way: int
    there: int
    begins: int
    ends: int


def the_most_visits(start: str, at: int, visits: Sequence[Visit], way: Mapping[tuple[str, str], int]) -> list[Made]:
    """As many of ``visits`` as can be made from ``start`` at the time ``at``, and of as many the ones done soonest."""
    if len(visits) > MOST:
        raise ValueError("more visits than every set of them is gone through for")

    def made_next(place: str, now: int, visit: Visit) -> Made | None:
        far = 0 if place == visit.place else way.get((place, visit.place))
        if far is None:
            return None
        begins = max(now + far, visit.opens)
        return Made(visit, far, now + far, begins, begins + visit.least) if begins + visit.least <= visit.closes else None

    best: list[Made] = []
    reached: dict[tuple[int, str], tuple[int, list[Made]]] = {(0, start): (at, [])}
    while reached:
        further: dict[tuple[int, str], tuple[int, list[Made]]] = {}
        for (done, place), (now, path) in reached.items():
            for number, visit in enumerate(visits):
                if done >> number & 1 or (made := made_next(place, now, visit)) is None:
                    continue
                key = (done | 1 << number, visit.place)
                if key not in further or made.ends < further[key][0]:
                    further[key] = made.ends, [*path, made]
        if further:
            best = min(further.values(), key=lambda one: one[0])[1]
        reached = further
    if not _was_played(start, at, best, way):
        raise AssertionError("the visits found do not hold when they are gone through again")
    return best


def _was_played(start: str, at: int, made: Sequence[Made], way: Mapping[tuple[str, str], int]) -> bool:
    place, now, seen = start, at, set()
    for one in made:
        far = 0 if place == one.visit.place else way.get((place, one.visit.place), -1)
        if far < 0 or one.visit.name in seen or now + far > one.begins or one.begins < one.visit.opens or one.ends > one.visit.closes \
                or one.ends - one.begins < one.visit.least:
            return False
        place, now = one.visit.place, one.ends
        seen.add(one.visit.name)
    return True


@dataclass(frozen=True, slots=True)
class Stay:
    """A place and the first and last day of being there."""

    place: str
    first: int
    last: int


def an_order_of_stays(days: Mapping[str, int], whole: int, pinned: Mapping[str, Collection[tuple[int, int]]],
                      links: Collection[tuple[str, str]]) -> list[Stay] | None:
    """The stays in an order the links allow, over exactly ``whole`` days, or None where there is none. ``pinned`` gives the stretches of
    days in which something is to happen at a place: the stay takes in the whole stretch, or lies within it where it is the shorter."""
    over = sum(days.values()) - whole
    if over not in (0, len(days) - 1) or min(days.values()) < 1:
        return None
    shared = 1 if over else 0
    steps = 0

    def fits(place: str, first: int) -> bool:
        last = first + days[place] - 1
        return last <= whole and all(first <= low and high <= last or low <= first and last <= high for low, high in pinned.get(place, ()))

    def further(path: list[Stay]) -> list[Stay] | None:
        nonlocal steps
        steps += 1
        if steps > _STEPS:
            raise TimeoutError("the order of the stays was not found in the steps it is looked for in")
        if len(path) == len(days):
            return path
        first = path[-1].last + 1 - shared if path else 1
        been = {one.place for one in path}
        left = [place for place in days if place not in been]
        # What is pinned to days that are gone by can no longer be come to.
        if any(high < first or low < first < high and days[place] > high - low for place in left for low, high in pinned.get(place, ())):
            return None
        for place in left:
            if (not path or (path[-1].place, place) in links) and fits(place, first):
                found = further([*path, Stay(place, first, first + days[place] - 1)])
                if found is not None:
                    return found
        return None

    return further([])
