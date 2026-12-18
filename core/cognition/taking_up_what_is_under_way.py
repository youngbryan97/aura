"""Taking up something already under way, whose beginning she did not see.

She knows how a thing begins: which things stand where, whose each is. What is in front of her began as that and has
gone on without her. Held against the beginning, what stands there now says most of what its history would:

- whether it could have come from that beginning at all. Things move, change and go, and none are added: each side has
  no more than it began with, and one of a kind beyond its number is one that another could have become;
- which beginning it was, where there are several (the same one seen from either side of it);
- what has not moved. A thing standing where one like it began is taken not to have moved. It may have gone and come
  back, which nothing in front of her shows, so this is held as likely and corrected by what the world does next;
- how far it has gone on: how many of each side's things stand elsewhere than they began, and how many are gone.

Nothing here knows what the things are, how they move, or that places lie on a board. A caller gives the beginnings,
what stands now, and what may become what.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["UnderWay", "how_far_it_has_gone"]

#: What stands on a place: whose it is, and its kind.
Standing = tuple[Any, Hashable]


@dataclass(frozen=True)
class UnderWay:
    """Something under way, held against how it began."""

    #: The beginnings it could have come from that most of what stands still fits, by the names they were given under:
    #: one, or several where what stands fits them alike and cannot say which it was.
    began_as: tuple[Hashable, ...]
    #: The places where what stands is what began there, whichever of those it was.
    as_they_began: frozenset[Hashable]
    #: How many of each side's things stand elsewhere than such a thing began.
    away: Mapping[Any, int]
    #: How many of each side's things are gone.
    gone: Mapping[Any, int]

    @property
    def at_its_beginning(self) -> bool:
        return not any(self.away.values()) and not any(self.gone.values())

    def seen_otherwise(self, place: Callable[[Hashable], Hashable], side: Callable[[Any], Any]) -> UnderWay:
        """The same, from where each place and each side goes by another name, as ``place`` and ``side`` give them."""
        return UnderWay(self.began_as, frozenset(map(place, self.as_they_began)),
                        {side(whose): n for whose, n in self.away.items()},
                        {side(whose): n for whose, n in self.gone.items()})

    def only_one_has_moved(self, side: Any) -> bool:
        """Whether all that has happened is one thing of ``side``'s having moved."""
        return (self.away.get(side, 0) == 1 and not any(self.gone.values())
                and not any(n for other, n in self.away.items() if other != side))


def how_far_it_has_gone(beginnings: Mapping[Hashable, Mapping[Hashable, Standing]],
                        now: Mapping[Hashable, Standing], *,
                        may_become: Callable[[Hashable], Iterable[Hashable]] = lambda _kind: (),
                        never_gone: Collection[Hashable] = ()) -> UnderWay | None:
    """``now`` held against each of ``beginnings``; None where it could have come from none of them, or where nothing
    in it stands as it began, and so nothing says it is this at all.

    ``may_become`` gives what a kind may turn into, and ``never_gone`` the kinds a side has as many of as it began
    with for as long as the thing goes on."""
    fits = {name: frozenset(place for place, standing in now.items() if began.get(place) == standing)
            for name, began in beginnings.items() if _could_have_come_of(began, now, may_become, never_gone)}
    most = max(map(len, fits.values()), default=0)
    if not most:
        return None
    best = tuple(name for name, places in fits.items() if len(places) == most)
    as_they_began = frozenset.intersection(*(fits[name] for name in best))
    began = Counter(side for side, _kind in beginnings[best[0]].values())
    standing = Counter(side for side, _kind in now.values())
    still = Counter(now[place][0] for place in fits[best[0]])
    return UnderWay(best, as_they_began, {side: standing[side] - still[side] for side in began},
                    {side: began[side] - standing[side] for side in began})


def _could_have_come_of(began: Mapping[Hashable, Standing], now: Mapping[Hashable, Standing],
                        may_become: Callable[[Hashable], Iterable[Hashable]],
                        never_gone: Collection[Hashable]) -> bool:
    """Whether each side's things now are things it began with, less those gone, some of them changed into others."""
    sides = {side for side, _kind in began.values()}
    if not {side for side, _kind in now.values()} <= sides:
        return False
    for side in sides:
        had = Counter(kind for owner, kind in began.values() if owner == side)
        has = Counter(kind for owner, kind in now.values() if owner == side)
        if any(had[kind] != has[kind] for kind in never_gone):
            return False
        missing = had - has
        if not _each_was_another(list((has - had).elements()), missing, may_become):
            return False
    return True


def _each_was_another(extra: list[Hashable], missing: Counter, may_become: Callable[[Hashable], Iterable[Hashable]]
                      ) -> bool:
    """Whether each of ``extra`` can be put down to a different one of ``missing`` that could have become it."""
    if not extra:
        return True
    return any(_each_was_another(extra[1:], missing - Counter([kind]), may_become)
               for kind in missing if missing[kind] and extra[0] in _in_the_end(kind, may_become))


def _in_the_end(kind: Hashable, may_become: Callable[[Hashable], Iterable[Hashable]]) -> set[Hashable]:
    """Everything ``kind`` may come to be, one change after another."""
    reached: set[Hashable] = set()
    waiting = [kind]
    while waiting:
        for other in may_become(waiting.pop()):
            if other not in reached:
                reached.add(other)
                waiting.append(other)
    return reached
