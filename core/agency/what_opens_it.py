"""What has to be taken before a thing lets her in that keeps her out otherwise.

Each time a thing keeps her out or lets her in, it is noted how things stood with what can be taken: one of a kind taken, none of it
left, or more of it taken than of the thing itself she has gone through, as where each uses one up. What was so every time it let
her in, and not when it kept her out, is what opens it: a way out that waits for every coin is open where there never was one.
Where the one opens the other, the same two in another colour are taken
to go together the same way, until they show otherwise.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterable

    from core.agency.the_rules_of_a_waiting_world import Shape

__all__ = ["ALL", "ONE", "SPARE", "Need", "Taken", "WhatOpensThem"]

ONE, ALL, SPARE = "one", "all", "spare"


class Need(NamedTuple):
    """One of the kind taken, none of them left, or more of them taken than of what it is to open."""

    how: str
    kind: Shape


@dataclass(frozen=True)
class Taken:
    """How many of each kind she has taken on this stage, and how many there still are."""

    got: Counter[Shape] = field(default_factory=Counter)
    left: Counter[Shape] = field(default_factory=Counter)
    #: The colours she had then.
    looking: frozenset[int] = frozenset()

    def for_opening(self, what: Shape, of: Iterable[Shape] | None = None) -> frozenset[Need]:
        """What of all that might open a thing is so, ``of`` the kinds that can be taken or only of those she has taken."""
        of = [kind for kind, many in self.got.items() if many > 0] if of is None else of
        kinds = [kind for kind in of if kind != what]
        return frozenset([*(Need(ONE, kind) for kind in kinds if self.got[kind] > 0), *(Need(ALL, kind) for kind in kinds if self.left[kind] <= 0),
                          *(Need(SPARE, kind) for kind in kinds if self.got[kind] > self.got[what])])

    def and_so(self, kinds: Counter[Shape]) -> Taken:
        """The same with so many more of them taken."""
        return Taken(self.got + kinds, Counter({kind: many - kinds[kind] for kind, many in self.left.items()}), self.looking)


@dataclass
class _Met:
    """How things stood each time a kind of thing let her in, and each time it kept her out."""

    let_in: list[Taken] = field(default_factory=list)
    kept_out: list[Taken] = field(default_factory=list)

    def opened_by(self, kind: Shape, of: Iterable[Shape]) -> frozenset[Need]:
        """What she had taken each time it let her in and not each time it kept her out, and where that does not tell the two apart,
        what there was none of; or nothing."""
        return self._tells(kind, None) or self._tells(kind, of)

    def _goes_by_her_colours(self) -> bool:
        """Whether she was in other colours each time it let her in than each time it kept her out. That tells the two apart already, and
        what else there was between them had nothing to do with it as far as is known."""
        let_in, kept_out = {taken.looking for taken in self.let_in}, {taken.looking for taken in self.kept_out}
        return let_in.isdisjoint(kept_out)

    def _tells(self, kind: Shape, of: Iterable[Shape] | None) -> frozenset[Need]:
        if not self.let_in or not self.kept_out or self._goes_by_her_colours():
            return frozenset()
        always = frozenset.intersection(*(taken.for_opening(kind, of) for taken in self.let_in))
        out = [taken.for_opening(kind, of) for taken in self.kept_out]
        tells = frozenset(need for need in always if any(need not in had for had in out))
        return tells if not any(tells <= had for had in out) else frozenset()


def _in_the_colours_of(kind: Shape, one: Shape, other: Shape) -> Shape | None:
    """The kind with each colour that ``one`` has changed for the one that ``other`` has there, or None where that is not one change."""
    if one.outline != other.outline:
        return None
    change: dict[int, int] = {}
    for (_place, was), (_same, now) in zip(sorted(one.drawn), sorted(other.drawn), strict=True):
        if change.setdefault(was, now) != now:
            return None
    return type(kind)(tuple((place, change.get(colour, colour)) for place, colour in kind.drawn))


@dataclass
class WhatOpensThem:
    """What she has seen of it, for every kind of thing that has let her in or kept her out."""

    met: dict[Shape, _Met] = field(default_factory=lambda: defaultdict(_Met))
    #: The kinds of thing there have been: nothing opens by what has never been seen.
    seen: set[Shape] = field(default_factory=set)
    #: The kinds she has taken one of.
    can_be_taken: set[Shape] = field(default_factory=set)
    _opened: dict[Shape, frozenset[Need]] = field(default_factory=dict)

    def there_are(self, taken: Taken) -> None:
        """What there is now, and what of it she has taken."""
        got = {kind for kind, many in taken.got.items() if many > 0}
        if not (self.seen >= taken.left.keys() and self.can_be_taken >= got):
            self.seen.update(taken.left)
            self.can_be_taken |= got
            self._opened.clear()

    def let_her_in(self, kind: Shape, taken: Taken) -> None:
        self.met[kind].let_in.append(taken)
        self._opened.clear()

    def kept_her_out(self, kind: Shape, taken: Taken) -> None:
        self.met[kind].kept_out.append(taken)
        self._opened.clear()

    def opened_by(self, kind: Shape) -> frozenset[Need]:
        """What has to be so for the kind to let her in, as seen, or as the same two have done in other colours."""
        if kind not in self._opened:
            self._opened[kind] = self._what_opens(kind)
        return self._opened[kind]

    def _what_opens(self, kind: Shape) -> frozenset[Need]:
        own = self.met.get(kind)
        if own is not None and own.let_in and own.kept_out:
            return own.opened_by(kind, self.can_be_taken)
        for one, met in list(self.met.items()):
            if one == kind or not (needs := met.opened_by(one, self.can_be_taken)):
                continue
            there = frozenset(Need(need.how, what) for need in needs if (what := _in_the_colours_of(need.kind, one, kind)) is not None)
            if len(there) < len(needs) or there == needs or not self.seen.issuperset(need.kind for need in there):
                continue
            of = self.can_be_taken | {need.kind for need in there}
            if own is None or not (any(there <= taken.for_opening(kind, of) for taken in own.kept_out)
                                   or any(not there <= taken.for_opening(kind, of) for taken in own.let_in)):
                return there
        return frozenset()

    def lets_in(self, kind: Shape, taken: Taken) -> bool | None:
        """Whether the kind lets her in with what she has: yes, no, or not known by this. In colours she was not in any time it kept her out
        it may be those that it goes by."""
        if not (needs := self.opened_by(kind)):
            return None
        if needs <= taken.for_opening(kind, {need.kind for need in needs}):
            return True
        own = self.met.get(kind)
        in_other_colours = own is not None and own.kept_out and all(taken.looking != had.looking for had in own.kept_out)
        return None if in_other_colours else False

    def may_have_changed(self, kind: Shape, taken: Taken) -> bool:
        """Whether something is so that was not each time the kind kept her out."""
        own = self.met.get(kind)
        if own is None or not own.kept_out:
            return False
        has = taken.for_opening(kind, self.can_be_taken)
        return not any(has <= had.for_opening(kind, self.can_be_taken) for had in own.kept_out)
