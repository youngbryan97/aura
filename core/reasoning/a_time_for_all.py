"""When everyone can be at one meeting, where each keeps a diary and some give way or set a limit.

A diary holds, for each day, the minutes a person is taken, by their own clock. What they allow or ask is a rule put to one meeting on one
day: "at most ten minutes missed", "over by four", "ten free minutes before it". A meeting is possible where every rule of every person
passes, and the ones of the greatest length are found by trying each start and end.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

__all__ = ["Diary", "longest_for_all"]

#: A rule is given the day and the first and last minute of a meeting by a person's own clock.
Rule = Callable[[str, int, int], bool]
Span = tuple[int, int]


@dataclass(slots=True)
class Diary:
    """One person's hours and what is taken in them. ``ahead`` is by how many minutes their clock is ahead of the others'."""

    day_starts: int
    day_ends: int
    taken: Mapping[str, Sequence[Span]]
    ahead: int = 0
    #: The hours a meeting may lie in, where somebody will stay longer or come earlier for it.
    from_: int | None = None
    until: int | None = None
    let_go: list[Callable[[str, Span], Iterable[Span]]] = field(default_factory=list)
    rules: list[Rule] = field(default_factory=list)
    #: Minutes of a meeting that may be missed: anywhere in it, at its start and at its end.
    may_miss: int = 0
    may_miss_first: int = 0
    may_miss_last: int = 0
    #: Free minutes that are wanted right before and right after.
    before: int = 0
    after: int = 0

    def busy(self, day: str) -> list[Span]:
        """What stays taken on a day once everything that can give way has."""
        spans = list(self.taken.get(day, ()))
        for giving in self.let_go:
            spans = [left for span in spans for left in giving(day, span) if left[1] > left[0]]
        return spans

    def can(self, day: str, busy: Sequence[Span], start: int, end: int) -> bool:
        start, end = start + self.ahead, end + self.ahead
        opens = self.day_starts if self.from_ is None else self.from_
        shuts = self.day_ends if self.until is None else self.until
        if not all(rule(day, start, end) for rule in self.rules):
            return False
        if self.before and (start - self.before < self.day_starts or _overlap(busy, start - self.before, start)):
            return False
        if self.after and (end + self.after > self.day_ends or _overlap(busy, end, end + self.after)):
            return False
        missed = [*busy, (0, opens), (shuts, max(shuts, end))]
        first, last = min(start + self.may_miss_first, end), max(end - self.may_miss_last, start)
        return _overlap(missed, first, last) <= self.may_miss


def _overlap(busy: Sequence[Span], start: int, end: int) -> int:
    """How many minutes from ``start`` to ``end`` are taken, each counted once."""
    total, reached = 0, start
    for one, other in sorted(busy):
        one, other = max(one, reached), min(other, end)
        if other > one:
            total += other - one
            reached = other
    return total


def longest_for_all(diaries: Sequence[Diary], days: Sequence[str], starts_every: int, *, grain: int = 5) -> tuple[int, list[tuple[str, int]]]:
    """The greatest length a meeting can have, with every day and minute at which one of that length can start."""
    best: int = 0
    found: list[tuple[str, int]] = []
    first = min((one.day_starts if one.from_ is None else one.from_) - one.ahead for one in diaries) - max(one.may_miss + one.may_miss_first for one in diaries)
    last = max((one.day_ends if one.until is None else one.until) - one.ahead for one in diaries) + max(one.may_miss + one.may_miss_last for one in diaries)
    for day in days:
        busy = [one.busy(day) for one in diaries]
        for start in range(-(-max(first, 0) // starts_every) * starts_every, last, starts_every):
            for end in range(last, start + max(best, grain) - 1, -grain):
                if all(one.can(day, taken, start, end) for one, taken in zip(diaries, busy, strict=True)):
                    if end - start > best:
                        best, found = end - start, []
                    found.append((day, start))
                    break
    return best, found
