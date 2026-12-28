"""Exact availability over half-open integer time intervals."""
from __future__ import annotations

from collections.abc import Iterable, Sequence

Stretch = tuple[int, int]


def joined(stretches: Iterable[Stretch]) -> list[Stretch]:
    """Canonical union, omitting empty spans and joining adjacent ones."""
    result: list[Stretch] = []
    for start, stop in sorted(stretches):
        if start >= stop:
            continue
        if result and start <= result[-1][1]:
            previous, end = result[-1]
            result[-1] = previous, max(stop, end)
        else:
            result.append((start, stop))
    return result


def intersection(first: Sequence[Stretch], second: Sequence[Stretch]) -> list[Stretch]:
    """Intersect two sorted, disjoint lists."""
    left = right = 0
    result: list[Stretch] = []
    while left < len(first) and right < len(second):
        a, b = first[left]
        c, d = second[right]
        lower, upper = max(a, c), min(b, d)
        if lower < upper:
            result.append((lower, upper))
        if b <= d:
            left += 1
        if d <= b:
            right += 1
    return result


def available_in(windows: Iterable[Stretch], permissions: Iterable[Iterable[Stretch]],
                 busy: Iterable[Stretch], *, duration: int = 0) -> list[Stretch]:
    """Intersect each participant's union of available windows and subtract the busy time."""
    left = joined(windows)
    for allowed in permissions:
        left = intersection(left, joined(allowed))
        if not left:
            return []
    if not left:
        return []
    beginning, end = left[0][0], left[-1][1]
    open_time = []
    for start, stop in joined(busy):
        if stop <= beginning:
            continue
        if start >= end:
            break
        if beginning < start:
            open_time.append((beginning, start))
        beginning = max(beginning, stop)
    if beginning < end:
        open_time.append((beginning, end))
    return [span for span in intersection(left, open_time) if span[1] - span[0] >= duration]
