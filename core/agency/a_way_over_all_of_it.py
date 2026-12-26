"""One way that comes to every place that is wanted, where the places behind her are closed to her.

``over_all_of_it`` comes once to every place there is: a Hamiltonian path, looked for from where she stands.

At each step the place with the fewest ways on is taken first (Warnsdorff, 1823), and a way is given up as soon as some of what is left
can no longer be come to, or more than one place of it has only one way in.

``onto_them_all`` is for one with a tail, which goes on behind her and may grow by what she takes: the fewest keys that bring her onto
all of what is wanted, never onto her own tail (A*, Hart, Nilsson and Raphael, 1968). ``lay_it_all_on`` brings the whole of that tail
onto one part of the floor."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Mapping
from heapq import heappop, heappush

__all__ = ["lay_it_all_on", "onto_them_all", "over_all_of_it"]

MOST_STEPS = 60_000


def over_all_of_it[At: Hashable](beside: Mapping[At, Mapping[str, At]], start: At) -> list[str] | None:
    """The keys that take her from ``start`` once to every other place, ``beside`` giving where each key leads from each."""
    left = set(beside) - {start}
    way: list[str] = []
    looked = 0

    def on_from(at: At) -> dict[At, str]:
        return {to: key for key, to in beside[at].items() if to in left}

    def can_still_be(at: At) -> bool:
        """Whether all that is left hangs together with where she is, with one end at the most."""
        seen, ahead, ends = {at}, [at], 0
        while ahead:
            here = ahead.pop()
            on = on_from(here)
            ends += here != at and len(on) + (at in beside[here].values()) < 2
            for to in on:
                if to not in seen:
                    seen.add(to)
                    ahead.append(to)
        return len(seen) == len(left) + 1 and ends < 2

    def go(at: At) -> bool | None:
        nonlocal looked
        if not left:
            return True
        looked += 1
        if looked > MOST_STEPS:
            return None
        for to, key in sorted(on_from(at).items(), key=lambda one: len(on_from(one[0]))):
            left.discard(to)
            way.append(key)
            if can_still_be(to) and (done := go(to)) is not False:
                return done
            left.add(to)
            way.pop()
        return False

    # One call deep for every place: what is larger than this would run out of calls, and is no floor to be walked by thought alone.
    return way if len(left) < 400 and left and go(start) else None


def lay_it_all_on[At: Hashable](beside: Mapping[At, Mapping[str, At]], start: At, tail: tuple[At, ...], there: frozenset[At],
                                onto_its_end: bool = True) -> list[str] | None:
    """The fewest keys that bring the whole of her tail onto ``there``, wherever she herself has come to by then."""
    begun = start, tail
    came: dict[tuple[At, tuple[At, ...]], tuple[tuple[At, tuple[At, ...]], str] | None] = {begun: None}
    ahead = deque([begun])
    while ahead and len(came) < MOST_STEPS:
        now = ahead.popleft()
        at, lies = now
        if there.issuperset(lies):
            way = []
            while (before := came[now]) is not None:
                way.append(before[1])
                now = before[0]
            return way[::-1]
        for key, to in beside.get(at, {}).items():
            after = to, (*lies, at)[1:]
            if to not in (lies[1:] if onto_its_end else lies) and after not in came:
                came[after] = now, key
                ahead.append(after)
    return None


def onto_them_all[At: Hashable](beside: Mapping[At, Mapping[str, At]], start: At, tail: tuple[At, ...], wanted: frozenset[At],
                                grows: bool, onto_its_end: bool = True) -> list[str] | None:
    """The keys that bring her from ``start`` onto every one of ``wanted``. ``tail`` is where her tail lies, the end of it first. Without
    ``onto_its_end`` she never steps to where the end of it has only just gone from."""
    far: dict[At, dict[At, int]] = {}
    for one in wanted:
        far[one], further = {one: 0}, [one]
        for at in further:
            for to in beside.get(at, {}).values():
                if to not in far[one]:
                    far[one][to] = far[one][at] + 1
                    further.append(to)

    def still(at: At, left: frozenset[At]) -> float:
        """How many keys it takes from there at the least."""
        return max((max(far[one].get(at, float("inf")) for one in left), len(left))) if left else 0

    begun = start, tail, wanted
    came: dict[tuple[At, tuple[At, ...], frozenset[At]], tuple[tuple[At, tuple[At, ...], frozenset[At]], str] | None] = {begun: None}
    gone, turn = {begun: 0}, 0
    ahead: list[tuple[float, int, tuple[At, tuple[At, ...], frozenset[At]]]] = [(still(start, wanted), 0, begun)]
    while ahead and len(came) < MOST_STEPS:
        _far, _turn, now = heappop(ahead)
        at, lies, left = now
        if not left:
            way = []
            while (before := came[now]) is not None:
                way.append(before[1])
                now = before[0]
            return way[::-1]
        for key, to in beside.get(at, {}).items():
            # The end of it has gone on by the time she is there.
            if to in (lies[1:] if onto_its_end else lies):
                continue
            longer = grows and to in left
            after = to, ((*lies, at) if longer else (*lies, at)[1:]), left - {to}
            if gone[now] + 1 < gone.get(after, gone[now] + 2) and (least := still(to, after[2])) != float("inf"):
                gone[after], came[after], turn = gone[now] + 1, (now, key), turn + 1
                heappush(ahead, (gone[after] + least, turn, after))
    return None
