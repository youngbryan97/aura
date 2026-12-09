"""What movers of each kind were seen to cover in each span of time, and what each kind sends out; learned from places
seen over time, in any number of dimensions (core/cognition/where_each_can_be.py ``Ranges``).

How fast a thing goes says where it could be if it went on forever, and few things do. A walker turns back at the end of
its round, a hopper goes a few paces and stops, a thrown thing falls in an arc, a shot is gone after so far. What each
kind covered in spans of each length, read from where things of that kind were and where they were that long after,
holds all of these without naming any of them. It is read by which way a thing was heading when the span began, since
one going left now gets left first, and all headings together where one has too little to hold. A thing born touching
an older one is kept as sent by that one's kind, from where on it, so where a shot could be is known before it is fired:
from wherever its sender is, as far as its kind was seen to get.

Nothing here knows where the places come from. The tracker of a picture gives them (core/perception/
how_things_move_here.py); so could a map of where vehicles are, a log of positions, or the angles of a robot's joints.
This is the data-driven reachable set: what was reached in the past, taken as what can be reached (Alanwar, Koch,
Berndt and Johansson, 2021, https://arxiv.org/abs/2011.08472), read as its hull's support along each way.
"""
from __future__ import annotations

import bisect
import math
from collections import OrderedDict, defaultdict, deque
from collections.abc import Hashable, Iterable, Sequence
from typing import Any

import numpy as np

from core.cognition.where_each_can_be import Ranges

__all__ = ["TravelSeen"]


class TravelSeen:
    """Places seen over time, kind by kind; what each kind covered in each span of time asked about (``ask``); what
    each kind sends.

    ``things_kept`` and ``spans_kept`` bound memory: the movers of a kind whose recent places are kept, and the spans
    kept for each length of time."""

    def __init__(self, *, things_kept: int = 50, spans_kept: int = 1200) -> None:
        self.windows: tuple[float, ...] = ()
        self._things_kept, self._spans_kept = things_kept, spans_kept
        self._places: dict[Hashable, OrderedDict] = defaultdict(OrderedDict)
        self._spans: dict[Hashable, dict[int, deque]] = defaultdict(dict)
        self._sends: dict[Hashable, dict[Hashable, deque]] = defaultdict(dict)
        self._births: dict[Hashable, int] = defaultdict(int)
        self._seen = 0
        self._read: dict[tuple, Any] = {}

    def ask(self, windows: Sequence[float]) -> None:
        """The lengths of time to read spans of, shortest first. Others than before start their reading afresh."""
        windows = tuple(sorted(float(w) for w in windows))
        if windows != self.windows:
            self.windows = windows
            self._spans.clear()
            self._read.clear()
            for kept in self._places.values():
                kept.clear()

    def forget_names(self) -> None:
        """Movers are named afresh: what was kept of each by its name no longer follows it."""
        for kept in self._places.values():
            kept.clear()

    def saw(self, kind: Hashable, name: Hashable, at: float, place: Sequence[float], going: Sequence[float]) -> None:
        """Mover ``name`` of ``kind`` at ``place`` at time ``at``, going at ``going`` a second. For each span asked
        about, what it covered in the one ending now is kept: from its place that long ago, read between the two places
        kept around then where they are no further apart in time than the span. A span is kept only where it begins
        half its length or more after the last kept of that mover: spans overlapping by half are as many separate
        looks as overlap buys (Welch, 1967), and one a picture would fill what is kept with the same look."""
        self._seen += 1
        self._read.clear()
        kept = self._places[kind]
        if name not in kept:
            kept[name] = (deque(), [-math.inf] * len(self.windows))
            while len(kept) > self._things_kept:
                kept.popitem(last=False)
        else:
            kept.move_to_end(name)
        track, last_kept = kept[name]
        here = np.asarray(place, dtype=float)
        track.append((float(at), here, np.asarray(going, dtype=float)))
        longest = self.windows[-1] if self.windows else 0.0
        while len(track) > 2 and at - track[1][0] >= longest:
            track.popleft()
        if not self.windows or len(track) < 2:
            return
        times = [step[0] for step in track]
        for index, window in enumerate(self.windows):
            then = at - window
            # The last place kept at or before then, and the first after it.
            after = bisect.bisect_right(times, then)
            if after == 0 or after >= len(track):
                continue
            (t0, p0, g0), (t1, p1, _g1) = track[after - 1], track[after]
            if t1 - t0 > window or then - last_kept[index] < window / 2:
                continue
            last_kept[index] = then
            share = (then - t0) / (t1 - t0) if t1 > t0 else 0.0
            spans = self._spans[kind].get(index)
            if spans is None:
                spans = self._spans[kind][index] = deque(maxlen=self._spans_kept)
            spans.append((g0, here - (p0 + (p1 - p0) * share), then, name))

    def born(self, kind: Hashable, sender: Hashable | None = None, where: Sequence[float] | None = None) -> None:
        """A mover of ``kind`` came into being; where it came out of an older one, that one's kind and where on it, from
        its middle."""
        self._births[kind] += 1
        if sender is not None and where is not None:
            kept = self._sends[sender].get(kind)
            if kept is None:
                kept = self._sends[sender][kind] = deque(maxlen=self._things_kept)
            kept.append(tuple(float(v) for v in where))

    def spans(self, kinds: Iterable[Hashable], still_below: float = 0.0) -> dict[Any, list[tuple[np.ndarray, int]]]:
        """What movers of ``kinds`` were seen to cover in each span asked about, by which way each was heading when
        the span began (the sign of its going along each dimension, nought where slower than ``still_below``), and for
        all headings together under None: for each window, how far it got along each dimension, a row a span, and how
        many spans that do not overlap those were read from."""
        kinds = tuple(kinds)
        key = ("spans", kinds, still_below)
        if key in self._read:
            return self._read[key]
        found: dict[Any, list[tuple[np.ndarray, int]]] = {}
        for index, window in enumerate(self.windows):
            rows = [row for kind in kinds for row in self._spans.get(kind, {}).get(index, ())]
            if not rows:
                continue
            going = np.array([row[0] for row in rows])
            covered = np.array([row[1] for row in rows])
            began = np.array([row[2] for row in rows])
            names = [row[3] for row in rows]
            heading = (np.sign(going) * (np.abs(going) >= still_below)).astype(int)
            groups = {None: np.ones(len(rows), dtype=bool)}
            for way in {tuple(row) for row in heading.tolist()}:
                groups[way] = (heading == np.array(way)).all(axis=1)
            for way, chosen in groups.items():
                # Spans that do not overlap: over each mover's own stretch, one for each window's length it covers.
                stretch: dict[Hashable, list[float]] = {}
                for name, when in zip((n for n, c in zip(names, chosen, strict=True) if c), began[chosen], strict=True):
                    first_last = stretch.setdefault(name, [when, when])
                    first_last[0], first_last[1] = min(first_last[0], when), max(first_last[1], when)
                apart = sum(int((last - first) // window) + 1 for first, last in stretch.values())
                found.setdefault(way, [(np.zeros((0, covered.shape[1])), 0)] * len(self.windows))
                found[way] = list(found[way])
                found[way][index] = (covered[chosen], apart)
        self._read[key] = found
        return found

    def ranges(self, kinds: Iterable[Hashable], *, heading: tuple[int, ...] | None = None, still_below: float = 0.0,
               mostly: float = 1.0, ways: np.ndarray | None = None) -> Ranges | None:
        """How far movers of ``kinds`` get in each span asked about: as seen of those heading as this one is where that
        alone was seen enough to hold, else as seen of all of them. None where none was seen to cover anything."""
        found = self.spans(kinds, still_below)
        chosen = None
        if heading is not None and heading in found:
            alone = Ranges.seen([part for part, _n in found[heading]], self.windows, ways, mostly=mostly,
                                seen_from=[n for _part, n in found[heading]])
            if alone is not None and alone.known(mostly):
                chosen = alone
        if chosen is None and None in found:
            chosen = Ranges.seen([part for part, _n in found[None]], self.windows, ways, mostly=mostly,
                                 seen_from=[n for _part, n in found[None]])
        return chosen

    def sent_by(self, kinds: Iterable[Hashable]) -> dict[Hashable, list[tuple[float, ...]]]:
        """The kinds movers of ``kinds`` send: those more than half of whose births were out of one of them, each with
        where on it they came out."""
        sent: dict[Hashable, list[tuple[float, ...]]] = defaultdict(list)
        for kind in kinds:
            for other, places in self._sends.get(kind, {}).items():
                sent[other].extend(places)
        return {other: places for other, places in sent.items() if 2 * len(places) > max(self._births[other], 1)}
