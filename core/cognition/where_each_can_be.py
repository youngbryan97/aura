"""Where each mover can be, and how soon; and what that shows before a move is made.

Bryan, 9 December 2026, of a board he had marked with arrows: "if before every chess/checkers move, a human got to see
the directions each piece could move outlined simultaneously along with the paths of their pieces, see intersections,
see clean areas of the board, see when their piece sits directly in the path of others". Of a world that does not wait:
a walker goes side to side, and the one she plays goes three ways and jumps; "jump is just a word for an extra dimension
of movement".

What this holds, in the terms of the work it rests on:

- A mover's reach is its forward reachable set: every place it can be within a time, whatever it does (Mitchell, Bayen
  and Tomlin, 2005, https://people.eecs.berkeley.edu/~tomlin/papers/journals/mbt05_tac.pdf). It is held here as how
  soon the mover can be at each place: a field of arrival, ``Field``.
- Where nothing is known of a mover but how it has been seen to go, its ways are the convex hull of those goings, held
  by its support function: how fast it has gone along each of a set of directions (Le Guernic and Girard, 2010,
  https://hal.archives-ouvertes.fr/hal-00765598). A thing only ever seen to go side to side has no going up in it, so
  no place above it is ever in its reach (``Capability``). The arithmetic is the same along a line, over a plane, in a
  space of three dimensions or more: nothing here counts the dimensions.
- Where a mover goes by moves among places (a piece on a board, a courier on roads), its field is the fewest moves to
  each place (core/cognition/where_forces_can_meet.py). Her own thing in a world that does not wait has the field of
  the places her own plans take it (core/agency/imagining_ahead.py): what a held key does and what a press does over
  time are both only ways she has been seen to go, a jump among them.
- Two bodies touch where their middles come within the sum of their half sizes, so each is grown by the other's size
  and their meeting is a point's (the configuration space of Lozano-Perez, 1983).
- At each place, who can be there first is the dominant region of team games (Taki and Hasegawa, 2000), and how much
  sooner is the margin that pitch control is made from (Spearman, 2018).
- The places she can be before anything that costs her can are her field of safe travel; the soonest a costly thing can
  be where she stands now is her minimum stopping zone turned round (Gibson and Crooks, 1938).

``overlay`` puts these together for one side against the other: who is first where, by how much, where each of theirs
and hers can both be soonest, which of hers stand where something of theirs can be and how soon, and which of theirs
can be nowhere hers can. Nothing here knows a game: places are whatever the caller says (cells of a picture, squares of
a board, nodes of a road network), and which movers cost her is what her own record says.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = ["AROUND", "Capability", "Field", "Meeting", "Overlay", "Ranges", "directions", "enough_to_know",
           "field_of", "overlay", "shifted"]

Place = Hashable
#: How soon a mover can be at each place it can be within the time looked at.
Field = Mapping[Place, float]

#: In a plane, how many directions a mover's ways are held in, equally spaced. A convex set held by its support in k such
#: directions is overstated by at most 1/cos(pi/k) - 1 of its size: at 16, under two parts in a hundred.
AROUND = 16


def directions(dimensions: int) -> np.ndarray:
    """Unit directions to hold a mover's ways in, one a row: both ways along a line; ``AROUND`` equally spaced round a
    plane, the axes among them. Above four dimensions use axes and pairwise diagonals, holding
    a bounded outer approximation without enumerating all signed subsets."""
    if dimensions < 1:
        raise ValueError("a place has at least one dimension")
    if dimensions == 1:
        return np.array([[1.0], [-1.0]])
    if dimensions == 2:
        angles = 2.0 * np.pi * np.arange(AROUND) / AROUND
        ways = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        # Along an axis a way is exactly along it: a rounding left across it would give a walker a going up.
        return np.where(np.abs(ways) < 1e-12, 0.0, ways)
    if dimensions <= 4:
        grid = np.array([way for way in itertools.product((-1.0, 0.0, 1.0), repeat=dimensions) if any(way)])
        return grid / np.linalg.norm(grid, axis=1, keepdims=True)
    basis = np.eye(dimensions)
    pairwise = [(sign_i * basis[i] + sign_j * basis[j]) / math.sqrt(2.0)
                for i, j in itertools.combinations(range(dimensions), 2)
                for sign_i, sign_j in itertools.product((-1.0, 1.0), repeat=2)]
    return np.vstack([basis, -basis, pairwise])


def enough_to_know(mostly: float) -> int:
    """How many goings a mover's ways must be read from before the fastest of them is, with the confidence ``mostly``,
    at least as fast as it goes ``mostly`` of the time: n with 1 - mostly**n >= mostly. 59 at 0.95. Fewer, and its
    ways may be wider than seen."""
    if not 0.0 < mostly < 1.0:
        return 1
    return math.ceil(math.log(1.0 - mostly) / math.log(mostly))


@dataclass(frozen=True)
class Capability:
    """The ways a mover can go: along each of ``ways`` (unit directions, one a row), the most it has been seen to go
    that way in a second (``support``, nought where it has not gone that way). A mover is taken to be able to go slower
    than it has been seen to, down to standing still: nothing seen says it cannot. ``seen_from`` is how many goings it
    was read from (nought where it was given, not seen)."""

    ways: np.ndarray
    support: np.ndarray
    seen_from: int = 0

    @classmethod
    def seen(cls, goings: Iterable[Sequence[float]], ways: np.ndarray | None = None, *, still_below: float = 0.0,
             mostly: float = 1.0) -> Capability | None:
        """From the goings a mover has been seen to have, one a row: along each way the fastest it went that way, or,
        where ``mostly`` is under one, the speed that share of its goings that way stayed under, so a misreading seen
        once does not widen its ways. A going slower than ``still_below``, what a still thing seems to go at from how
        precisely it is seen, is standing still. The goings are thinned before the hull is taken, not the hull after:
        cutting a hull's slow sides away would leave a walker only the ground it stands on. None where nothing was
        seen."""
        seen = np.asarray(list(goings), dtype=float)
        if seen.ndim != 2 or not len(seen):
            return None
        seen = np.where(np.linalg.norm(seen, axis=1, keepdims=True) < still_below, 0.0, seen)
        ways = directions(seen.shape[1]) if ways is None else np.asarray(ways, dtype=float)
        along = seen @ ways.T
        support = along.max(axis=0) if mostly >= 1.0 else np.quantile(along, mostly, axis=0)
        return cls(ways, np.maximum(support, 0.0), len(seen))

    def known(self, mostly: float) -> bool:
        """Whether its ways were read from enough goings to hold with the confidence ``mostly`` (``enough_to_know``);
        a capability given, not seen, is known."""
        return self.seen_from == 0 or self.seen_from >= enough_to_know(mostly)

    def corners(self) -> np.ndarray:
        """In a plane, the corners of the hull its ways make, one a row, in a second's going: where each way's edge meets
        the next's. What a picture of its ways draws."""
        if self.ways.shape[1] != 2:
            raise ValueError("corners are drawn only in a plane")
        found = []
        for k in range(len(self.ways)):
            a, b = self.ways[k], self.ways[(k + 1) % len(self.ways)]
            pair = np.array([a, b])
            if abs(np.linalg.det(pair)) < 1e-12:
                continue
            found.append(np.linalg.solve(pair, np.array([self.support[k], self.support[(k + 1) % len(self.ways)]])))
        return np.array(found)

    def share_along(self, axis: int, still_below: float = 0.0) -> float:
        """How much of its fastest going a mover can turn along ``axis``, either way: nought for a thing that never goes
        that way faster than ``still_below`` (how fast a still thing can seem to go), one for a thing whose fastest
        goings are that way."""
        most = float(self.support.max(initial=0.0))
        if most <= 0.0:
            return 0.0
        along = np.abs(self.ways[:, axis]) >= 1.0 - 1e-9
        fastest = float(self.support[along].max(initial=0.0))
        return fastest / most if fastest > still_below else 0.0

    def soonest(self, at: Sequence[float], places: np.ndarray, reach: Sequence[float]) -> np.ndarray:
        """How soon the mover, its middle at ``at``, can come within ``reach`` of each of ``places`` (one a row; ``reach``
        the half sizes of the two bodies summed, one for each dimension). Infinite where none of its ways takes it there.

        It can be at a place by a time where, along every way, the place is no further than it can go that way by then
        and the two bodies' size that way: the support function's test of the hull, for each way at once."""
        apart = np.atleast_2d(np.asarray(places, dtype=float)) - np.asarray(at, dtype=float)
        gap = np.maximum(apart @ self.ways.T - np.abs(self.ways) @ np.asarray(reach, dtype=float), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            need = np.where(gap > 0.0, np.where(self.support > 0.0, gap / self.support, np.inf), 0.0)
        return need.max(axis=1)


@dataclass(frozen=True)
class Ranges:
    """How far a mover gets along each of ``ways`` within each of ``times`` seconds (``support``, a row for each time,
    shortest first): the hull of what it was seen to cover in spans of time that long. Its reach ends where its goings
    end. A walker that turns back, a hop and the pause after it, an arc under a pull, and a shot that is gone after so far
    are each only what was covered. A support can be below nought, as a thing that cannot stand still is not where it
    was a moment later; it is not a number (nan) where nothing was seen to last that long. ``seen_from``: for each time,
    how many spans that do not overlap it was read from.

    Between two times its reach is taken to grow from the one hull to the other evenly, as their supports do; at nought
    seconds it is where it is."""

    ways: np.ndarray
    times: np.ndarray
    support: np.ndarray
    seen_from: np.ndarray

    @classmethod
    def seen(cls, covered: Sequence[np.ndarray], times: Sequence[float], ways: np.ndarray | None = None, *,
             mostly: float = 1.0, seen_from: Sequence[int] | None = None) -> Ranges | None:
        """From what was covered in spans of each of ``times`` (one array a time, a row a span): along each way the
        furthest it got, or where ``mostly`` is under one, how far that share of its spans stayed within. None where
        nothing was seen."""
        times = np.asarray(times, dtype=float)
        parts = [np.atleast_2d(np.asarray(part, dtype=float)) for part in covered]
        filled = [part for part in parts if part.size]
        if not len(times) or not filled:
            return None
        ways = directions(filled[0].shape[1]) if ways is None else np.asarray(ways, dtype=float)
        support = np.full((len(times), len(ways)), np.nan)
        for row, part in enumerate(parts):
            if part.size:
                along = part @ ways.T
                support[row] = along.max(axis=0) if mostly >= 1.0 else np.quantile(along, mostly, axis=0)
        counts = np.asarray(seen_from if seen_from is not None else [len(part) if part.size else 0 for part in parts], dtype=int)
        return cls(ways, times, support, counts)

    def known(self, mostly: float) -> bool:
        """Whether every time it was seen to last was read from enough spans to hold with the confidence ``mostly``."""
        lasted = ~np.isnan(self.support).any(axis=1)
        return bool(lasted.any()) and bool((self.seen_from[lasted] >= enough_to_know(mostly)).all())

    def by(self, time: float) -> np.ndarray:
        """Its support at ``time`` seconds, between the times it was read at; nan past the last it was seen to last."""
        times = np.concatenate([[0.0], self.times])
        support = np.vstack([np.zeros(len(self.ways)), self.support])
        if time >= times[-1]:
            return support[-1].copy() if time == times[-1] else np.full(len(self.ways), np.nan)
        after = int(np.searchsorted(times, time, side="right"))
        share = (time - times[after - 1]) / (times[after] - times[after - 1])
        return support[after - 1] + (support[after] - support[after - 1]) * share

    def soonest(self, at: Sequence[float], places: np.ndarray, reach: Sequence[float]) -> np.ndarray:
        """How soon the mover, its middle at ``at``, can come within ``reach`` of each of ``places``: the earliest time
        at which, along every way, the place is within its support then and the two bodies' size. Infinite where it is
        at no time it was seen to last."""
        apart = np.atleast_2d(np.asarray(places, dtype=float)) - np.asarray(at, dtype=float)
        gap = apart @ self.ways.T - np.abs(self.ways) @ np.asarray(reach, dtype=float)
        found = np.where((gap <= 0.0).all(axis=1), 0.0, np.inf)
        before_t, before = 0.0, np.zeros(len(self.ways))
        for time, now in zip(self.times.tolist(), self.support, strict=True):
            if np.isnan(now).any():
                break
            # Along each way the place is within the support part way from the last time to this one where
            # gap - before <= share * (now - before): a bound on the share from below where the support grows, from
            # above where it shrinks, and none, or no share at all, where it holds still.
            need, grows = gap - before, now - before
            with np.errstate(divide="ignore", invalid="ignore"):
                low = np.where(grows > 0.0, need / grows, np.where((grows == 0.0) & (need > 0.0), np.inf, -np.inf))
                high = np.where(grows < 0.0, need / grows, np.inf)
            low, high = np.maximum(low.max(axis=1), 0.0), np.minimum(high.min(axis=1), 1.0)
            fits = (low <= high) & np.isinf(found)
            found[fits] = before_t + low[fits] * (time - before_t)
            before_t, before = time, now
        return found


def shifted(field: Mapping[tuple[int, ...], float], start: tuple[int, ...]) -> Callable[[Place], dict[Place, float]]:
    """Where a mover whose ways are the same wherever it stands could go on to from any place: its field from
    ``start``, moved to start there. Places are tuples of whole numbers (cells)."""
    offsets = [(tuple(a - b for a, b in zip(place, start, strict=True)), when) for place, when in field.items()]

    def onward(place: Place) -> dict[Place, float]:
        return {tuple(a + b for a, b in zip(place, offset, strict=True)): when for offset, when in offsets}

    return onward


def field_of(capability: Capability, at: Sequence[float], places: Mapping[Place, Sequence[float]],
             reach: Sequence[float], within: float) -> dict[Place, float]:
    """The places (each with where its middle is) that a mover of ``capability`` standing at ``at`` can come within
    ``reach`` of by ``within`` seconds, and how soon."""
    if not places:
        return {}
    names = list(places)
    soonest = capability.soonest(at, np.array([places[name] for name in names], dtype=float), reach)
    return {name: float(when) for name, when in zip(names, soonest, strict=True) if when <= within}


@dataclass(frozen=True)
class Meeting:
    """Where one of hers and one of theirs can both be soonest: the place, how soon hers can be there, and how soon
    theirs can."""

    mine: Hashable
    theirs: Hashable
    place: Place
    hers_at: float
    theirs_at: float

    @property
    def first(self) -> str:
        """Who can be there first: "hers", "theirs" or "both"."""
        return "hers" if self.hers_at < self.theirs_at else "theirs" if self.theirs_at < self.hers_at else "both"


@dataclass(frozen=True)
class Overlay:
    """One side's fields of arrival against the other's, over the time looked at (``within``).

    ``hers``: how soon any of hers can be at each place. ``first``: who can be at each place soonest. ``margin``: at each
    place one of hers can be, how much sooner than the soonest of theirs that costs her (infinite where nothing that
    costs her can be there). ``meetings``: for each pair of hers and theirs whose fields share a place, where both can
    be soonest. ``in_its_path``: for each of hers, the things of theirs that can be where it stands now, and how soon:
    what doing nothing comes to. ``out_of_reach``: the things of theirs that can be nowhere hers can. ``unavoidable``:
    the things that cost her and can be at every place hers can be within the time: nothing she does in it takes her
    out of their reach. ``ways_out``: from each place hers can be, how many places she could go on to from there
    and still be first (where it was asked): the options a place keeps open. ``unsure``: those of theirs whose ways
    were read from too little to hold."""

    within: float
    hers: Mapping[Place, float]
    first: Mapping[Place, Hashable]
    margin: Mapping[Place, float]
    meetings: tuple[Meeting, ...]
    in_its_path: Mapping[Hashable, Mapping[Hashable, float]]
    out_of_reach: frozenset
    unavoidable: frozenset = frozenset()
    ways_out: Mapping[Place, int] = field(default_factory=dict)
    unsure: frozenset = frozenset()
    #: Sampled paths around obstacles, conditional on the current geometry.
    #: These witness paths and do not bound all the other paths a body could take.
    routed_arrivals: Mapping[Hashable, Field] = field(default_factory=dict)

    @property
    def clean(self) -> frozenset:
        """The places hers can be before anything that costs her can: her field of safe travel."""
        return frozenset(place for place, margin in self.margin.items() if margin > 0.0)

    def if_it_stays(self, mover: Hashable) -> float:
        """How long ``mover`` of hers could stand where it is before something that costs her could be there too:
        infinite where nothing could within the time."""
        return min(self.in_its_path.get(mover, {}).values(), default=math.inf)

    def safest(self) -> Place | None:
        """Of the places hers can be, where the most time would pass before anything that costs her could be there too;
        of those alike, the one that keeps the most ways out, then the one hers can be at soonest. None where hers can
        be nowhere."""
        if not self.margin:
            return None
        return max(self.margin, key=lambda place: (self.margin[place], self.ways_out.get(place, 0), -self.hers[place]))


def overlay(mine: Mapping[Hashable, Field], here: Mapping[Hashable, Place], theirs: Mapping[Hashable, Field],
            costly: Iterable[Hashable], within: float, *, onward: Callable[[Place], Field] | None = None,
            unsure: Iterable[Hashable] = ()) -> Overlay:
    """What one side sees before a move: ``mine`` and ``theirs`` the field of each mover of each side, ``here`` where
    each of hers stands now, ``costly`` those of theirs whose meeting costs her. Places further than ``within`` are
    left out of every field. ``onward``, where given, says where hers could go on to from a place and how soon after
    (its field from there), and the ways out of each place are counted. ``unsure`` names those of theirs whose ways are
    not yet known well."""
    costly = frozenset(costly)
    mine = {who: {place: when for place, when in field.items() if when <= within} for who, field in mine.items()}
    theirs = {who: {place: when for place, when in field.items() if when <= within} for who, field in theirs.items()}
    hers: dict[Place, float] = {}
    for field_ in mine.values():
        for place, when in field_.items():
            if when < hers.get(place, math.inf):
                hers[place] = when
    soonest_costly: dict[Place, float] = {}
    for who, field_ in theirs.items():
        if who not in costly:
            continue
        for place, when in field_.items():
            if when < soonest_costly.get(place, math.inf):
                soonest_costly[place] = when
    first: dict[Place, Hashable] = {}
    best: dict[Place, float] = {}
    for side in (mine, theirs):
        for who, field_ in side.items():
            for place, when in field_.items():
                if when < best.get(place, math.inf):
                    best[place], first[place] = when, who
    margin = {place: soonest_costly.get(place, math.inf) - when for place, when in hers.items()}
    meetings = []
    for mover, field_ in mine.items():
        for who, its in theirs.items():
            shared = field_.keys() & its.keys()
            if not shared:
                continue
            place = min(shared, key=lambda p: (max(field_[p], its[p]), field_[p], repr(p)))
            meetings.append(Meeting(mover, who, place, field_[place], its[place]))
    meetings.sort(key=lambda m: (max(m.hers_at, m.theirs_at), repr(m.mine), repr(m.theirs)))
    in_its_path = {mover: {who: its[here[mover]] for who, its in theirs.items() if here.get(mover) in its}
                   for mover in mine}
    out_of_reach = frozenset(who for who, its in theirs.items() if not its.keys() & hers.keys())
    unavoidable = frozenset(who for who, its in theirs.items() if who in costly and hers and hers.keys() <= its.keys())
    ways_out: dict[Place, int] = {}
    if onward is not None:
        for place, when in hers.items():
            ways_out[place] = sum(1 for there, after in onward(place).items()
                                  if when + after < soonest_costly.get(there, math.inf))
    return Overlay(within, hers, first, margin, tuple(meetings), {k: v for k, v in in_its_path.items() if v},
                   out_of_reach, unavoidable, ways_out, frozenset(unsure))
