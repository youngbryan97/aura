"""How each kind of mover is made to go, told from watching it: the programs games move their creatures with, fitted to
what each kind does, and kept for a kind only where one foretells it better than what is used now.

Games move their creatures with a few programs (docs/design-docs/WHAT_GAMES_KNOW_HOW_TO_DO.md): on as it is going;
under a pull, slowed by drag; back and forth between the ends of a round; round a cycle that repeats; toward a target,
or where the target will be; away from it; standing. Each is written here for a mover in any number of dimensions, and
for "her" read any mover another answers to. Nothing here knows a game.

Each program is scored the way a forecaster is: what it foretold from where a mover was, against where the mover then
was, each foretelling made before what it foretold was seen (Dawid's prequential principle, 1984). The program kept for a
kind beats what is used now (``baseline``) on the same foretellings, by a sign test at the chance level shared among the
programs tried, or none is kept and what is used now stands.
"""
from __future__ import annotations

import bisect
import math
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["HowEachKindGoes", "MECHANICS", "Mechanic", "Seen", "Track"]

#: The chance level a program must beat what is used now at, shared among the programs tried.
BY_CHANCE = 0.05


@dataclass(frozen=True)
class Seen:
    """One mover at one time: where it was and how it was going, and where the one it may answer to was and how she
    was going (None where there is none)."""

    at: float
    place: np.ndarray
    going: np.ndarray
    hers: np.ndarray | None = None
    her_going: np.ndarray | None = None


class Track:
    """What was seen of one mover, oldest first, with when each sighting was and where the mover turned back along each
    dimension: (when, dimension, where, +1 where it turned back from going up that dimension, -1 from going down)."""

    def __init__(self, kept: int) -> None:
        self.seen: list[Seen] = []
        self.times: list[float] = []
        self.turns: list[tuple[float, int, float, int]] = []
        self._kept = kept
        self._last_going: dict[int, tuple[float, float]] = {}

    def add(self, seen: Seen, still_below: float) -> None:
        self.seen.append(seen)
        self.times.append(seen.at)
        for d, speed in enumerate(np.asarray(seen.going, dtype=float).tolist()):
            if abs(speed) < still_below:
                continue
            place = float(seen.place[d])
            before = self._last_going.get(d)
            if before is not None and before[0] * speed < 0.0:
                # It turned between the two sightings: where it turned is the further of the two along its old way.
                turned = max(before[1], place) if before[0] > 0.0 else min(before[1], place)
                self.turns.append((seen.at, d, turned, 1 if before[0] > 0.0 else -1))
            self._last_going[d] = (speed, place)
        if len(self.seen) > self._kept:
            # Half is let go at once, so letting go costs nothing a sighting.
            cut = len(self.seen) - self._kept // 2
            self.seen, self.times = self.seen[cut:], self.times[cut:]
            self.turns = [turn for turn in self.turns if turn[0] >= self.times[0]]


class Mechanic:
    """A program a mover may be going by. ``learn`` fits what it needs from every mover of a kind; ``ahead`` foretells
    where a mover is ``after`` each of so many seconds from ``now``, from its own ``past`` before then. None where the
    program has nothing to say of this mover."""

    name = ""

    def learn(self, tracks: Sequence[Track], still_below: float) -> None:
        """Fit what the program needs from the tracks of a kind's movers."""

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray | None:
        raise NotImplementedError


class Stays(Mechanic):
    """It stays where it is."""

    name = "stays"

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray:
        return np.repeat(now.place[None, :], len(after), axis=0)


class GoesOn(Mechanic):
    """It goes on as it is going."""

    name = "goes on"

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray:
        return now.place[None, :] + after[:, None] * now.going[None, :]


class PulledAndSlowed(Mechanic):
    """It is pulled one way at a steady rate and slowed in proportion to its speed: a = g - k v, with g and k fitted
    by least squares to the change in its going between sightings. A thing that falls, one thrown, one that slides to a
    stop, one that falls to a speed it keeps."""

    name = "pulled and slowed"

    def __init__(self) -> None:
        self.pull: np.ndarray | None = None
        self.drag = 0.0

    def learn(self, tracks: Sequence[Track], still_below: float) -> None:
        rows, changes = [], []
        for track in tracks:
            for before, after in zip(track.seen, track.seen[1:], strict=False):
                dt = after.at - before.at
                if dt <= 0.0:
                    continue
                rows.append(before.going)
                changes.append((after.going - before.going) / dt)
        if len(rows) < 3:
            self.pull = None
            return
        going, change = np.asarray(rows), np.asarray(changes)
        dims = going.shape[1]
        # change = g - k * going, every dimension sharing k: unknowns g (dims of them) and k.
        design = np.zeros((len(going) * dims, dims + 1))
        for d in range(dims):
            design[d::dims, d] = 1.0
            design[d::dims, dims] = -going[:, d]
        solved, *_ = np.linalg.lstsq(design, change.reshape(-1), rcond=None)
        self.pull, self.drag = solved[:dims], float(solved[dims])
        if self.drag < 0.0:
            self.pull, self.drag = change.mean(axis=0), 0.0

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray | None:
        if self.pull is None:
            return None
        g, k, v = self.pull, self.drag, now.going
        if k * float(after.max(initial=0.0)) < 1e-6:
            return now.place[None, :] + after[:, None] * v[None, :] + 0.5 * after[:, None] ** 2 * g[None, :]
        settles = g / k
        kept = (1.0 - np.exp(-k * after))[:, None] / k
        return now.place[None, :] + after[:, None] * settles[None, :] + kept * (v - settles)[None, :]


class TurnsBackAtItsEnds(Mechanic):
    """It goes back and forth along each way between the places it has turned at before: where its own going along a
    dimension has changed sign. Past its last turning place in the way it is going, it goes on."""

    name = "turns back at its ends"

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray | None:
        ends = _turning_places(past, len(now.place), now.at)
        if not any(low is not None or high is not None for low, high in ends):
            return None
        found = np.repeat(now.place[None, :], len(after), axis=0)
        for d, (low, high) in enumerate(ends):
            speed, at = float(now.going[d]), float(now.place[d])
            if abs(speed) < still_below:
                continue
            for row, t in enumerate(after.tolist()):
                found[row, d] = _back_and_forth(at, speed, t, low, high)
        return found


class Repeats(Mechanic):
    """It goes round a cycle: where it is after so long is where it was that long after the same point of its last
    cycle. The cycle's length is the one over which its places, cycle to cycle, differ least."""

    name = "repeats"

    def __init__(self) -> None:
        self.cycle: float | None = None

    def learn(self, tracks: Sequence[Track], still_below: float) -> None:
        self.cycle = None
        # The longest-watched movers say most of a cycle; their sightings a picture apart say no more than a few.
        longest = sorted((t for t in tracks if len(t.times) >= 4), key=lambda t: t.times[-1] - t.times[0])[-5:]
        if not longest:
            return
        gaps = np.concatenate([np.diff(t.times) for t in longest])
        gaps = gaps[gaps > 0.0]
        if not len(gaps):
            return
        step = float(np.median(gaps))
        span = max(t.times[-1] - t.times[0] for t in longest)
        cycles = np.arange(2 * step, span / 2 + step, step)
        if not len(cycles):
            return
        total, count = np.zeros(len(cycles)), np.zeros(len(cycles))
        for track in longest:
            times = np.asarray(track.times)
            places = np.asarray([seen.place for seen in track.seen], dtype=float)
            every = max(1, len(times) // 150)
            when = times[::every][:, None] - cycles[None, :]
            valid = when >= times[0]
            apart = np.zeros(when.shape)
            for d in range(places.shape[1]):
                before = np.interp(when, times, places[:, d])
                apart += (places[::every, d][:, None] - before) ** 2
            total += np.where(valid, np.sqrt(apart), 0.0).sum(axis=0)
            count += valid.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(count > 0, total / count, np.inf)
        if np.isfinite(mean).any():
            self.cycle = float(cycles[int(np.argmin(mean))])

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray | None:
        if self.cycle is None or not past.seen:
            return None
        found = []
        for t in after.tolist():
            then = now.at + t - self.cycle * math.ceil(max(t, 1e-9) / self.cycle)
            place = _place_at(past, then)
            if place is None:
                return None
            found.append(place)
        return np.asarray(found)


class ComesFor(Mechanic):
    """It goes at its own speed toward where the one it answers to is, or will be ``lead`` seconds on (the time asked,
    where ``lead`` is None): a chaser, and one that aims ahead of what it chases."""

    def __init__(self, lead: float | None = 0.0, away: bool = False) -> None:
        self.lead, self.away = lead, away
        self.name = ("goes away from her" if away else
                     "comes for where she is" if lead == 0.0 else "comes for where she will be")

    def ahead(self, now: Seen, past: Track, after: np.ndarray, still_below: float) -> np.ndarray | None:
        if now.hers is None or now.her_going is None or not len(after):
            return None
        speed = math.hypot(*now.going.tolist())
        step = float(after.min()) / 4.0
        if speed < still_below or step <= 0.0:
            return None
        hers, her_going = now.hers.tolist(), now.her_going.tolist()
        place, found, t = now.place.tolist(), [], 0.0
        for target_t in after.tolist():
            lead = target_t if self.lead is None else self.lead
            while t < target_t - 1e-12:
                dt = min(step, target_t - t)
                way = [h + g * (t + lead) - p for h, g, p in zip(hers, her_going, place, strict=True)]
                norm = math.hypot(*way)
                if norm > 1e-9:
                    # Coming for her, it stops where she is rather than going past.
                    move = speed * dt if self.away else min(speed * dt, norm)
                    sign = -1.0 if self.away else 1.0
                    place = [p + sign * w / norm * move for p, w in zip(place, way, strict=True)]
                t += dt
            found.append(place)
        return np.asarray(found)


#: Every program a kind is tried against.
def MECHANICS() -> list[Mechanic]:  # noqa: N802 - a fresh set of the programs, each with its own fitted numbers
    return [Stays(), GoesOn(), PulledAndSlowed(), TurnsBackAtItsEnds(), Repeats(), ComesFor(0.0), ComesFor(None),
            ComesFor(0.0, away=True)]


class HowEachKindGoes:
    """Movers seen over time, kind by kind; each program scored on what it foretold of them; and for each kind, the
    program that foretells it better than ``baseline`` beyond chance, if any.

    ``windows`` are how far ahead foretellings are scored, in seconds. A foretelling is made from a mover's sighting
    that long ago, and only where it began half a window or more after the last made for that mover and window, so
    one sighting is not scored many times. ``still_below`` is the slowest going told from standing still.
    ``places_kept``, ``things_kept`` and ``scores_kept`` bound memory; ``learned_from`` is how many of a kind's most
    recently seen movers its programs are fitted to."""

    def __init__(self, windows: Sequence[float] = (), *, still_below: float = 0.0, places_kept: int = 600,
                 things_kept: int = 50, scores_kept: int = 400, learned_from: int = 10,
                 mechanics: Callable[[], list[Mechanic]] = MECHANICS) -> None:
        self.windows = _doubling(windows)
        self.still_below = still_below
        self._places_kept, self._things_kept, self._scores_kept = places_kept, things_kept, scores_kept
        self._learned_from = learned_from
        self._make = mechanics
        self._tracks: dict[Hashable, OrderedDict[Hashable, Track]] = defaultdict(OrderedDict)
        self._mechanics: dict[Hashable, list[Mechanic]] = {}
        self._learned_at: dict[Hashable, float] = {}
        self._scores: dict[Hashable, dict[str, deque]] = defaultdict(dict)
        self._scored: dict[Hashable, int] = defaultdict(int)
        self._chosen: dict[Hashable, tuple[int, Mechanic | None]] = {}
        self._last_scored: dict[tuple, float] = {}

    def ask(self, windows: Sequence[float]) -> None:
        """How far ahead to score foretellings (``_doubling``). Others than before start the scoring afresh."""
        windows = _doubling(windows)
        if windows != self.windows:
            self.windows = windows
            self._scores.clear()
            self._chosen.clear()
            self._last_scored.clear()

    def forget_names(self) -> None:
        """Movers are named afresh: what was kept of each by its name no longer follows it."""
        for kept in self._tracks.values():
            kept.clear()
        self._last_scored.clear()

    def saw(self, kind: Hashable, name: Hashable, seen: Seen,
            baseline: Callable[[Seen, np.ndarray], np.ndarray | None] | None = None) -> None:
        """Mover ``name`` of ``kind`` as ``seen``. Each program, and ``baseline`` (what is used now), foretells where it
        is now from where it was each window ago, and is scored against where it is."""
        kept = self._tracks[kind]
        track = kept.get(name)
        if track is None:
            track = kept[name] = Track(self._places_kept)
            while len(kept) > self._things_kept:
                kept.popitem(last=False)
        else:
            kept.move_to_end(name)
        track.add(seen, self.still_below)
        mechanics = self._mechanics.get(kind)
        if mechanics is None:
            mechanics = self._mechanics[kind] = self._make()
        # Refit what the programs need once each longest window, from the kind's most recently seen movers.
        if self.windows and seen.at - self._learned_at.get(kind, -math.inf) >= self.windows[-1]:
            recent = [t for t in list(kept.values())[-self._learned_from:] if len(t.seen) >= 2]
            for mechanic in mechanics:
                mechanic.learn(recent, self.still_below)
            self._learned_at[kind] = seen.at
        if baseline is None or len(track.seen) < 2:
            return
        for window in self.windows:
            key = (kind, name, window)
            then = seen.at - window
            if then - self._last_scored.get(key, -math.inf) < window / 2:
                continue
            index = bisect.bisect_right(track.times, then) - 1
            if index < 0 or then - track.times[index] > window / 2:
                continue
            start = track.seen[index]
            after = np.array([seen.at - start.at])
            if after[0] <= 0.0:
                continue
            expected = baseline(start, after)
            if expected is None:
                continue
            self._last_scored[key] = then
            # The programs foretell from the sighting then, and read nothing of the track after it.
            there = seen.place.tolist()
            missed_now = math.dist(np.asarray(expected, dtype=float)[-1].tolist(), there) ** 2
            for mechanic in mechanics:
                foretold = mechanic.ahead(start, track, after, self.still_below)
                if foretold is None:
                    continue
                missed = math.dist(foretold[-1].tolist(), there) ** 2
                scores = self._scores[kind].get(mechanic.name)
                if scores is None:
                    scores = self._scores[kind][mechanic.name] = deque(maxlen=self._scores_kept)
                scores.append((missed, missed_now))
                self._scored[kind] += 1

    def scores(self, kind: Hashable) -> dict[str, tuple[int, int, int, float]]:
        """For each program tried on ``kind``: how many foretellings it was scored on, how many it got nearer than what
        is used now and how many further, and the chance of doing as well by luck (one-sided sign test)."""
        found = {}
        for name, pairs in self._scores.get(kind, {}).items():
            better = sum(1 for mine, now in pairs if mine < now)
            worse = sum(1 for mine, now in pairs if mine > now)
            found[name] = (len(pairs), better, worse, _sign_test(better, worse))
        return found

    def chosen(self, kind: Hashable) -> Mechanic | None:
        """The program kept for ``kind``: of those that foretell it better than what is used now beyond chance (shared
        among the programs tried), the one nearest on average. None where none does."""
        cached = self._chosen.get(kind)
        if cached is not None and cached[0] == self._scored[kind]:
            return cached[1]
        tried = self.scores(kind)
        best = None
        if tried:
            level = BY_CHANCE / len(tried)
            passed = [name for name, (_n, better, worse, chance) in tried.items() if better > worse and chance < level]
            if passed:
                mean = {name: float(np.mean([mine for mine, _now in self._scores[kind][name]])) for name in passed}
                pick = min(passed, key=lambda name: mean[name])
                best = next(m for m in self._mechanics[kind] if m.name == pick)
        self._chosen[kind] = (self._scored[kind], best)
        return best

    def ahead(self, kind: Hashable, name: Hashable, now: Seen, after: np.ndarray) -> np.ndarray | None:
        """Where mover ``name`` of ``kind``, as it is ``now``, will be after each of ``after`` seconds, by the program
        kept for its kind; None where none is kept or the program has nothing to say of it."""
        mechanic = self.chosen(kind)
        if mechanic is None:
            return None
        track = self._tracks.get(kind, {}).get(name)
        past = track if track is not None else Track(self._places_kept)
        return mechanic.ahead(now, past, np.asarray(after, dtype=float), self.still_below)


def _doubling(windows: Sequence[float]) -> tuple[float, ...]:
    """Of ``windows``, the shortest and each at least twice the last kept, so each doubling of how far ahead counts
    alike."""
    kept: list[float] = []
    for window in sorted(float(w) for w in windows):
        if window > 0.0 and (not kept or window >= 2.0 * kept[-1] - 1e-9):
            kept.append(window)
    return tuple(kept)


def _turning_places(past: Track, dims: int, upto: float) -> list[tuple[float | None, float | None]]:
    """Along each dimension, the lowest place the mover has turned back up from and the highest it has turned back
    down from, by ``upto``."""
    found: list[list[float | None]] = [[None, None] for _ in range(dims)]
    for at, d, place, way in past.turns:
        if d >= dims or at > upto:
            continue
        if way > 0:
            found[d][1] = place if found[d][1] is None else max(found[d][1], place)
        else:
            found[d][0] = place if found[d][0] is None else min(found[d][0], place)
    return [(low, high) for low, high in found]


def _back_and_forth(at: float, speed: float, t: float, low: float | None, high: float | None) -> float:
    """Where a mover at ``at`` going ``speed`` is after ``t`` seconds, turning back at ``low`` and ``high`` where known."""
    left = abs(speed) * t
    way = 1.0 if speed > 0.0 else -1.0
    place = at
    for _ in range(1000):
        end = high if way > 0.0 else low
        if end is None or (way > 0.0 and end <= place) or (way < 0.0 and end >= place):
            return place + way * left
        gap = abs(end - place)
        if left <= gap:
            return place + way * left
        place, left, way = end, left - gap, -way
    return place


def _place_at(past: Track, then: float) -> np.ndarray | None:
    """Where a mover was at ``then``, between the two sightings around it."""
    times = past.times
    index = bisect.bisect_left(times, then)
    if index < len(times) and abs(times[index] - then) < 1e-9:
        return past.seen[index].place.copy()
    if index <= 0 or index >= len(times):
        return None
    a, b = past.seen[index - 1], past.seen[index]
    share = (then - a.at) / (b.at - a.at) if b.at > a.at else 0.0
    return a.place + (b.place - a.place) * share


def _sign_test(better: int, worse: int) -> float:
    """The chance of ``better`` or more of ``better + worse`` coin tosses coming up heads."""
    n = better + worse
    if n == 0:
        return 1.0
    if n > 200:
        z = (better - n / 2 - 0.5) / math.sqrt(n / 4)
        return 0.5 * math.erfc(z / math.sqrt(2.0))
    return sum(math.comb(n, k) for k in range(better, n + 1)) / 2.0 ** n
