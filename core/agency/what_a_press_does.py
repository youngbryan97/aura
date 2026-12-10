"""What one press does over the moment after it: a curve per kind of thing, learned by watching, run forward to choose.

A key that moves her as long as it is held is a way, and her play knows those
(core/agency/which_one_answers_to_her.py). A press can do something else: lift
her and let her come back down (a jump), throw her a distance and stop (a dash),
take her out and back (a dodge). None of these is a speed. Each is a path over
the next second, the same each time, whatever else she is doing.

So every press of a key is watched, on every thing on the screen: where it is,
against where it would have been going on as it was going, picture by picture,
for as long as it is still going somewhere from the press or until the longest
a press has been seen to last. The curves are kept by key and by kind of thing,
so they are there when she finds which thing is hers, and their middle is what
the key does to that kind. Choosing, she runs that path forward against what is
coming (``path``): a press that takes her clear of something that holding her
course runs into is the move to make. A key whose path rises and comes back
down is one that lifts her (``lifts``).

Nothing here knows what a jump is for: clearing a thing that runs at her, a gap,
a closing door; a dash past a guard; stepping out of the way of a falling thing.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from core.perception.position_from_the_same_points import measured_position
from core.perception.translation_from_visible_support import (
    matching_support,
    motion_status,
    motion_was_measured,
    told_directly,
)
from core.verify import invariant

__all__ = ["PressTrajectory", "WhatAPressDoes"]

#: The longest after a press she watches what it does, in seconds: longer than a jump's hang in any world measured
#: (Flash platformers: 0.5 to 1.1 s), so the whole of a jump is seen.
LONGEST_S = 1.5
#: Pictures in a row without going anywhere that end a watch early: the press has done what it does.
SETTLED = 4
#: Curves kept per key and kind, newest last; their middle is what the key does.
KEPT = 7
#: Curves seen before a key's path is used: two that agree, else three, so their middle stands against one that
#: went wrong. Two agree where they are nowhere further apart than this share of how far either goes.
ENOUGH = 3
AGREE = 0.3
#: The most things watched from one press: a screen of things, not a swarm.
WATCHED = 24
#: Curves of the thing that was hers when the key was pressed, whatever its kind: a kind can be numbered afresh.
HERS = -1
#: How near where it began a lifted thing must come back down, as a share of how high it went.
LIFTED_BACK = 0.2
#: How far out, in working pixels, where a thing is seen may be from where it is: a lift must rise further than this.
SEEN_WITHIN_PX = 2.0


@dataclass(frozen=True)
class PressTrajectory:
    """One delivered trial observed on one continuously followed entity."""

    key: str
    number: int
    epoch: int
    began: float
    ended: float
    born: float
    samples: tuple[tuple[float, float, float], ...]


@dataclass
class _Watch:
    key: str
    number: int
    kind: int
    began: float
    x: float
    y: float
    drift: tuple[float, float]
    size: float
    samples: list[tuple[float, float, float]] = field(default_factory=list)
    still: int = 0
    let_go: bool = False
    hers: bool = False
    epoch: int | None = None
    independent: bool = False
    born: float | None = None
    observed: bool = False
    reference: Any = None
    needs_anchor: bool = False
    eligible: bool = False
    measured_segment: list[tuple[float, float, float]] = field(default_factory=list)
    curve_finished: bool = False
    curve_stored: bool = False
    later_press: bool = False
    settled_samples: list[tuple[float, float, float]] = field(default_factory=list)


class WhatAPressDoes:
    """The curves of what each press did to each kind of thing, and the path a press would take hers on now."""

    def __init__(self) -> None:
        self.watching: list[_Watch] = []
        self.curves: dict[tuple[str, int], deque[list[tuple[float, float, float]]]] = defaultdict(lambda: deque(maxlen=KEPT))
        #: The same curves by the number of the thing they were watched on: a kind can be read afresh as a thing's look
        #: changes (a body mid-jump), its number goes on.
        self.by_number: dict[tuple[str, int], deque[list[tuple[float, float, float]]]] = defaultdict(lambda: deque(maxlen=KEPT))
        #: How long each press of a key was held, newest last: a press is made again as it was made when watched.
        self.holds: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=KEPT))
        self._pressed_at: dict[str, float] = {}
        #: Entity receipts retain the delivered trial and its observation lifetime.
        self.entity_presses: deque[PressTrajectory] = deque(maxlen=2 * WATCHED * KEPT)

    def pressed(self, key: str, at: float, things: Iterable[Any], hers: int | None = None, *,
                epoch: int | None = None, independent: bool = False) -> None:
        """A press of ``key`` at ``at``, watched on each of ``things`` from where it is and the way it is going; ``hers``
        is the number of the one that is hers, where that is known."""
        # A changed input ends the isolated interval. Later motion may still
        # teach a path, but cannot prove which of two inputs caused it.
        for watch in self.watching:
            _keep_entity_interval(self, watch)
            watch.independent = False
            watch.later_press |= bool(key)
        self.watching = [w for w in self.watching if not w.curve_finished]
        self._pressed_at[key] = at
        self.watching = [w for w in self.watching if w.key != key]
        for thing in list(things)[:WATCHED]:
            if not motion_was_measured(thing, getattr(thing, "seen", at)):
                continue
            # A thing seen too few times to know how it goes on is not watched: its own going would be read as the
            # press's (LIVE-like 2026-10-10, a block just come on at the edge, sliding at the runner, read as moved by
            # every press, and taken for hers).
            born = getattr(thing, "born", None)
            new = born is not None and at - float(born) < NEW_FOR_S
            if len(_motion_history(thing)) < KNOWN_AFTER and (
                    new or math.hypot(float(thing.vx), float(thing.vy)) > GOING_PX_S):
                continue
            # Likewise one going along whose course cannot be told (its speed unsteady as read): taken as still, its own
            # going would be the press's.
            drift = _going_on(thing)
            if drift == (0.0, 0.0) and math.hypot(float(thing.vx), float(thing.vy)) > GOING_PX_S:
                continue
            seen = getattr(thing, "seen", None)
            observed = (born is not None and seen is not None and math.isfinite(float(born))
                        and math.isfinite(float(seen)) and 0 <= at - float(seen) <= .25)
            x, y = measured_position(thing)
            self.watching.append(_Watch(key, int(thing.number), int(thing.kind), at, x, y,
                                        drift, max(float(thing.w), float(thing.h), 1.0),
                                        hers=hers is not None and int(thing.number) == hers, let_go=not key,
                                        epoch=epoch, independent=independent, born=born, observed=observed,
                                        eligible=observed, reference=_visible_reference(thing)))

    def released(self, key: str, at: float) -> None:
        """``key`` let go at ``at``: how long that press was held."""
        began = self._pressed_at.pop(key, None)
        if began is not None:
            self.holds[key].append(max(0.0, at - began))
        for watch in self.watching:
            if watch.key == key:
                watch.let_go = True

    def interrupted(self) -> None:
        """Another input ends the measured prefix and cannot teach this input's path."""
        for watch in self.watching:
            _keep_entity_interval(self, watch)
        self.watching.clear()

    def held_for(self, key: str, least: float) -> float:
        """How long to hold ``key`` to press it as it was pressed when watched; at least ``least`` seconds."""
        held = list(self.holds.get(key, ()))
        return max(least, statistics.median(held)) if held else least

    def returning_after_release(self, key: str, number: int, at: float) -> tuple[float, tuple[float, float]] | None:
        """Predict the remaining observation of a measured return after release."""
        for watch in self.watching:
            if (watch.key != key or watch.number != number or not watch.let_go
                    or watch.later_press or watch.curve_stored or watch.needs_anchor):
                continue
            samples = watch.measured_segment
            if len(samples) < 3 or watch.began + samples[-1][0] != at:
                continue
            before_t, before_x, before_y = samples[-2]
            after_t, x, y = samples[-1]
            current_distance = math.hypot(x, y)
            decrease = math.hypot(before_x, before_y) - current_distance
            elapsed = after_t - before_t
            if (elapsed <= 0.0 or decrease < SEEN_WITHIN_PX or current_distance <= SEEN_WITHIN_PX
                    or math.hypot(*samples[0][1:]) >= math.hypot(before_x, before_y)):
                continue
            to_return = current_distance * elapsed / decrease
            if to_return + elapsed <= LONGEST_S - after_t:
                return to_return + elapsed, (-x, -y)
        return None

    def saw(self, things: dict[int, Any], at: float) -> None:
        """The things in the picture now, by number, for every press being watched."""
        for watch in list(self.watching):
            after = at - watch.began
            thing = things.get(watch.number)
            if thing is None:
                self.watching.remove(watch)
                continue
            born = getattr(thing, "born", None)
            if watch.born is not None and born != watch.born:
                self.watching.remove(watch)
                continue
            if after <= 0.0:
                continue
            evidence = motion_status(thing, at)
            if evidence != "measured":
                if evidence == "unavailable":
                    _keep_entity_interval(self, watch)
                elif watch.independent:
                    self.entity_presses = deque((trial for trial in self.entity_presses
                                                 if (trial.key, trial.number, trial.began, trial.epoch)
                                                 != (watch.key, watch.number, watch.began, watch.epoch)),
                                                maxlen=self.entity_presses.maxlen)
                watch.observed = False
                watch.measured_segment.clear()
                watch.needs_anchor = True
                if evidence == "contradicted" or after >= LONGEST_S:
                    self.watching.remove(watch)
                continue
            if watch.needs_anchor:
                if watch.reference is None or not matching_support(watch.reference, vars(thing)):
                    if after >= LONGEST_S:
                        self.watching.remove(watch)
                    continue
                watch.needs_anchor = False
                watch.observed = watch.eligible
            x, y = measured_position(thing)
            dx = x - watch.x - watch.drift[0] * after
            dy = y - watch.y - watch.drift[1] * after
            watch.measured_segment.append((after, dx, dy))
            # Settling describes the learned behavior. The delivered trial
            # still needs observations, including measured lack of response,
            # for comparison with controls whose effects arrive later.
            if watch.curve_finished:
                _keep_entity_interval(self, watch)
                if math.dist((dx, dy), watch.samples[-1][1:]) < .05 * watch.size:
                    watch.settled_samples.append((after, dx, dy))
                    if after >= LONGEST_S:
                        self.watching.remove(watch)
                    continue
                # A delayed response revises this trial's curve. Quiet
                # observations retain its latency; no extra press is counted.
                watch.samples.extend(watch.settled_samples)
                watch.settled_samples.clear()
                watch.curve_finished = False
            if watch.samples:
                watch.still = watch.still + 1 if math.dist((dx, dy), watch.samples[-1][1:]) < 0.05 * watch.size else 0
            watch.samples.append((after, dx, dy))
            if (watch.let_go and not watch.later_press and not watch.curve_stored
                    and len(watch.measured_segment) >= 3 and math.hypot(dx, dy) <= SEEN_WITHIN_PX
                    and any(math.hypot(x, y) > 2 * SEEN_WITHIN_PX for _, x, y in watch.measured_segment[:-1])):
                # The observed path completed its excursion. More quiet
                # frames can refine it but are not required to see the return.
                self._store_curve(watch)
            if after >= LONGEST_S or (watch.still >= SETTLED and len(watch.samples) > SETTLED):
                watch.curve_finished = True
                if after >= LONGEST_S or not watch.independent:
                    self.watching.remove(watch)
                # A key still held when the watch is over was held, not pressed: holding a key that lifts her lifts
                # her again and again, and that is not what one press does.
                if not watch.curve_stored and (watch.let_go or after < LONGEST_S):
                    self._store_curve(watch)
                _keep_entity_interval(self, watch)

    def _store_curve(self, watch: _Watch) -> None:
        self.curves[(watch.key, watch.kind)].append(watch.samples)
        self.by_number[(watch.key, watch.number)].append(watch.samples)
        if watch.hers:
            self.curves[(watch.key, HERS)].append(watch.samples)
        watch.curve_stored = True

    def _curves(self, key: str, kind: int | None, number: int | None) -> list[list[tuple[float, float, float]]]:
        """The curves that say what ``key`` does to her: of her kind, else of her as she was known, else of her thing.
        One curve that lifts her and lets her down whole is enough on its own: a curve gone wrong has no such shape,
        and her first trial of a key is often made before her thing is followed (offline 2026-10-09)."""
        stores = [self.by_number.get((key, number), ()) if number is not None else (),
                  self.curves.get((key, kind), ()) if kind is not None else (), self.curves.get((key, HERS), ())]
        for curves in stores:
            usable = [curve for curve in curves if len(curve) >= 3]
            if _enough(usable) or (len(usable) == 1 and _lifts(usable[0])):
                return usable
        return []

    def path(self, key: str, kind: int | None, number: int | None = None) -> Callable[[float], tuple[float, float]] | None:
        """Where a press of ``key`` takes a thing of ``kind`` (numbered ``number``), as a function of the seconds after
        it; None until seen enough."""
        curves = self._curves(key, kind, number)
        if not curves:
            return None

        def at(seconds: float) -> tuple[float, float]:
            points = [_where(curve, seconds) for curve in curves]
            return statistics.median(p[0] for p in points), statistics.median(p[1] for p in points)

        return at

    def lasts(self, key: str, kind: int | None, number: int | None = None) -> float:
        """How long a press of ``key`` goes on doing what it does, in seconds: the middle of its curves' lengths."""
        curves = self._curves(key, kind, number)
        return statistics.median(curve[-1][0] for curve in curves) if curves else 0.0

    def moves_anything(self, least: float) -> bool:
        """Whether a press has been seen to move a thing more than ``least`` the same way each time it was made."""
        return bool(self.numbers_it_moves(least) or self.kinds_it_moves(least))

    def numbers_it_moves(self, least: float, numbers: Iterable[int] | None = None) -> set[int]:
        """Continuing entities whose own observed press curves move them repeatedly."""
        moved = set()
        present = set(numbers) if numbers is not None else None
        for (_key, number), curves in list(self.by_number.items()):
            if present is not None and number not in present:
                continue
            usable = [curve for curve in curves if len(curve) >= 3]
            if not (_enough(usable) or (len(usable) == 1 and _lifts(usable[0]))):
                continue
            for step in range(21):
                points = [_where(curve, step / 20 * LONGEST_S) for curve in usable]
                if math.hypot(statistics.median(p[0] for p in points), statistics.median(p[1] for p in points)) > least:
                    moved.add(number)
                    break
        return moved

    def kinds_it_moves(self, least: float) -> set[int]:
        """The kinds of thing a press of some key moves more than ``least``, the same way each time it was made."""
        moved = set()
        for (key, kind) in list(self.curves):
            if kind == HERS:
                continue
            path = self.path(key, kind)
            if path is not None and max(math.hypot(*path(step / 20 * LONGEST_S)) for step in range(21)) > least:
                moved.add(kind)
        return moved

    def lifts(self, kind: int | None, size: float, number: int | None = None) -> list[str]:
        """The keys whose press lifts a thing of ``kind`` (numbered ``number``) by more than half its size and brings it
        back down near where it began."""
        found = []
        keys = {key for key, of in self.curves if of in (kind, HERS)} | {key for key, of in self.by_number if of == number}
        for key in sorted(keys):
            path = self.path(key, kind, number)
            if path is None:
                continue
            curve = [path(step / 20 * LONGEST_S) for step in range(21)]
            if min(dy for _dx, dy in curve) < -0.5 * size and abs(curve[-1][1]) < 0.35 * size:
                found.append(key)
        return found


def _lifts(curve: list[tuple[float, float, float]]) -> bool:
    """Whether one curve rises clear of where it began and comes back down to it, against its own height.

    Clear means further than where a thing is seen can be out: offline 2026-10-09, read from screenshots, a robot
    walking flat was seen a fraction of a pixel higher mid-walk than at either end, its one curve was taken for a lift,
    and it was taken for hers in three runs of six.
    """
    highest = min(dy for _t, _dx, dy in curve)
    return (highest < -SEEN_WITHIN_PX and abs(curve[-1][2]) < LIFTED_BACK * abs(highest)
            and curve[-1][0] >= SETTLED * 0.04)


def _enough(curves: list[list[tuple[float, float, float]]]) -> bool:
    """Whether curves say what a press does: three or more, or two that agree."""
    if len(curves) >= ENOUGH:
        return True
    if len(curves) < 2:
        return False
    times = [step / 20 * LONGEST_S for step in range(21)]
    first, second = ([_where(curve, t) for t in times] for curve in curves[:2])
    reach = max(max(math.hypot(*point) for point in first), max(math.hypot(*point) for point in second), 1.0)
    return max(math.dist(a, b) for a, b in zip(first, second, strict=True)) <= AGREE * reach


#: How many pictures a thing must have been seen in for how it goes on to be known; and above what speed, in working
#: pixels a second, a thing is going along.
KNOWN_AFTER = 4
GOING_PX_S = 8.0
#: How long, in seconds, a thing that has just turned up is new: how it goes on is not yet seen.
NEW_FOR_S = 0.4


def _going_on(thing: Any) -> tuple[float, float]:
    """The way a thing would have gone on without the press: its speed, where that has held over its last steps.

    A thing falling, or flung, is gaining speed, and its speed at the press says nothing of where it would be a
    second later: taken as going on, a press made mid-fall read as lifting it two hundred pixels (offline
    2026-10-09). A speed that has held is going on; one that has not is taken as none.
    """
    path = _motion_history(thing)[-4:]
    steps = [((x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)) for (t0, x0, y0), (t1, x1, y1) in zip(path, path[1:], strict=False)
             if t1 > t0]
    if len(steps) < 3:
        return 0.0, 0.0
    fastest = max(math.hypot(*step) for step in steps)
    if fastest > 0 and max(math.dist(step, steps[-1]) for step in steps) > 0.25 * fastest:
        return 0.0, 0.0
    return float(thing.vx), float(thing.vy)


def _motion_history(thing: Any) -> list:
    if hasattr(thing, "motion_path") and not told_directly(thing):
        return list(thing.motion_path) if thing.motion_measured_at == thing.seen else []
    return list(getattr(thing, "path", ()) or ())


def _visible_reference(thing: Any) -> Any:
    if not hasattr(thing, "motion_path"):
        return None
    return SimpleNamespace(w=thing.w, h=thing.h, patch=thing.patch.copy(),
                           support=thing.support.copy() if thing.support is not None else None,
                           boundary=getattr(thing, "boundary", None))


def _where(curve: list[tuple[float, float, float]], seconds: float) -> tuple[float, float]:
    """A curve's displacement ``seconds`` after its press, between its samples; past its end, where it ended."""
    if seconds <= curve[0][0]:
        share = seconds / curve[0][0] if curve[0][0] > 0 else 1.0
        return curve[0][1] * share, curve[0][2] * share
    for (t0, x0, y0), (t1, x1, y1) in zip(curve, curve[1:], strict=False):
        if t0 <= seconds <= t1:
            share = (seconds - t0) / (t1 - t0) if t1 > t0 else 0.0
            return x0 + (x1 - x0) * share, y0 + (y1 - y0) * share
    return curve[-1][1], curve[-1][2]


def _keep_entity_interval(presses: WhatAPressDoes, watch: _Watch) -> None:
    """Retain only independently delivered input with a measured observation interval."""
    if (watch.observed and watch.independent and type(watch.epoch) is int
            and watch.born is not None and len(watch.measured_segment) >= 3):
        trial = PressTrajectory(watch.key, watch.number, watch.epoch, watch.began,
                                watch.began + watch.measured_segment[-1][0], float(watch.born),
                                tuple(watch.measured_segment))
        same = [old for old in presses.entity_presses
                if (old.key, old.number, old.epoch, old.began) == (trial.key, trial.number, trial.epoch, trial.began)]
        if same and max(old.samples[-1][0] - old.samples[0][0] for old in same) >= trial.samples[-1][0] - trial.samples[0][0]:
            return
        for old in same:
            presses.entity_presses.remove(old)
        presses.entity_presses.append(trial)


@invariant("agency.settling_does_not_end_an_independent_observation", scope="agency",
           owner="core/agency/what_a_press_does.py", observational=False)
def _settled_trial_invariant() -> tuple:
    presses = WhatAPressDoes()
    body = SimpleNamespace(number=1, kind=0, born=0., seen=1., x=20., y=20.,
                           vx=0., vy=0., w=10., h=10., path=[])
    presses.pressed('a', 1., [body], epoch=1, independent=True)
    for i in range(1, 13):
        body.seen = 1. + i * .05
        presses.saw({1: body}, body.seen)
    assert len(presses.by_number[('a', 1)]) == 1
    assert presses.by_number[('a', 1)][0][-1][0] < .3
    assert presses.entity_presses[0].ended == body.seen
    presses.pressed('b', 1.61, [body], epoch=1, independent=False)
    assert all(w.key == 'b' for w in presses.watching)
    assert presses.entity_presses[0].ended == 1.6
    return ()


@invariant("agency.only_delivered_input_starts_a_control_trial", scope="agency",
           owner="core/agency/playing_as_it_happens.py", observational=False)
def _unchanged_input_invariant() -> tuple:
    from core.agency.playing_as_it_happens import _hold

    run = SimpleNamespace(held='q', held_since=1., held_trying=False)
    before = vars(run).copy()
    attempt = _hold(None, run, None, 'q', 2., trying=True)
    try:
        attempt.send(None)
    # not a failure: an attempt that ends at once is what this checks
    except StopIteration:
        pass
    else:
        raise AssertionError('An unchanged input attempted another delivery')
    finally:
        attempt.close()
    assert vars(run) == before
    return ()
