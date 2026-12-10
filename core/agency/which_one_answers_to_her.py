"""Which of the things on screen is hers, found by what answers when she acts.

In a game that runs on its own, everything moves. The ball moves, the other
paddle moves, the clouds move. One thing moves because she pressed a key, and
it is the only thing whose movement depends on which key she is holding.

That is a measurement, and an old one in animal learning: contingency. For
each thing, its speed is collected under each key she was holding at the time.
If the speeds differ more between keys than they vary under any one key, the
thing answers to her. The ball's speed is the same whatever she holds; her
paddle's is up under one key and down under another. The ratio of those two
spreads is the F statistic of a one-way analysis of variance, and the thing
with the largest one, well clear of chance, is hers.

The test holds only while the keys are chosen without looking. Once she plays,
she presses up because the ball is going up, and then the ball's speed depends
on her keys too: her own choices make the ball look like hers. So only the
pictures taken while she is trying keys, in a fixed order whatever is on the
screen, go into the test. Every picture of her own thing still says what each
key does to it, in pixels a second, which is what a plan needs. A key that moves nothing may still make something: a shot
that appears beside her and flies off. That is found the same way, by what
turns up near her just after the key and not otherwise.

Nothing here is told which thing is hers, or which keys do what.
"""
from __future__ import annotations

import logging
import math
import statistics
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from core.agency.a_contrast_that_meets_both_tests import strongest_eligible_contrast
from core.agency.causal_identification import (
    UNSEEN_AT_MOST_S,
    CausalIdentification,
    within_observed_reach,
)
from core.agency.control_across_visible_bodies import (
    JointControlObservation,
    shared_control_observations,
)
from core.agency.controls_measured_on_one_thing import motion_is_resolved, own_control_witness
from core.agency.controls_ready_for_the_motion_model import has_a_measured_response
from core.agency.finding_her_another_way import FoundAnotherWay
from core.agency.response_in_the_body_frame import bound_facing_response, expected_travel
from core.agency.responses_from_measured_intervals import CapturedIntervals, IntervalResponses
from core.agency.what_follows_the_pointer import FollowsThePointer
from core.perception.motion_kept_between_pictures import measured_velocity
from core.perception.parts_when_things_touch import same_colour_mix
from core.perception.position_from_the_same_points import measured_position
from core.perception.translation_from_visible_support import motion_status, motion_was_measured
from core.perception.what_moves_in_the_picture import TOLD_FROM_STANDING_PX
from core.verify import invariant

logger = logging.getLogger(__name__)

__all__ = ["Makes", "WhichIsHers", "last_moved", "ways_carried"]

#: How long after a key is pressed its effect shows in a picture: one frame of
#: the game and one of the picture being taken.
RESPONSE_S = 0.05

#: The F ratio a thing's speeds must reach to count as answering to her. At
#: the sample sizes here, chance stays under 5 for three keys with fifty
#: samples (the 1% point of F(2, 50) is 5.06); this is four times that.
ANSWERS = 20.0

#: And the difference has to be a movement, not a jitter: the fastest and
#: slowest key must differ by this many working pixels a second.
REALLY_MOVES = 20.0

#: How soon before her keys stop moving her thing a key that moves nothing must have been pressed to be what switched
#: them to another of hers: the time it takes to find they no longer move it.
SWITCHED_WITHIN_S = 3.0

#: How lately one of her keys must have moved her thing for its standing still under another to be taken for a wall.
BLOCKED_WHILE_S = 3.0

#: Samples a key needs before it says anything about a thing.
ENOUGH = 4

#: The share of a key's presses that must each bring a thing beside her for
#: the key to be one that makes it.
MADE_EVERY = 0.3

#: Pictures of holding a key over which her thing must mostly not go the
#: key's way before it is taken not to be hers: about a second.
ANSWERING_OVER = 40

#: A push is measured over a press of at least this many settled pictures, this many seconds apart first to last (a key
#: tried is held 0.45 s, of which what comes after it settles is a quarter of a second at most); and
#: a push is as good as the speed it gives in this many seconds, for how much it moves her.
#: How often whether her thing is carried is looked at again, in seconds.
CARRIED_CHECKED_EVERY_S = 1.0
PUSH_PICTURES = 4
PUSH_OVER_S = 0.15
PUSHED_FOR_S = 0.5

@dataclass
class Makes:
    """What pressing a key brings into the picture beside her."""

    key: str
    kind: int
    vx: float
    vy: float
    times: int


@dataclass(frozen=True)
class _Tap:
    key: str
    began: float
    completed: float
    origin: tuple[float, float]


#: The speed of a thing is a line through its last 0.15 s of places, so for
#: that long after a key changes (and the game's frame to answer) it still
#: shows the key before.
SETTLE_S = 0.15 + RESPONSE_S

#: Keys named for a way, and the way, in the picture's own axes (down is down the picture).
WAYS = {"up": (0.0, -1.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "right": (1.0, 0.0)}

#: How many keys named for ways a thing must go the way of, each pressed, and none against, to be hers by that.
WAYS_AGREEING = 3

#: How nearly along a key's way a thing must go to have gone its way: within about 45 degrees.
ALONG = 0.7


@dataclass
class _Speeds:
    by_key: dict[str, list[tuple[float, float]]] = field(default_factory=lambda: defaultdict(list))
    #: The same speeds by the press of a key they were taken in, once settled.
    by_press: dict[tuple[str, float], list[tuple[float, float]]] = field(default_factory=dict)
    #: Speeds taken while the thing was not held against the end of its way.
    free: dict[str, list[tuple[float, float]]] = field(default_factory=lambda: defaultdict(list))
    lowest: list[float] = field(default_factory=lambda: [math.inf, math.inf])
    highest: list[float] = field(default_factory=lambda: [-math.inf, -math.inf])
    #: When a key was last seen to move it.
    moved_at: float = -math.inf
    #: The speeds of each settled press with when each was taken: how much faster it went under the press.
    timed: dict[tuple[str, float], list[tuple[float, float, float]]] = field(default_factory=dict)
    #: How many of each press's speeds were taken up against something: a press that met a wall says nothing of its key.
    pinned_in: dict[tuple[str, float], int] = field(default_factory=dict)
    interrupted: set[tuple[str, float]] = field(default_factory=set)
    ended: set[tuple[str, float]] = field(default_factory=set)
    sealed_by_gap: set[tuple[str, float]] = field(default_factory=set)
    #: Later continuous intervals belong to the original physical press.
    resumed_samples: dict[tuple[str, float], list[tuple[float, float, float]]] = field(default_factory=dict)
    resumed_pushes: dict[tuple[str, float], tuple[tuple[float, float, float], ...]] = field(default_factory=dict)
    resumed_through: dict[tuple[str, float], float] = field(default_factory=dict)
    intervals: IntervalResponses = field(default_factory=IntervalResponses)
    last_family_reading: Any = None

    def end(self, key: str, began: float, *, physical: bool = True) -> None:
        """Keep the measured prefix; later inputs cannot extend or contradict it."""
        if physical:
            self.intervals.end((key, began))
        self.sealed_by_gap.discard((key, began))
        self.resumed_samples.pop((key, began), None)
        self.resumed_through.pop((key, began), None)
        self.ended.add((key, began))
        if len(self.ended) > 80:
            oldest = min(self.ended, key=lambda value: value[1])
            self.ended.remove(oldest)
            self.sealed_by_gap.discard(oldest)

    def unseen(self, key: str, began: float, *, contradicted: bool = False) -> None:
        """Close a measured prefix at a gap; restart an incomplete one or retire a contradiction.

        Offline 2026-10-12 a missing reading deleted two measured movements
        under one press. Keep that interval without extending it across the
        gap. A contradiction before the input ends still retires the trial.
        """
        press = (key, began)
        self.intervals.unseen(press, contradicted=contradicted)
        self.resumed_samples.pop(press, None)
        if press in self.ended:
            if not contradicted or press not in self.sealed_by_gap:
                return
        elif not contradicted and self._has_measured_prefix(press):
            self.end(key, began, physical=False)
            self.sealed_by_gap.add(press)
            return
        if contradicted:
            self.interrupted.add(press)
            self.resumed_pushes.pop(press, None)
            self.resumed_through.pop(press, None)
        self.sealed_by_gap.discard(press)
        if len(self.interrupted) > 80:
            self.interrupted.remove(min(self.interrupted, key=lambda value: value[1]))
        for kept in (self.by_press, self.timed, self.pinned_in):
            kept.pop(press, None)

    def _resume_sample(self, press: tuple[str, float], when: float | None, vx: float, vy: float, *,
                       settled: bool, pinned: bool) -> None:
        """Keep a later interval separate; never create a second input receipt."""
        for kept in (self.resumed_samples, self.resumed_pushes, self.resumed_through):
            for old in tuple(kept):
                if old not in self.timed:
                    del kept[old]
            while len(kept) > 80:
                del kept[min(kept, key=lambda value: value[1])]
        if when is None or not math.isfinite(when):
            self.resumed_samples.pop(press, None)
            return
        retained = self.resumed_pushes.get(press, self.timed.get(press, ()))
        through = self.resumed_through.get(press, retained[-1][0] if retained else press[1])
        if when <= max(press[1], through):
            return
        self.resumed_through[press] = when
        if not settled or pinned or not all(math.isfinite(v) for v in (vx, vy)):
            self.resumed_samples.pop(press, None)
            return
        samples = self.resumed_samples.setdefault(press, [])
        samples.append((when, vx, vy))
        del samples[:-128]
        if len(samples) >= PUSH_PICTURES and samples[-1][0]-samples[0][0] >= PUSH_OVER_S:
            best = self.resumed_pushes.get(press, ())
            if (not best or len(samples) > len(best)
                    or len(samples) == len(best) and samples[-1][0]-samples[0][0] > best[-1][0]-best[0][0]):
                self.resumed_pushes[press] = tuple(samples)

    def push_samples(self, press: tuple[str, float]) -> Sequence[tuple[float, float, float]]:
        """One continuous interval per physical input; missing stretches are never joined."""
        candidates = [samples for samples in (self.timed.get(press, ()), self.resumed_pushes.get(press, ()))
                      if len(samples) >= PUSH_PICTURES and samples[-1][0]-samples[0][0] >= PUSH_OVER_S]
        return max(candidates, key=lambda samples: (len(samples), samples[-1][0]-samples[0][0])) if candidates else ()

    def _has_measured_prefix(self, press: tuple[str, float]) -> bool:
        """Two finite settled samples must have distinct measured times within this press."""
        values, timed = self.by_press.get(press, ()), self.timed.get(press, ())
        if len(values) < 2 or len(timed) != len(values) or not math.isfinite(press[1]):
            return False
        return (all(math.isfinite(v) for sample in timed for v in sample)
                and all(tuple(sample[1:]) == tuple(value) for sample, value in zip(timed, values, strict=True))
                and timed[0][0] > press[1]
                and all(b[0] > a[0] for a, b in zip(timed, timed[1:], strict=False)))

    def add(self, key: str, vx: float, vy: float, *, press: float | None = None, pinned: bool = False,
            settled: bool = True, position: tuple[float, float] | None = None, at: float | None = None,
            when: float | None = None) -> None:
        if press is not None:
            if (key, press) in self.interrupted:
                return
            if (key, press) in self.ended:
                if (key, press) in self.sealed_by_gap:
                    self._resume_sample((key, press), when, vx, vy, settled=settled, pinned=pinned)
                return
        if press is not None and when is not None:
            earlier = self.timed.get((key, press), ())
            if not math.isfinite(when) or earlier and when <= earlier[-1][0]:
                return
        if position is not None:
            for axis, (place, speed) in enumerate(zip(position, (vx, vy), strict=True)):
                self.lowest[axis] = min(self.lowest[axis], place)
                self.highest[axis] = max(self.highest[axis], place)
                if (self.highest[axis] - self.lowest[axis] > 10.0
                        and min(place - self.lowest[axis], self.highest[axis] - place) < 1.5
                        and abs(speed) < REALLY_MOVES):
                    pinned = True
        if at is not None and math.hypot(vx, vy) >= REALLY_MOVES:
            self.moved_at = at
        if not pinned and settled and at is not None and math.hypot(vx, vy) < REALLY_MOVES:
            # Under a key that has moved it, a thing that does not go, while its other keys still move it, is up
            # against something (a wall, a ledge), wherever in its range it is: LIVE 2026-10-07 a hero walked into a
            # room's walls until the arrows it had gone by were taken to do nothing, and it stood in the middle of the
            # room. Where no key has moved it for a while, it is not taken to be blocked: it may not be hers at all.
            known = self.typical(key)
            pinned = known is not None and math.hypot(*known) > REALLY_MOVES and at - self.moved_at <= BLOCKED_WHILE_S
        for kept in (self.by_key[key], *(() if pinned or not settled else (self.free[key],))):
            kept.append((vx, vy))
            if len(kept) > 200:
                del kept[:100]
        if press is not None:
            self.by_press.setdefault((key, press), []).append((vx, vy))
            if len(self.by_press) > 80:
                del self.by_press[next(iter(self.by_press))]
            if pinned:
                self.pinned_in[(key, press)] = self.pinned_in.get((key, press), 0) + 1
                if len(self.pinned_in) > 80:
                    del self.pinned_in[next(iter(self.pinned_in))]
            if when is not None:
                self.timed.setdefault((key, press), []).append((when, vx, vy))
                if len(self.timed) > 80:
                    del self.timed[next(iter(self.timed))]

    def pushes(self) -> dict[str, list[tuple[float, float]]]:
        """How much faster it went under each press, in working pixels a second each second, by key.

        A thing carried on by its own going and pushed by her keys (a lander's
        thrust, a ship's engine, a skater's push) does not go at a pace of
        each key's: it goes faster and faster the key's way while the key is
        down, and on as it was going when it is let go. Its pace under a key
        is whatever it was going at before, give or take; its push is the
        key's. LIVE 2026-10-09 a lander falling under her arrows answered to
        none of them by its pace, and she never found it was hers.
        """
        out: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for key, began in self.timed:
            samples = self.push_samples((key, began))
            if len(samples) < PUSH_PICTURES or samples[-1][0] - samples[0][0] < PUSH_OVER_S:
                continue
            middle = statistics.fmean(sample[0] for sample in samples)
            spread = sum((sample[0] - middle) ** 2 for sample in samples)
            if spread <= 0.0:
                continue
            out[key].append((sum((t - middle) * vx for t, vx, _vy in samples) / spread,
                             sum((t - middle) * vy for t, _vx, vy in samples) / spread))
        return out

    def push(self, key: str) -> tuple[float, float] | None:
        """The middle push under a key, from two of its presses or more; None until then."""
        measured = self.intervals.push(key, statistic_over=ANSWERS, effect_over=REALLY_MOVES)
        if measured is not None:
            return measured
        pushes = self.pushes().get(key) or []
        if len(pushes) < 2:
            return None
        return statistics.median(p[0] for p in pushes), statistics.median(p[1] for p in pushes)

    def by_push(self) -> tuple[float, float]:
        """F over presses by push, and the widest gap between two keys' pushes as the speed it gives in PUSHED_FOR_S."""
        groups = {key: values for key, values in self.pushes().items() if len(values) >= 2}
        if len(groups) < 2:
            return self.intervals.contrast()
        f, gap = _contingency(groups)
        return strongest_eligible_contrast(((f, gap * PUSHED_FOR_S), self.intervals.contrast()),
                                          statistic_over=ANSWERS, effect_over=REALLY_MOVES)

    def ratio(self) -> tuple[float, float]:
        """F over presses, and the largest difference between two keys' mean speeds.

        One press of a key is one sample. The pictures taken while a key was
        held are not separate trials of it: a ball that bounced between two
        presses moves one way through every picture of the first and the
        other way through every picture of the second, and counted a picture
        at a time it answered to the keys better than her paddle did (offline
        2026-10-04, one run in three). Counted a press at a time, the ball's
        presses of one key disagree with each other and her paddle's do not.
        """
        presses: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (key, _began), values in self.by_press.items():
            if len(values) >= 2:
                presses[key].append(_mean(values))
        # Each key needs repeated trials. One transient object seen during
        # one press can otherwise produce an enormous ratio by chance.
        groups = {key: values for key, values in presses.items() if len(values) >= 2}
        if len(groups) < 2:
            return 0.0, 0.0
        # Which way it went under each key, against doing nothing too: a thing that goes on by itself goes on in the
        # rests, and that keeps its chance agreements with her keys from counting (a guard pacing, a ball bouncing).
        by_way = _contingency(groups)
        # And how fast it went in all, under her keys only: a press that lifts a thing and lets it fall averages out to
        # going nowhere, though it went somewhere every time and nowhere under any other key; and its fall goes on into
        # the rest after it, so a rest is no trial of doing nothing for it (offline 2026-10-09, a runner's ratio 2.2).
        # Doing nothing stays in where fewer than two keys have been tried, being then the only thing to compare with.
        keyed = {key: values for key, values in groups.items() if key} if sum(1 for key in groups if key) >= 2 else groups
        by_pace = _contingency({key: [(math.hypot(*value), 0.0) for value in values] for key, values in keyed.items()})
        from core.agency.an_input_answers_relative_to_motion import (
            response_by_travel_speed,
            response_in_motion_coordinates,
        )

        return strongest_eligible_contrast((by_way, by_pace, self.by_push(), response_in_motion_coordinates(self),
            response_by_travel_speed(self)), statistic_over=ANSWERS, effect_over=REALLY_MOVES, strict=True)

    def carried(self) -> bool:
        """Whether it answers to her keys by how they push it, more than by the pace it goes under each, and goes on
        when a key is let go: it is carried on by its own going (see `pushes`)."""
        from core.agency.why_a_motion_history_is_called_carried import read_motion_family

        self.last_family_reading = read_motion_family(self, statistic_over=ANSWERS, effect_over=REALLY_MOVES)
        return self.last_family_reading.accelerated

    def _stops_when_let_go(self) -> bool:
        """Whether, let go of while going, it mostly stopped dead: a paddle does, and a thing carried on by its own
        going goes on as it was. Offline 2026-10-12 a paddle held into the ends of its way slowed alike at every long
        press, that read as a push, and it was taken for a thing carried on by its own going."""
        stopped = went_on = 0
        presses = list(self.timed.items())
        for ((key, _began), held), ((after, _then), rest) in zip(presses, presses[1:], strict=False):
            if not key or after or len(held) < 2 or len(rest) < LET_GO_SEEN_AFTER + 2:
                continue
            going = math.hypot(*_mean([(vx, vy) for _t, vx, vy in held[-2:]]))
            if going < REALLY_MOVES:
                continue  # let go of up against something, or still: says nothing
            # A picture or two after it is let go, past what the pictures a step behind still show of the press.
            then = math.hypot(*_mean([(vx, vy) for _t, vx, vy in rest[LET_GO_SEEN_AFTER:LET_GO_SEEN_AFTER + 2]]))
            stopped, went_on = (stopped + 1, went_on) if then < 0.5 * going else (stopped, went_on + 1)
        return stopped >= 2 and stopped > went_on

    def _by_pace_alone(self) -> float:
        """F over presses by pace, of those that were not mostly up against the end of its way: a paddle held into the
        top goes nowhere under "up" there, and its slowing at every long press reads as a push. Offline 2026-10-12 a
        paddle was taken that way for a thing carried on by its own going, and her keys then moved it nowhere."""
        presses: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for (key, began), values in self.by_press.items():
            if len(values) >= 2 and 2 * self.pinned_in.get((key, began), 0) < len(values):
                presses[key].append(_mean(values))
        groups = {key: values for key, values in presses.items() if len(values) >= 2}
        return _contingency(groups)[0] if len(groups) >= 2 else 0.0

    def typical(self, key: str) -> tuple[float, float] | None:
        """The middle speed under a key: a picture matched to the wrong thing does not move it.

        Taken from the pictures in which the thing was free to move, where
        there are enough: held against the top of its way, the up key moves a
        paddle nowhere, and a plan that holds up into the top for a while
        should not conclude that up does nothing.
        """
        # A blocked or unsettled observation cannot establish what a key does.
        # Keep it in the history, but leave the control unknown for another try.
        values = self.free.get(key) or []
        if len(values) < ENOUGH:
            return None
        middle = statistics.median(v[0] for v in values), statistics.median(v[1] for v in values)
        # A way is a key that moved her alike at two presses or more. At one, the pictures may have been of
        # something else: offline 2026-10-09 a block passing through a runner was followed as her for a moment while
        # she held left, left was learned to move her, and she held it to get out of the way of every block after.
        # Overruled only by presses enough to say so: two of them seen, and fewer than two that moved her alike.
        # A press made up against a wall is not one that moved her otherwise: offline 2026-10-11 in rooms seen from
        # above, two presses of left into a wall overruled the one that had moved her, and she never went left again.
        presses = [_mean(kept) for (pressed, began), kept in self.by_press.items()
                   if pressed == key and len(kept) >= 2 and 2 * self.pinned_in.get((pressed, began), 0) < len(kept)]
        if math.hypot(*middle) > REALLY_MOVES and len(presses) >= 2:
            alike = [mean for mean in presses
                     if math.hypot(*mean) > REALLY_MOVES and mean[0] * middle[0] + mean[1] * middle[1] > 0]
            if len(alike) < 2:
                return 0.0, 0.0
        return middle


#: How many pictures after a key is let go its thing is first looked at for going on: the first may still show the press.
LET_GO_SEEN_AFTER = 2


def _contingency(groups: dict[str, list[tuple[float, float]]]) -> tuple[float, float]:
    """The F ratio of a one-way analysis of variance over the keys' presses, and the widest gap between two keys' means."""
    means = {key: _mean(values) for key, values in groups.items()}
    everyone = [value for values in groups.values() for value in values]
    grand = _mean(everyone)
    between = sum(len(groups[key]) * _apart2(means[key], grand) for key in groups)
    within = sum(_apart2(value, means[key]) for key, values in groups.items() for value in values)
    k, n = len(groups), len(everyone)
    if n <= k:
        return 0.0, 0.0
    f = (between / (k - 1)) / max(1e-6, within / (n - k))
    return f, max(math.dist(a, b) for a in means.values() for b in means.values())


def _ambiguous_controls_remain_unknown() -> bool:
    speeds = _Speeds()
    for _ in range(20):
        speeds.add("a", 0.0, 0.0, pinned=True)
        speeds.add("b", 0.0, 80.0, settled=False)
    unknown = speeds.typical("a") is None and speeds.typical("b") is None
    for _ in range(ENOUGH):
        speeds.add("a", 80.0, 0.0)
    return unknown and speeds.typical("a") == (80.0, 0.0)


@invariant("agency.ambiguous_controls_remain_unknown", scope="agency",
           owner="core/agency/which_one_answers_to_her.py", observational=False)
def _control_measurement_invariant() -> tuple:
    assert _ambiguous_controls_remain_unknown(), "blocked or unsettled motion established a control"
    return ()


@invariant("agency.control_samples_have_distinct_times", scope="agency",
           owner="core/agency/which_one_answers_to_her.py", observational=False)
def _control_sample_custody_invariant() -> tuple:
    speeds = _Speeds()
    for at in (.2, .3, .4, .4, .3, math.nan, math.inf):
        speeds.add("a", 0., at * 10., press=0., when=at)
    assert len(speeds.by_press[("a", 0.)]) == 3
    assert len(speeds.timed[("a", 0.)]) == 3
    assert not speeds.pushes()
    speeds.add("a", 0., 5., press=0., when=.5)
    assert math.dist(speeds.pushes()["a"][0], (0., 10.)) < 1e-9
    return ()


#: How far, in working pixels, the pointer must have gone each way along an
#: axis (and at least a third as far back as there) before what followed it
#: can be told from what was going that way anyway.
THERE_AND_BACK = 10.0


def _measured_along(pairs: list[tuple[float, float, float, float]], extent: tuple[float, float] | None = None) -> tuple[bool | None, bool | None]:
    """Along which axes a thing's place goes with the pointer's; None where it cannot be told.

    Correlation above 0.9 and slope near one, over a stretch in which the
    pointer went both ways. A pointer swept one way while a ball crosses the
    same way correlates with the ball perfectly: offline 2026-10-04 the other
    side's paddle, chasing the ball, was taken for hers, and three games were
    lost steering the mouse. Only something that turns when the pointer turns
    is following it.
    """
    import numpy as np

    data = np.asarray(pairs[-60:], dtype=np.float64)
    along: list[bool | None] = []
    for axis in (0, 1):
        pointer, thing = data[:, axis], data[:, 2 + axis]
        steps = np.diff(pointer)
        there, back = float(steps[steps > 0].sum()), float(-steps[steps < 0].sum())
        if min(there, back) < max(THERE_AND_BACK, max(there, back) / 3):
            along.append(None)
            continue
        if pointer.std() < 5.0 or thing.std() < 5.0:
            along.append(False)
            continue
        r = float(np.corrcoef(pointer, thing)[0, 1])
        slope = float(np.polyfit(pointer, thing, 1)[0])
        # And it is where the pointer is, along that axis. A thing the mouse
        # moves is put under it; a target sliding to and fro on its own can
        # keep pace with a sweep for a while, offline 2026-10-04, but it is
        # wherever it happens to be.
        near = extent is None or float(np.median(np.abs(thing - pointer))) < UNDER_THE_POINTER * extent[axis]
        along.append(r > 0.9 and 0.5 < slope < 2.0 and near)
    return along[0], along[1]


def _chases_along(pairs: list[tuple[float, float, float, float]]) -> tuple[bool | None, bool | None]:
    """Along which axes a thing heads for where the pointer is, at its own pace: whenever it moves along the axis, it
    moves toward the pointer, and it has gone both ways as the pointer went from one side of it to the other. A boat
    the mouse steers eases toward the mouse, or keeps to its lane, and is never under it: LIVE 2026-10-10 "Nothing here
    follows the mouse" of a boat that did, and its game was lost. A paddle chasing a ball while the pointer is swept
    is not heading for the pointer. None where it cannot be told."""
    import numpy as np

    data = np.asarray(pairs[-60:], dtype=np.float64)
    along: list[bool | None] = []
    for axis in (0, 1):
        went = np.diff(data[:, 2 + axis])
        toward = data[:-1, axis] - data[:-1, 2 + axis]
        use = (np.abs(went) > CHASE_STEP_PX) & (np.abs(toward) > CHASE_GAP_PX)
        if use.sum() < CHASE_SAMPLES or min((toward[use] > 0).sum(), (toward[use] < 0).sum()) < CHASE_SAMPLES // 3:
            along.append(None)
            continue
        along.append(float(np.mean(np.sign(went[use]) == np.sign(toward[use]))) >= CHASE_SHARE)
    return along[0], along[1]


#: How far a thing must go in a picture, and stand from the pointer, for its going to say whether it heads for it; how
#: many such pictures at least; and in what share of them it must go toward the pointer.
CHASE_STEP_PX = 0.5
CHASE_GAP_PX = 3.0
CHASE_SAMPLES = 9
CHASE_SHARE = 0.85


#: Delays at which a page may answer the pointer, in seconds.
POINTER_LAGS_S = (0.0, 0.05, 0.1, 0.2)

#: How far a thing that follows the pointer may stand from it, along the axis
#: it follows, as a share of the picture.
UNDER_THE_POINTER = 0.1


def _extent(moves: Any) -> tuple[float, float] | None:
    """The picture's width and height in working pixels, where the picture says."""
    shape = getattr(moves, "shape", None)
    return (float(shape[1]), float(shape[0])) if shape else None


def _mean(values: list[tuple[float, float]]) -> tuple[float, float]:
    return sum(v[0] for v in values) / len(values), sum(v[1] for v in values) / len(values)


def _apart2(a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


#: How long her thing may be out of the picture's things (hidden behind or merged with another) and still be hers: as
#: long as a thing unseen can be found again where it was going.
HIDDEN_A_MOMENT_S = UNSEEN_AT_MOST_S

#: How far an edge must go to have moved, and how little to have stayed, in the picture's pixels; how far the end of a
#: gauge that moves must have run over its changes, and how many changes it takes to tell; and how many outlines are
#: kept of each thing.
EDGE_MOVES_PX = 2.5
EDGE_STAYS_PX = 1.0
GAUGE_RUNS_PX = 8.0
FILLS_AFTER = 3
OUTLINES_KEPT = 40


@dataclass
class _HowOutlinesGo:
    """For each thing, how its outline has gone from picture to picture: by one end while the other stayed where it
    was (a bar filling or emptying), or all of it together (a thing going somewhere).

    A body goes about whole, and where it stays about it moves within itself, its edges stirring on every side; a gauge
    fills from one end that stays put, there and nowhere else, for as long as it is seen. LIVE 2026-10-11 a shooter's
    super-shot bar filled while space was held and emptied as the shot went: it answered to space and x, and she took
    it for herself ("I'm the white bar at the top left, moved by space and x") and steered a gauge.
    """

    boxes: dict[int, list[tuple[float, float, float, float]]] = field(default_factory=dict)
    from_an_end: Counter = field(default_factory=Counter)
    whole: Counter = field(default_factory=Counter)

    def saw(self, thing: Any) -> None:
        w, h = float(thing.w), float(thing.h)
        box = (float(thing.x) - w / 2, float(thing.y) - h / 2, float(thing.x) + w / 2, float(thing.y) + h / 2)
        kept = self.boxes.setdefault(thing.number, [])
        before = kept[-1] if kept else None
        kept.append(box)
        del kept[:-OUTLINES_KEPT]
        if before is None:
            return
        for low, high in ((0, 2), (1, 3)):
            went_low, went_high = box[low] - before[low], box[high] - before[high]
            if max(abs(went_low), abs(went_high)) < EDGE_MOVES_PX:
                continue
            if min(abs(went_low), abs(went_high)) <= EDGE_STAYS_PX:
                self.from_an_end[thing.number] += 1
            elif abs(went_low - went_high) <= 2 * EDGE_STAYS_PX:
                self.whole[thing.number] += 1

    def a_gauge(self, number: int | None) -> bool:
        """Whether a thing fills and empties from one end that has stayed put for as long as it has been seen, and has
        seldom gone whole: a gauge, not a body."""
        if number is None or self.from_an_end[number] < FILLS_AFTER or self.whole[number] * 2 > self.from_an_end[number]:
            return False
        boxes = self.boxes.get(number) or []
        if len(boxes) < 2:
            return False
        runs = [(max(box[low] for box in boxes) - min(box[low] for box in boxes),
                 max(box[high] for box in boxes) - min(box[high] for box in boxes)) for low, high in ((0, 2), (1, 3))]
        for along, (low_runs, high_runs) in enumerate(runs):
            # And across the way it fills, it holds still, as wide as it ever was: a painter running about leaves a trail
            # that grows from where it began, but it grows across as well. Offline 2026-10-12 a boy painting the ground
            # was found by his keys four times and each time taken for a gauge.
            across = runs[1 - along]
            if (min(low_runs, high_runs) <= EDGE_STAYS_PX and max(low_runs, high_runs) >= GAUGE_RUNS_PX
                    and max(across) <= 2 * EDGE_STAYS_PX):
                return True
        return False

    def forget_all_but(self, numbers: Any) -> None:
        for number in [n for n in {*self.boxes, *self.from_an_end, *self.whole} if n not in numbers]:
            self.boxes.pop(number, None)
            self.from_an_end.pop(number, None)
            self.whole.pop(number, None)


class WhichIsHers(FollowsThePointer, FoundAnotherWay):
    """Keeps, for each thing and each kind of thing, how it moved under each key."""

    def __init__(self) -> None:
        self.identification = CausalIdentification(statistic_over=ANSWERS, effect_over=REALLY_MOVES)
        self._held: deque = deque(maxlen=400)
        self._by_thing: dict[int, _Speeds] = defaultdict(_Speeds)
        self._by_kind: dict[int, _Speeds] = defaultdict(_Speeds)
        self.joint_control: tuple[JointControlObservation, ...] = ()
        #: Keys after which her keys moved another of hers: what changes which of several she plays.
        self.switches: set[str] = set()
        #: The last key tapped and when, kept past the taps' own window: a switch is found out a second or two later.
        self.last_tapped: tuple[str, float] = ("", -math.inf)
        #: Until when a press made beside the key held is still moving her: what she does then is not that key's.
        self._beside_until = -math.inf
        #: How whichever thing was hers at the time moved under each key. Not
        #: by kind: the other player's paddle looks just like hers.
        self._hers = _Speeds()
        self.number: int | None = None
        self.kind: int | None = None
        self.last_seen: tuple[float, float] | None = None
        self.last_seen_at = -math.inf
        #: When her thing was last seen to have gone somewhere while a key was held, however far apart the pictures:
        #: where pictures come too far apart for her going to be measured, that it went is still seen.
        self.went_at = -math.inf
        self._remembered: int | None = None
        self.last_velocity = (0.0, 0.0)
        self.last_size = 0.0
        self.lowest: list[float] = [math.inf, math.inf]
        self.highest: list[float] = [-math.inf, -math.inf]
        self._taps: list[_Tap] = []
        self._births_seen: deque[tuple[int, float]] = deque(maxlen=400)
        self._made: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
        self._emission_delays: dict[tuple[str, int], dict[float, float]] = defaultdict(dict)
        self._pressed: dict[str, int] = defaultdict(int)
        self.makes: dict[str, Makes] = {}
        self._pointer: list[tuple[float, float, float]] = []
        self._followed: dict[tuple[int, float | None], list[tuple[float, float, float]]] = defaultdict(list)
        self._looked = 0
        self._sighted: tuple[int, float | None] | None = None
        self.follows_pointer = False
        self._new_screen_at = -math.inf
        #: The axes along which it follows: a paddle under the pointer may follow only across.
        self.follows_along: tuple[bool, bool] = (False, False)
        self._since_believed: list[tuple[float, float, float]] = []
        #: Things found not to be hers after all, and when the last was found out.
        self.not_mine: set[int] = set()
        self.lost_at = -math.inf
        self.last_shape: tuple[float, float] | None = None
        self.last_look: tuple[float, ...] | None = None
        self._answered: dict[str, list[float]] = {}
        self._answered_by: tuple | None = None
        self._expecting: dict[str, tuple[float, float]] = {}
        #: Whether her thing is carried on by its own going and pushed by her keys (see `_Speeds.pushes`), and when that
        #: was last looked at.
        self.carried = False
        self.motion_family_reading = None
        self._carried_checked = -math.inf
        self._outlines = _HowOutlinesGo()
        self._capture_intervals = CapturedIntervals()

    # -- what she did ------------------------------------------------------

    def holding(self, key: str, at: float, *, trying: bool = False) -> None:
        """She is holding ``key`` from ``at`` on ("" for nothing); ``trying`` when it was not chosen by looking."""
        if not self._held or self._held[-1][1:] != (key, trying):
            self._held.append((at, key, trying))

    def tapped(self, key: str, at: float, *, began: float | None = None) -> None:
        began = at if began is None else began
        if not math.isfinite(began) or not math.isfinite(at) or began > at:
            raise ValueError("an input receipt must have a finite ordered delivery interval")
        self.last_tapped = (key, at)
        if self.last_seen is not None:
            self._taps.append(_Tap(key, began, at, self.last_seen))
            self._pressed[key] += 1

    def pressed_beside(self, until: float) -> None:
        """A press made beside the key held moves her until ``until``: that motion teaches nothing of the held key.

        Offline 2026-10-09 a runner held "up" and pressed space to clear a
        block; the jump was put down to up, up was learned to lift her and then
        to drop her, and holding it without jumping she disowned her own body.
        """
        self._beside_until = max(self._beside_until, until)

    def _held_at(self, at: float) -> tuple[float, str, bool] | None:
        if hasattr(at, 'lower') and hasattr(at, 'upper'):
            lower, upper = at.lower, at.upper
            if lower is None:
                return None
            if (not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lower, upper))
                    or not lower <= at <= upper):
                return None
            before, after = self._held_at(float(lower)), self._held_at(float(upper))
            return before if before == after else None
        for began, key, trying in reversed(self._held):
            if began <= at:
                return began, key, trying
        return None

    def _answering(self, thing: Any, key: str, held_for: float, at: float) -> None:
        """Whether the thing she takes for hers goes the way her key sends it; if it keeps not, it is not hers.

        What a key does is known; while she holds it, her thing should go
        that way, unless it is against the end of its way. A thing that
        does not, for a second of holding, was taken for hers by mistake:
        offline 2026-10-04, after a game began again she took the score's
        digit for her paddle and steered it for a whole game. She says it was
        not hers and finds hers again.
        """
        if self.follows_pointer or not key or held_for < SETTLE_S or self.carried:
            return
        # What the key was known to do before this thing was taken for hers:
        # its own pictures go into what she knows of her keys, and a thing
        # that never moves would soon teach her that no key moves her.
        faces = bound_facing_response(self)
        faces = faces if faces is not None and faces.turns_her() else None
        model = thing.number, faces.body_epoch if faces is not None else None
        if self._answered_by != model:
            self._answered, self._answered_by, self._expecting = {}, model, {}
        way = expected_travel(faces, key, at) if faces is not None else self._expecting.get(key) or self._hers.typical(key)
        if way is None:
            return
        if faces is None:
            self._expecting[key] = way
        if math.hypot(*way) <= REALLY_MOVES or self._pinned_toward(thing, way):
            return
        heard = self._answered.setdefault(key, [])
        vx, vy, _uncertainty = measured_velocity(thing, at)
        heard.append((vx * way[0] + vy * way[1]) / (way[0] ** 2 + way[1] ** 2))
        del heard[:-ANSWERING_OVER]
        # Judged key by key: a thing none of her keys moves is not hers, but one
        # key taken wrongly for hers is not every key. LIVE 2026-10-05 "left"
        # was believed to move her paddle; holding it moved nothing, and she
        # disowned her own paddle and played the computer's. Two keys that have
        # moved her and do not move it are enough: LIVE 2026-10-07 her hero's
        # track was handed to a vent on the wall, she held up and down at it for
        # a minute, and left and right, never pressed, were never judged.
        keys = (set(faces.along) | set(faces.turning_keys())) if faces is not None else self._hers.free
        moving_keys = {k for k in keys
                       if (v := expected_travel(faces, k, at) if faces is not None else
                           self._expecting.get(k) or self._hers.typical(k)) is not None
                       and math.hypot(*v) > REALLY_MOVES}
        judged = [statistics.median(self._answered[k]) for k in moving_keys
                  if len(self._answered.get(k, [])) >= 3]
        if (sum(map(len, self._answered.values())) >= ANSWERING_OVER and moving_keys
                and len(judged) >= min(2, len(moving_keys)) and all(m < 0.2 for m in judged)):
            logger.info("control identity %s contradicted by keys %s", thing.number, sorted(moving_keys))
            self.identification.reset("observed control contradiction")
            # Just after a key that moves nothing of hers, her keys stopping moving this thing is that key handing them
            # to another of hers (a team's next member, a second ship): this one is still hers to come back to.
            key_before, pressed_at = self.last_tapped
            # Not a key known to make something (a shot): what it does is known, and switching is not it.
            if (key_before and key_before not in moving_keys and key_before not in self.makes
                    and 0.0 <= at - pressed_at <= SWITCHED_WITHIN_S):
                self.switches.add(key_before)
                logger.info("%s handed her keys to another of hers; %s stays hers", key_before, thing.number)
            else:
                self.not_mine.add(thing.number)
            self.number, self.kind, self.lost_at = None, None, at
            # Contradiction invalidates the experiment's attribution. An old
            # rival's correlation cannot inherit her controls or identify it.
            self._by_thing.clear()
            self._by_kind.clear()
            self._hers = _Speeds()
            self._answered = {}
            self._answered_by, self._expecting = None, {}
            self.lowest, self.highest = [math.inf, math.inf], [-math.inf, -math.inf]

    def _pinned_toward(self, thing: Any, way: tuple[float, float]) -> bool:
        """Whether a thing stands at the end of its way in the direction ``way`` sends it."""
        for axis, (place, push) in enumerate(((thing.x, way[0]), (thing.y, way[1]))):
            low, high = self.lowest[axis], self.highest[axis]
            if abs(push) <= REALLY_MOVES or high - low <= 10.0:
                continue
            if (push < 0 and place - low < 1.5) or (push > 0 and high - place < 1.5):
                return True
        return False

    def _pinned(self, thing: Any) -> bool:
        """Whether a thing stands at the end of the way it has been seen to go, not moving off it."""
        for axis, (place, speed) in enumerate(((thing.x, thing.vx), (thing.y, thing.vy))):
            low, high = self.lowest[axis], self.highest[axis]
            if high - low > 10.0 and min(place - low, high - place) < 1.5 and abs(speed) < REALLY_MOVES:
                return True
        return False

    # -- what she saw ------------------------------------------------------

    def recheck_controls(self) -> None:
        """Start an independent experiment after inconclusive or contradicted control trials.

        A rejection belongs to the experiment that measured it. New trials
        can establish a response even when an earlier reset or occlusion
        made that same object's response appear absent.
        """
        self.identification.reset("new independent control experiment")
        self.joint_control = ()
        self.number, self.kind, self._sighted = None, None, None
        for kept in (self._by_thing, self._by_kind, self._followed, self.not_mine):
            kept.clear()
        self._hers = _Speeds()
        self._since_believed, self._answered, self._answered_by = [], {}, None
        self._expecting = {}
        self._pointer = []
        self._taps.clear()
        self._made.clear()
        self._emission_delays.clear()
        self._pressed.clear()
        self._births_seen.clear()
        self.follows_pointer, self.follows_along = False, (False, False)
        self.lowest, self.highest = [math.inf, math.inf], [-math.inf, -math.inf]

    def numbered_afresh(self) -> None:
        """The picture's things are numbered from one again: forget what was kept of each by its number.

        Her kind, her shape, where she was and what her keys do stay; which
        number she was does not. Offline 2026-10-04, kept across a game
        beginning again, her paddle's number belonged to the ball in the new
        game, and she steered the ball for a game.
        """
        self.identification.reset("observation identities renumbered")
        self.joint_control = ()
        self._capture_intervals = CapturedIntervals()
        self.number, self._sighted = None, None
        self._taps.clear()
        self._made.clear()
        self._emission_delays.clear()
        self._pressed.clear()
        self._births_seen.clear()
        for kept in (self._by_thing, self._followed, self.not_mine):
            kept.clear()
        self._outlines = _HowOutlinesGo()
        self._since_believed, self._answered, self._answered_by = [], {}, None

    def _lost_sight(self, at: float) -> None:
        """Her thing is gone with nothing continuing it: which one is hers is unknown until a new trial of her keys.

        What she is (her kind, her shape) and what her keys do stay: an end
        screen or a game begun again hides her and draws her afresh, and the
        game's controls did not change with it. Which thing is hers does not
        stay; nothing of her kind far from where she was takes her place
        without the new trial. Offline 2026-10-06, every control she had
        measured was forgotten at a game's end screen, the watch never tried
        her keys again, and three of five faults went unseen.
        """
        logger.info("lost sight of her thing %s, unseen for %.2fs", self.number, at - self.last_seen_at)
        self.number, self._sighted, self.lost_at = None, None, at
        self._since_believed, self._answered, self._answered_by, self._expecting = [], {}, None, {}

    def lost(self) -> bool:
        """Whether she knows what she is but not which thing on the screen she is now."""
        return self.number is None and self.kind is not None and not self.follows_pointer

    def _found_by_her_controls(self, moves: Any) -> int | None:
        """Lost from sight, the one thing of her look whose trial presses go as her measured keys say they will.

        What her keys do was measured on her before she was lost, so each
        trial press predicts how her thing moves. A thing that went as two
        presses with different predictions said, one of them a movement, and
        against none, is hers again, where it is the only one. A new
        experiment from nothing takes eight presses; offline 2026-10-06 her
        track broke mid-game and she was without herself for twenty seconds.
        Only trial presses count (they are all ``_by_thing`` holds): a press
        her play chose follows the ball, and the ball would seem to answer.
        """
        fits = []
        for number, speeds in self._by_thing.items():
            thing = moves.things.get(number)
            if thing is None or number in self.not_mine or not self._her_shape(thing):
                continue
            if not motion_is_resolved(speeds, TOLD_FROM_STANDING_PX):
                continue
            agreed: list[tuple[float, float]] = []
            against = False
            for (key, _began), values in speeds.by_press.items():
                expected = self._hers.typical(key)
                if expected is None or len(values) < 2:
                    continue
                seen = _mean(values)
                if math.dist(seen, expected) <= max(REALLY_MOVES, 0.35 * math.hypot(*expected)):
                    agreed.append(expected)
                elif math.hypot(*seen) > REALLY_MOVES:
                    against = True  # went somewhere her key does not send her
                    break
                # Still under a key that moves her: held against an end, not evidence either way.
            moved = any(math.hypot(*way) > REALLY_MOVES for way in agreed)
            if not against and moved and any(math.dist(a, b) > REALLY_MOVES for a in agreed for b in agreed):
                fits.append(number)
        if len(fits) != 1:
            return None
        self.identification.receipts.append({"epoch": self.identification.epoch, "reason": "her measured controls predicted its trial presses",
                                             "selected": fits[0]})
        return fits[0]

    def saw(self, moves: Any, happened: list[dict[str, Any]], at: float) -> None:
        self.joint_control = ()
        self._capture_intervals.remember(at)
        if any(h.get("what") == "new screen" for h in happened):
            self._new_screen_at = at
        if self.number is not None and self.number not in moves.things and not self.follows_pointer:
            nearby = self._one_of_her_kind(moves, at)
            if nearby is None and at - self.last_seen_at < HIDDEN_A_MOMENT_S:
                # Hidden a moment, behind or across another thing, she is who she was, and is looked for again in the
                # next picture: offline 2026-10-11 three flying girls crossing one another merged for a few pictures,
                # and she was lost and found again as another thing every second, her keys learned afresh each time.
                pass
            else:
                # A missing track cannot hand its old trial scores to a rival.
                # Nearby visual continuity may retain the measured controls;
                # otherwise a new independent experiment must establish them.
                self.identification.reset("established track absent")
                self._by_thing.clear()
                self._by_kind.clear()
                if nearby is None:
                    self._lost_sight(at)
                else:
                    logger.info("her thing %s goes on as %s", self.number, nearby)
                    self.number = nearby
        # A renderer may answer immediately. Delaying the control label can
        # assign the first movement after a change to the previous key.
        # Use the delivered control and exclude its unsettled motion window.
        for thing in moves.things.values():
            if thing.seen == at:
                self._outlines.saw(thing)
        if len(self._outlines.boxes) > 4 * max(8, len(moves.things)):
            self._outlines.forget_all_but(moves.things)
        # Not one found because it went the way of several keys named for ways: no gauge goes up and left and right.
        found_by_ways = any(receipt.get("selected") == self.number and receipt.get("ways") for receipt in
                            list(self.identification.receipts)[-4:])
        if self._outlines.a_gauge(self.number) and self.number not in self.not_mine and not found_by_ways:
            logger.info("her thing %s fills and empties from one end: a gauge, not her", self.number)
            self.not_mine.add(self.number)
            self.identification.reset("her thing is a gauge")
            self.number, self.kind, self.lost_at = None, None, at
            self._hers, self._answered, self._answered_by, self._expecting = _Speeds(), {}, None, {}
        held = self._held_at(at)
        # A screen being drawn afresh moves everything at once, whatever she held.
        if held is not None and at - self._new_screen_at > 0.5:
            began, key, trying = held
            press = began if at - began >= SETTLE_S else None
            for thing in moves.things.values():
                evidence = motion_status(thing, at)
                if evidence != "measured":
                    if thing.number in self._by_thing:
                        self._by_thing[thing.number].unseen(key, began, contradicted=evidence == "contradicted")
                    if thing.number == self.number:
                        self._hers.unseen(key, began, contradicted=evidence == "contradicted")
                    continue
                if thing.born == at:
                    continue
                vx, vy, _uncertainty = measured_velocity(thing, at)
                interval = self._capture_intervals.measured(thing, at, self._held_at, response_s=RESPONSE_S)
                if trying:
                    if interval is not None:
                        self._by_thing[thing.number].intervals.add(interval)
                    else:
                        self._by_thing[thing.number].intervals.unseen((key, began))
                    self._by_thing[thing.number].add(key, vx, vy, press=press,
                                                   settled=press is not None, position=measured_position(thing), when=at)
                    self._by_kind[thing.kind].add(key, vx, vy, press=press,
                                                 settled=press is not None)
                if thing.number == self.number and at >= self._beside_until:
                    if interval is not None and interval.before >= self._beside_until and not self._pinned(thing):
                        self._hers.intervals.add(interval)
                    else:
                        self._hers.intervals.unseen((key, began))
                    self._hers.add(key, vx, vy, pinned=self._pinned(thing), press=press,
                                   settled=press is not None, position=measured_position(thing), at=at, when=at)
                    self._answering(thing, key, at - began, at)
        self._what_follows_the_pointer(moves, at)
        # Hidden a moment, she is not chosen afresh: another thing's trials would hand it her controls.
        hidden = self.number is not None and self.number not in moves.things
        if not self.follows_pointer and not hidden:
            self._decide(moves, at)
        # However she was found (a trial of her keys, her presses moving her kind alike, set back after a loss), whether
        # she is carried by her own going is what her own pushes say, looked at again as they come in, either way: offline
        # 2026-10-12 a paddle's first two presses into the top of its way read as a push, and kept for good, no key of
        # hers was found to move it however many presses said otherwise.
        if self.number is not None and at - self._carried_checked >= CARRIED_CHECKED_EVERY_S:
            self._carried_checked = at
            self.carried = self._hers.carried()
            self.motion_family_reading = (at, self.number, self._hers.last_family_reading)
        elif self.number not in moves.things and not hidden:
            self.number = self._under_the_pointer(moves, at)
        self._remember_own_thing(moves, at)
        self._what_keys_make(moves, happened, at)

    def _decide(self, moves: Any, at: float | None = None) -> None:
        witnesses = []
        world = _how_the_world_went(self)
        for number, speeds in self._by_thing.items():
            if number not in moves.things or not moves.things[number].moved or number in self.not_mine:
                continue
            thing = moves.things[number]
            if not motion_was_measured(thing, getattr(thing, 'seen', None) if at is None else at):
                continue
            if self._outlines.a_gauge(number) or _goes_with_the_world(speeds, world):
                continue
            witness = own_control_witness(number, speeds, epoch=self.identification.epoch,
                                           movement_over=TOLD_FROM_STANDING_PX)
            if witness is not None:
                witnesses.append(witness)
        if len(witnesses) > 1:
            bodies = {item.identity: self._by_thing[item.identity] for item in witnesses}
            self.joint_control = shared_control_observations(
                bodies, {number: moves.things[number].born for number in bodies},
                epoch=self.identification.epoch, since=self._new_screen_at,
                statistic_over=ANSWERS, effect_over=REALLY_MOVES,
            )
            if self.joint_control and self.number is None:
                # Keep probing. The same intervention moving two tracks
                # cannot establish a primary body by comparing their speeds.
                return
        # Keep an established control identity until its own response disproves
        # it. A competing object's old trial score cannot revoke a response
        # she is still measuring on her own object.
        best = self.identification.choose(witnesses, visible=set(moves.things),
                                          established=self.number, excluded=self.not_mine)
        if best is None:
            best = self._the_one_of_a_kind_that_answers(moves, at)
        if best is None:
            best = gone_the_ways_of_the_keys(self, moves)
        if best is None and self.lost():
            best = self._found_by_her_controls(moves)
        if best is not None and best != self.number:
            thing = moves.things[best]
            if not motion_was_measured(thing, getattr(thing, 'seen', None) if at is None else at):
                best = None
        if best is not None:
            if best != self.number:
                logger.info("her thing is %s (was %s): %s", best, self.number, (self.identification.receipts or [{}])[-1].get("reason"))
                for key, values in self._by_thing[best].by_key.items():
                    self._hers.by_key[key].extend(values[-50:])
                for key, values in self._by_thing[best].free.items():
                    self._hers.free[key].extend(values[-50:])
            if best != self.number:
                self.carried = self._by_thing[best].carried()
                self.motion_family_reading = (at, best, self._by_thing[best].last_family_reading)
                self._hers.timed.update({press: list(samples) for press, samples in self._by_thing[best].timed.items()})
                self._hers.resumed_pushes.update(self._by_thing[best].resumed_pushes)
                self._hers.ended.update(self._by_thing[best].ended)
                self._hers.sealed_by_gap.update(self._by_thing[best].sealed_by_gap)
                self._hers.intervals.merge(self._by_thing[best].intervals)
            self.number = best
            self.kind = moves.things[best].kind
        elif self.number not in moves.things and self.kind is not None:
            self.number = self._one_of_her_kind(moves, at)
            if self.number is not None:
                logger.info("her thing goes on as %s, the one of her kind within reach", self.number)
        self._remember_own_thing(moves, at)

    def _remember_own_thing(self, moves: Any, at: float | None) -> None:
        """Keep the observed pose for every established control, including the pointer."""
        mine = moves.things.get(self.number) if self.number is not None else None
        if mine is not None:
            held = self._held_at(at) if at is not None else None
            apart = float(mine.seen) - self.last_seen_at
            if (held is not None and held[1] and mine.number == self._remembered and self.last_seen is not None
                    and apart > 0 and math.dist((mine.x, mine.y), self.last_seen) >= REALLY_MOVES * apart):
                self.went_at = float(at)
            self._remembered = mine.number
            self.last_seen = (mine.x, mine.y)
            if at is not None:
                self.last_seen_at = mine.seen
            vx, vy, _uncertainty = measured_velocity(mine, at)
            self.last_velocity = (vx, vy)
            self.last_size = mine.size
            self.last_shape = (mine.w, mine.h)
            self.last_look = tuple(getattr(mine, "look", ())) or None
            self.kind = mine.kind
            for axis, value in enumerate((mine.x, mine.y)):
                self.lowest[axis] = min(self.lowest[axis], value)
                self.highest[axis] = max(self.highest[axis], value)

    def _one_of_her_kind(self, moves: Any, at: float | None = None) -> int | None:
        """After she was lost, the thing of her kind nearest where she was.

        Or, where nothing of her kind is left, a thing her size close to where
        she was last seen: a kind can be looked at again and changed under her.
        """
        candidates = [t for t in moves.things.values() if t.kind == self.kind and t.number not in self.not_mine
                      and self._her_shape(t) and self.last_seen is not None
                      and same_colour_mix(self.last_look, getattr(t, "look", None)) is not False
                      and self._within_reach(t, at)]
        # Set back somewhere else just after a life was lost, she is the one thing of her kind and shape on the
        # screen, however far from where she was: offline 2026-10-09 she was set back at the start after every loss,
        # was too far from where she had been to be followed, and tried all her keys again to find herself. Only then:
        # without a loss to set her back, a lookalike far off is no more her than any other thing.
        alone = [t for t in moves.things.values() if t.kind == self.kind and t.number not in self.not_mine
                 and self._her_shape(t) and same_colour_mix(self.last_look, getattr(t, "look", None)) is not False]
        if not candidates and len(alone) == 1 and self.just_set_back(at):
            candidates = alone
        if not candidates and self.last_seen is not None and self.last_size:
            # Offline 2026-10-12 a body's track vanished over a painted mark,
            # whose size and nearness made it hers. A changed kind needs the
            # body's measured look too; otherwise the next key trial decides.
            candidates = [
                t for t in moves.things.values()
                if self._within_reach(t, at) and 0.5 < t.size / self.last_size < 2.0
                and t.number not in self.not_mine and self._her_shape(t)
                and same_colour_mix(self.last_look, getattr(t, "look", None)) is True
            ]
        if not candidates:
            return None
        if self.last_seen is None:
            return candidates[-1].number
        x, y = self.last_seen
        return min(candidates, key=lambda t: math.hypot(t.x - x, t.y - y)).number

    def _within_reach(self, thing: Any, at: float | None) -> bool:
        if self.last_seen is None or self.last_shape is None:
            return False
        gap = max(0.0, at - self.last_seen_at) if at is not None else math.inf
        return within_observed_reach(self.last_seen, (thing.x, thing.y), extent=self.last_shape,
                                     velocity=self.last_velocity, gap=gap)

    def _her_shape(self, thing: Any) -> bool:
        """Whether a thing has her shape: a kind is a colour and a size, and a digit can have a paddle's."""
        if self.last_shape is None:
            return True
        w, h = self.last_shape
        return abs(math.log(max(1.0, thing.w) / max(1.0, w))) < math.log(1.6) and abs(math.log(max(1.0, thing.h) / max(1.0, h))) < math.log(1.6)

    def _what_keys_make(self, moves: Any, happened: list[dict[str, Any]], at: float) -> None:
        """A thing that turns up beside her just after a key, and then flies off."""
        fresh = [h for h in happened if h.get("what") == "appeared"]
        self._taps = [tap for tap in self._taps if at < max(tap.completed, self._tap_effect_until(tap)) + 0.4]
        for event in fresh:
            identity = (event["thing"], event["at"])
            if identity in self._births_seen:
                continue
            self._births_seen.append(identity)
            if event["kind"] == self.kind:
                continue
            candidates = [tap for tap in self._taps
                          if tap.began <= event["at"] < self._emission_until(tap, event["kind"])
                          and math.dist((event["x"], event["y"]), tap.origin) <= 30.0]
            # Overlapping delivery windows give no distinguishing evidence.
            # Repeated frames and bursts from one input are one trial.
            if len(candidates) == 1:
                tap = candidates[0]
                self._made[(tap.key, event["kind"])].append((tap.completed, event["thing"]))
                delays = self._emission_delays[(tap.key, event["kind"])]
                delays[tap.completed] = max(delays.get(tap.completed, 0.0), event["at"] - tap.began)
                if len(delays) > 80:
                    del delays[next(iter(delays))]
        subjects = set(self._made) | {(key, made.kind) for key, made in self.makes.items()}
        for key, kind in subjects:
            births = self._made.get((key, kind), [])
            speeds = [
                (moves.things[number].vx, moves.things[number].vy)
                for _when, number in births[-6:]
                if number in moves.things and moves.things[number].moved
            ]
            # A key that fires makes its shot most times it is pressed. Things
            # also turn up beside her by themselves now and then, and pressed
            # a hundred times while dodging, offline 2026-10-04, the arrow
            # keys each "made" a falling rock twice.
            trials = len({when for when, _number in births})
            unsettled = sum(tap.key == key and at < self._tap_effect_until(tap) for tap in self._taps)
            settled = max(0, self._pressed[key] - unsettled)
            made_often = trials >= MADE_EVERY * settled
            if trials >= 2 and speeds and made_often:
                vx, vy = _mean(speeds)
                if math.hypot(vx, vy) > REALLY_MOVES:
                    self.makes[key] = Makes(key, kind, vx, vy, trials)
            elif key in self.makes and self.makes[key].kind == kind and settled >= ENOUGH and not made_often:
                del self.makes[key]

    def emission_window(self, key: str, kind: int) -> float | None:
        """The observed delay bound after two independent emissions in this epoch."""
        delays = self._emission_delays.get((key, kind), {})
        if len(delays) < 2 or key not in self.makes or self.makes[key].kind != kind:
            return None
        return max(delays.values()) + RESPONSE_S

    def _emission_until(self, tap: _Tap, kind: int) -> float:
        window = self.emission_window(tap.key, kind)
        return max(tap.completed + RESPONSE_S, tap.began + window) if window is not None else tap.completed + 0.4

    def _tap_effect_until(self, tap: _Tap) -> float:
        made = self.makes.get(tap.key)
        return self._emission_until(tap, made.kind) if made is not None else tap.completed + 0.4

    # -- what she knows ----------------------------------------------------

    def thing(self, moves: Any) -> Any:
        return getattr(moves, "things", {}).get(self.number) if self.number is not None else None

    def way_of(self, key: str) -> tuple[float, float] | None:
        """How fast her thing goes while ``key`` is held, in working pixels a second."""
        if self.kind is None:
            return None
        return self._hers.typical(key)

    def push_of(self, key: str) -> tuple[float, float] | None:
        """How much faster her thing goes each second while ``key`` is held ("" for none), where it is carried."""
        if self.kind is None:
            return None
        return self._hers.push(key)

    def keys_that_move_her(self, keys: list[str]) -> dict[str, tuple[float, float]]:
        moving = {}
        for key in keys:
            if self.carried:
                # Carried, a key moves her by what it adds to her going: its push less the pull on her with no key.
                push, rest = self.push_of(key), self.push_of("")
                way = None if push is None or rest is None else (
                    (push[0] - rest[0]) * PUSHED_FOR_S, (push[1] - rest[1]) * PUSHED_FOR_S)
            else:
                way = self.way_of(key)
            if way is not None and math.hypot(*way) > _usable_motion_floor(self.carried):
                moving[key] = way
        return moving

    def tried(self, key: str) -> int:
        if self.kind is None:
            return max((len(s.by_key.get(key) or []) for s in self._by_thing.values()), default=0)
        return len(self._hers.free.get(key) or [])

    def keys_known(self, keys: list[str]) -> bool:
        """Whether the motion model has a measured response for every control."""
        return self.kind is not None and all(has_a_measured_response(self, key) for key in keys)

    def axes(self, keys: list[str]) -> tuple[bool | None, bool | None]:
        """Measured motion axes; missing control models leave absence unknown."""
        faces = bound_facing_response(self)
        if (faces is not None and faces.turns_her() and faces.ahead_key() in keys
                and any(key in keys for key in faces.turning_keys())):
            return True, True
        ways = list(self.keys_that_move_her(keys).values())
        absent = False if self.keys_known(keys) else None
        return (
            True if any(abs(vx) > _usable_motion_floor(self.carried) for vx, _vy in ways) else absent,
            True if any(abs(vy) > _usable_motion_floor(self.carried) for _vx, vy in ways) else absent,
        )


def _usable_motion_floor(carried: bool) -> float:
    """A known acceleration must produce resolved displacement over its response horizon.

    Acceleration changes velocity by a*T but position by a*T*T/2. A
    discovery effect threshold is not the resolution of an established
    body's measured control. Direct pace retains its existing criterion.
    """
    return 2 * TOLD_FROM_STANDING_PX / PUSHED_FOR_S if carried else REALLY_MOVES


@invariant('agency.inertial_control_axes_use_displacement_resolution', scope='agency',
           owner='core/agency/which_one_answers_to_her.py', observational=False)
def _inertial_axis_resolution_invariant() -> tuple:
    hers = WhichIsHers()
    hers.kind, hers.carried = 1, True
    responses = {'q': (36., 20.), '': (0., 20.)}
    hers.push_of = responses.get
    assert hers.keys_that_move_her(['q']) == {'q': (18., 0.)}
    assert hers.axes(['q']) == (True, False)
    responses['q'] = (4., 20.)
    assert not hers.keys_that_move_her(['q']) and hers.axes(['q']) == (False, False)
    responses.pop('')
    assert not hers.keys_that_move_her(['q']) and hers.axes(['q']) == (None, None)
    assert ANSWERS == 20. and REALLY_MOVES == 20.
    return ()


def ways_carried(hers: WhichIsHers, keys: list[str], mine: Any, ahead_s: float) -> tuple[dict[str, tuple[float, float]], tuple[float, float]]:
    """Carried, the pace each key gives her over the next ``ahead_s`` seconds, from the pace she is going at now, and
    the pace no key gives her: what the world's pull alone makes of her going (a lander falls faster)."""
    going = (float(mine.vx), float(mine.vy))

    def over(push: tuple[float, float]) -> tuple[float, float]:
        return going[0] + push[0] * ahead_s / 2, going[1] + push[1] * ahead_s / 2

    ways = {key: over(push) for key in keys if (push := hers.push_of(key)) is not None}
    return ways, over(hers.push_of("") or (0.0, 0.0))


@invariant("agency.emissions_require_distinct_input_receipts", scope="agency",
           owner="core/agency/which_one_answers_to_her.py", observational=False)
def _emissions_require_distinct_input_receipts() -> tuple:
    from types import SimpleNamespace

    hers = WhichIsHers()
    hers.last_seen, hers.kind = (40.0, 80.0), 0
    things = {n: SimpleNamespace(vx=0.0, vy=-100.0, moved=True) for n in range(10, 14)}
    moves = SimpleNamespace(things=things)
    event = {"what": "appeared", "thing": 10, "kind": 1, "x": 40.0, "y": 80.0, "at": 1.1}
    hers.tapped("mouse", 1.2, began=1.0)
    hers._what_keys_make(moves, [event, event], 1.3)
    assert not hers.makes, "one repeated birth qualified a trigger"
    hers.tapped("mouse", 2.2, began=2.0)
    hers._what_keys_make(moves, [{**event, "thing": 11, "at": 2.1}], 2.3)
    assert hers.makes["mouse"].times == 2, "births during delivery did not qualify distinct trials"
    hers.numbered_afresh()
    hers.tapped("mouse", 3.0)
    hers.tapped("mouse", 3.25)
    hers._what_keys_make(moves, [{**event, "thing": 12, "at": 3.3}], 3.31)
    assert not hers._made, "an ambiguous birth credited two inputs"
    for trial in range(4):
        hers.tapped("mouse", 4.0 + trial)
        hers._what_keys_make(moves, [], 4.5 + trial)
    assert not hers.makes, "retained trigger qualification survived failed fresh trials"
    return ()


def _fresh_control_experiment_forgets_old_rejections() -> bool:
    hers = WhichIsHers()
    hers.number, hers.kind = 3, 0
    hers.not_mine.add(3)
    for _ in range(ENOUGH):
        hers._hers.add("a", 90.0, 0.0)
        hers._by_thing[3].add("a", 90.0, 0.0)
    hers.recheck_controls()
    return (hers.number is None and hers.kind is None and not hers.not_mine
            and not hers._by_thing and hers._hers.typical("a") is None)


@invariant("agency.fresh_control_experiment_releases_old_evidence", scope="agency",
           owner="core/agency/which_one_answers_to_her.py", observational=False)
def _control_recheck_invariant() -> tuple:
    assert _fresh_control_experiment_forgets_old_rejections(), "a fresh trial retained a prior control rejection"
    return ()


def gone_the_ways_of_the_keys(hers: WhichIsHers, moves: Any) -> int | None:
    """The one thing that went the way of every key named for a way she tried, three or more of them and none against.

    An arrow points: what is hers goes the way of the arrow pressed. The
    test of how much better the keys explain a thing than its moving alone
    needs two presses of each of two keys and more, and where many things
    move by themselves it says little for long: LIVE 2026-10-07 a painter
    went right under right, down under down and left under left, and in
    thirty seconds no key was found to move anything, the experiment
    begun again each time the round ended. Three keys' ways agreeing, none
    disagreeing, is what a person needs, and a thing moving by itself
    agrees by chance about once in sixty; two that both agree decide
    nothing.
    """
    agreeing: list[tuple[int, int]] = []
    world = _how_the_world_went(hers)
    for number, speeds in hers._by_thing.items():
        if number not in moves.things or number in hers.not_mine:
            continue
        if not motion_is_resolved(speeds, TOLD_FROM_STANDING_PX):
            continue
        # What her keys move rests when she rests. A thing that goes on going between her presses (a ball, a falling
        # thing, the other side's paddle) can go three keys' ways by chance and none against: measured offline
        # 2026-10-10, in a Pong of the worked-on worlds she took the ball for herself in two runs of three.
        resting = [math.hypot(vx, vy) for (key, _began), values in speeds.by_press.items() if key == ""
                   for vx, vy in values]
        if len(resting) < 2 or statistics.median(resting) >= REALLY_MOVES:
            continue
        went, against = set(), set()
        for (key, began), values in speeds.by_press.items():
            way = WAYS.get(key)
            if way is None or len(values) < 2:
                continue
            # Against the world, where the world moved as one under the key: in a scrolling world the view follows
            # her, everything else slides against the key, and she holds her place in the picture.
            (vx, vy), (wx, wy) = _mean(values), world.get((key, began), (0.0, 0.0))
            vx, vy = vx - wx, vy - wy
            speed = math.hypot(vx, vy)
            if speed < REALLY_MOVES:
                continue  # held against the end of its way, or not moving: says nothing either way
            along = (vx * way[0] + vy * way[1]) / speed
            if along >= ALONG:
                went.add(key)
            elif along < 0.0:
                against.add(key)
        if len(went) >= WAYS_AGREEING and not against:
            agreeing.append((len(went), number))
    agreeing.sort(reverse=True)
    if not agreeing or (len(agreeing) > 1 and agreeing[0][0] == agreeing[1][0]):
        return None
    ways, best = agreeing[0]
    hers.identification.receipts.append({"epoch": hers.identification.epoch, "reason": "went the way of each key named for a way",
                                         "selected": best, "ways": ways, "eligible_candidates": len(agreeing)})
    return best


#: How many things must have moved during a press, and what share of them together, for the world to have moved as one.
WORLD_OF = 4
TOGETHER = 0.6


def _how_the_world_went(hers: WhichIsHers) -> dict[tuple[str, float], tuple[float, float]]:
    """For each press of a key, how the world moved as one during it: the middle speed of everything seen, where most went so.

    LIVE 2026-10-07 a platformer's hero stood in the middle of the picture while
    the barrels, crates and trees went by against the key held; nothing went the
    key's way, and nothing was hers. Where the things seen during a press mostly
    went together, that is the view moving, and each thing is measured against it.
    """
    during: dict[tuple[str, float], list[tuple[float, float]]] = defaultdict(list)
    for speeds in hers._by_thing.values():
        for press, values in speeds.by_press.items():
            if len(values) >= 2:
                during[press].append(_mean(values))
    world: dict[tuple[str, float], tuple[float, float]] = {}
    for press, seen in during.items():
        if len(seen) < WORLD_OF:
            continue
        wx, wy = statistics.median(v[0] for v in seen), statistics.median(v[1] for v in seen)
        if math.hypot(wx, wy) < REALLY_MOVES:
            continue  # the world held still: a thing's own speed is its speed
        together = sum(math.hypot(vx - wx, vy - wy) < 0.35 * math.hypot(wx, wy) for vx, vy in seen)
        if together >= TOGETHER * len(seen):
            world[press] = (wx, wy)
    return world


def _goes_with_the_world(speeds: Any, world: dict[tuple[str, float], tuple[float, float]]) -> bool:
    """Whether a thing went as the world went in most of the presses the world went as one: scenery the view slides past,
    which answers her keys as all of the world does, and is not hers. Offline 2026-10-12 a samurai held his place in the
    middle of a scrolling world while the platforms went by against each key, and a platform was taken for her.

    The view slides against the key that moves her, never its own way: a world gone up as one under "up" is her paddle
    and the ball and the other side's paddle all going up, and hers is among them (offline 2026-10-12 a paddle was put
    aside as scenery that way in half her Pongs)."""
    presses = [(press, _mean(values)) for press, values in speeds.by_press.items() if press in world and len(values) >= 2
               and not _the_key_s_own_way(press[0], world[press])]
    if len(presses) < WITH_THE_WORLD_AT_LEAST:
        return False
    alike = sum(math.hypot(vx - world[press][0], vy - world[press][1]) < 0.35 * math.hypot(*world[press])
                for press, (vx, vy) in presses)
    return alike >= TOGETHER * len(presses)


#: How many presses in which the world went as one a thing must be seen in to be told for scenery by them.
WITH_THE_WORLD_AT_LEAST = 2


def _the_key_s_own_way(key: str, going: tuple[float, float]) -> bool:
    """Whether ``going`` is the way the key is named for."""
    way, speed = WAYS.get(key), math.hypot(*going)
    return way is not None and speed > 0.0 and (going[0] * way[0] + going[1] * way[1]) / speed >= ALONG


def last_moved(hers: WhichIsHers) -> float:
    """When her thing was last seen to go under her keys, -inf where she has none: its going measured, or, where
    pictures come too far apart for that, seen to have gone somewhere while a key was held. Offline 2026-10-13, played
    whole at three pictures a second, her going went unmeasured for eight seconds while she painted half a floor, and
    the stretch was ended as nothing answering her."""
    return max(hers._hers.moved_at, getattr(hers, "went_at", -math.inf)) if hers.kind is not None else -math.inf


@invariant("agency.missing_motion_restarts_a_segment_and_contradiction_retires_the_trial", scope="agency",
           owner="core/agency/which_one_answers_to_her.py", observational=False)
def _motion_segments_invariant() -> tuple:
    speeds = _Speeds()
    speeds.add("a", 80., 0., press=1., when=1.1)
    speeds.unseen("a", 1.)
    speeds.add("a", 30., 0., press=1., when=1.4)
    assert speeds.by_press[("a", 1.)] == [(30., 0.)]
    speeds.unseen("a", 1., contradicted=True)
    speeds.add("a", 30., 0., press=1., when=1.5)
    assert not speeds.by_press and not speeds.timed
    return ()


@invariant("agency.a_missing_reading_closes_an_observed_control_prefix", scope="agency",
           owner="core/agency/which_one_answers_to_her.py", observational=False)
def _measured_prefix_invariant() -> tuple:
    speeds = _Speeds()
    for key, began, speed in (("a", 1., 30.), ("b", 3., -30.), ("a", 5., 30.), ("b", 7., -30.)):
        for at in (began + .25, began + .3):
            speeds.add(key, speed, 0., press=began, when=at)
        speeds.unseen(key, began)
        speeds.add(key, 300., 0., press=began, when=began + .6)
    assert speeds.ratio()[1] == 60.
    speeds.unseen("a", 1., contradicted=True)
    assert ("a", 1.) not in speeds.by_press
    return ()


@invariant('agency.later_control_intervals_keep_one_input', scope='agency',
           owner='core/agency/which_one_answers_to_her.py', observational=False)
def _later_control_interval_invariant() -> tuple:
    record = _Speeds()
    for at in (1.25, 1.3):
        record.add('q', 3., 0., press=1., when=at)
    record.unseen('q', 1.)
    for at in (1.7, 1.8, 1.9, 2.):
        record.add('q', 40.*at, 0., press=1., when=at)
    assert len(record.pushes()['q']) == 1 and math.isclose(record.pushes()['q'][0][0], 40.)
    assert record.push('q') is None and len(record.by_press[('q', 1.)]) == 2
    record.unseen('q', 1., contradicted=True)
    assert not record.pushes()
    return ()
