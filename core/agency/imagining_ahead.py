"""Imagining the next moment of a world under each thing she could do, and doing the one that comes out best.

A finite game she can solve outright: she holds its rules exactly and searches
them (2048, a board in turns). A world that moves has no rules written down,
but she learns its parts as she plays: how each key moves her
(core/agency/which_one_answers_to_her.py), the path a press takes her on
(core/agency/what_a_press_does.py), how each kind of thing falls, bounces and
leaves (core/perception/how_things_move_here.py), and what meeting each kind
does to her (core/agency/what_meeting_things_does.py). Put together, those are
a simulator of the world as she knows it. This runs it.

For each plan she could follow over the next second or so (hold a key, hold
one then another, hold one and make a press partway), her thing is run
forward under it and every thing that matters is run forward under the world's
own going. The plan is scored by what it meets: what is worth getting, the
sooner the better; what costs her, heavily, and wider of it the lower she is;
and how near it ends to where she means to be. She does the first part of the
best plan, and plans again at the next picture: model-predictive control, as
the general video game players and robots do it, on a model she learned
herself.

What this replaces is a set of one-step rules, one per kind of play (dodge,
catch, intercept, jump over). A plan found by imagining needs no rule for its
kind of play: going left and then up to get under a falling thing past a wall,
or jumping while running so as to land beyond what is coming, comes out of the
imagining. Nothing here knows a game.
"""
from __future__ import annotations

import heapq
import logging
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.agency.a_requested_region_in_a_plan import (
    RelationForecast,
    RelationInPlan,
    current_requested_region,
)
from core.agency.arriving_by_her_pushes import (
    arrival_excess,
    arrival_holds,
    braking_pulse_holds,
    stopping_distance,
)

logger = logging.getLogger(__name__)

__all__ = ["HORIZON_S", "Crossing", "Plan", "best_plan", "plans_to_imagine"]

#: How far ahead she imagines, and in what steps, in seconds.
HORIZON_S = 1.2
STEP_S = 1 / 30
#: When in a plan she may change from one key to another, or make a press, in seconds from now.
CHANGES_AT = (0.15, 0.3, 0.5, 0.75)
PRESSES_AT = (0.0, 0.2, 0.4)
#: What a thing worth getting is worth, what a thing that costs her costs, and how much each step of waiting takes off.
GAIN = 1.0
LOSS = 4.0
SOONER = 0.97
#: How much ending far from where she means to be costs, for the whole width of what she can cross in the horizon.
FAR_FROM_THE_GOAL = 0.5
#: How much a plan that changes what she is holding now costs: her hands are not free.
CHANGING = 0.02
#: How much waiting before a plan starts doing what it does costs, a second of it: her model of the world is never
#: exact, and of two plans that come out alike, the one that moves sooner leaves room for what it gets wrong.
WAITING = 0.2
#: Of a carried body's greatest push, the share of a second's worth of it under which it comes onto a thing gently,
#: where how fast meeting a thing may be is not known yet.
GENTLE_SHARE = 0.25

#: What a cell of ground still to be gone over is worth, where the place's code names its ground
#: (core/agency/ground_her_code_names.py): a quarter of a thing worth getting, so that a plan sweeping new ground
#: outweighs one that stands, and a cell is never worth meeting what costs her.
A_CELL_GONE_OVER = 0.25

#: How long she takes to answer, in seconds, from which a thing that comes for her is imagined turning toward her as
#: fast as it has been seen to turn, not going on as it goes. Measured on the seventh and twentieth levels of
#: Camp Lazlo: Paintcan Panic from its code (tests/fixtures/worlds_that_move/paintcan.html), seeds 1 to 12: answering
#: in 0.67 s, she won 6 imagining its chasers turning and 1 imagining them going straight on; answering in 0.25 s, 11
#: and 12. Imagined pushed as hard as seen and held back by drag, she won 3 and 9.
CHASED_WHERE_ANSWERING_S = 0.3

#: The most things imagined: the nearest that matter.
MOST_THINGS = 16
#: How much faster and slower than she has measured the world is imagined going, plan by plan: her measure of it is
#: never exact, and a plan that comes out well only at exactly the pace measured is no plan to stake a life on. A plan
#: worth following is one that comes out well however the world goes within that; this is what makes her get under a
#: falling thing and wait, as people do, rather than pass under it at the moment it arrives.
PACES = (0.85, 1.0, 1.15)


@dataclass(frozen=True)
class Plan:
    """What she does over the horizon: keys held in turn, each from its start, and presses made at times."""

    held: tuple[tuple[float, str], ...]
    presses: tuple[tuple[float, str], ...] = ()

    @property
    def first(self) -> str:
        return self.held[0][1]

    def press_now(self) -> str | None:
        return next((key for when, key in self.presses if when <= 0.0), None)


@dataclass(frozen=True)
class Crossing:
    """A thing whose way crosses hers in the moment she imagines: which thing, how soon they would first meet, how the
    meeting would come (core/agency/how_a_meeting_comes.py), and what she judges it would come to: "gain", "cost", or
    "nothing" where she holds it to count for neither."""

    number: int
    kind: int
    after_s: float
    how: frozenset[str]
    comes_to: str


@dataclass
class Imagined:
    """What a plan came to: its worth, and what it met."""

    plan: Plan
    worth: float
    gets: int = 0
    costs: int = 0
    ends_at: tuple[float, float] = (0.0, 0.0)
    #: How many cells of ground not yet gone over it goes over.
    covers: int = 0
    #: Whether outcomes or observed geometry distinguish this plan from simple steering.
    decides: bool = False
    relation: RelationForecast | None = None
    #: What the plan's way meets, soonest first; and what would meet her were she to do nothing: the things whose way
    #: she stands in.
    crossings: tuple[Crossing, ...] = ()
    in_its_way: tuple[Crossing, ...] = ()
    #: Where her middle goes under the plan, step by step (across, then down).
    path: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    #: Where she and each thing can be over the moment, from every plan imagined (core/agency/the_ways_each_can_go.py).
    seen: Any = field(default=None, repr=False)


@dataclass
class _Scene:
    """Her thing and the world, run forward once for every plan to be held against."""

    times: np.ndarray
    start: tuple[float, float]
    size: tuple[float, float]
    bounds: tuple[float, float, float, float]
    ways: dict[str, tuple[float, float]]
    rest: tuple[float, float]
    paths: dict[str, Callable[[float], tuple[float, float]]]
    #: Each thing's place at each step (paces x steps x things x 2), its size, what it is to her, and whether it is there.
    where: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 2)))
    sizes: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    worth: np.ndarray = field(default_factory=lambda: np.zeros(0))
    there: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0), dtype=bool))
    barred: Any = None
    #: For a body carried on by its own going: how much each key ("" for none) adds to its going each second, its going
    #: now, and the speed above which meeting each thing it means to come onto breaks on it (by thing).
    pushes: dict[str, tuple[float, float]] | None = None
    going: tuple[float, float] = (0.0, 0.0)
    gentle: np.ndarray = field(default_factory=lambda: np.zeros(0))
    arriving: bool = False
    arrival_near: tuple[float, float] = (0., 0.)
    arrival_gentle: float = 0.
    arrival_goal: tuple = (None, None)
    relation: RelationInPlan | None = None
    relation_bounds: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 4)))
    relation_velocity: tuple[float, float] = (0., 0.)
    delay: float = 0.
    #: The ground its code names, laid on her picture, with what she has gone over of it.
    ground: Any = None
    #: How far each thing could swerve off its going in a second, and how long she takes to answer
    #: (core/agency/how_far_a_thing_could_swerve.py).
    swerves: np.ndarray = field(default_factory=lambda: np.zeros(0))
    answer_s: float = 0.0
    #: Which things come for her (core/agency/what_comes_for_her.py), where each is once her keys reach the world, and
    #: how fast it goes: each is run toward where she is, plan by plan, not along its line.
    chasing: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    chase_from: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    chase_going: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    #: How fast each turns its going toward her (pixels a second, each second; infinite where it has not been seen
    #: turning), and the fastest it goes.
    chase_turn: np.ndarray = field(default_factory=lambda: np.zeros(0))
    chase_top: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Which things are of a kind whose meetings turn on a term (core/agency/meeting_by_what_she_is.py): how the
    #: meeting comes (core/agency/how_a_meeting_comes.py), or what was met before it; each thing's kind and number,
    #: and what meeting a kind comes to with given terms (``WhatMeetingDoes.stance_of_a_meeting``).
    by_terms: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    kinds: tuple[int, ...] = ()
    numbers: tuple[int, ...] = ()
    met_as: Callable[[int, frozenset], str | None] | None = None
    #: The way the world pulls her, which above and below a thing are told by (``down_by_the_pull``).
    down: tuple[float, float] = (0.0, 1.0)
    #: For each thing, the share of its swerve that can turn it across and down (core/agency/the_ways_each_can_go.py).
    swerve_shares: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    #: The things run forward, in the order of their columns.
    things: tuple = ()
    #: What stops her body, as the world's own physics holds still solid things (core/worlds/physics.py): boxes her
    #: whole body is swept against at every step, in the frame her thing is seen in. None where nothing is known to.
    solids: Any = None
    #: Gravity applies after a verified supporting contact, within the observed geometry.
    support_gravity: tuple[float, float] | None = None


_BodyPath = tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]


def plans_to_imagine(choices: Sequence[str], presses: Sequence[str], held: str, *, every: float = 0.0) -> list[Plan]:
    """Every plan worth imagining: each key (or none) held throughout; each held and then another from a change time;
    and each press made at a time while a key is held. ``choices`` includes "" (nothing held).

    Nothing in a plan changes before her next decision, ``every`` seconds from now: a plan that changes keys sooner is
    one she cannot follow. Offline 2026-10-13, deciding three times a second on the paint world's own code, she chose
    plans that held a key for a sixth of a second and then turned, held each for a third, and went right and left in
    turn on the spot while a bug came to her: she lost every life on six seeds of six."""
    def kept(times: Sequence[float]) -> list[float]:
        return sorted({max(when, every) if when > 0.0 else when for when in times})

    plans = [Plan(((0.0, key),)) for key in choices]
    for first in choices:
        for then in choices:
            if then != first:
                plans += [Plan(((0.0, first), (when, then))) for when in kept(CHANGES_AT)]
    for press in presses:
        for key in choices:
            if key != press:
                plans += [Plan(((0.0, key),), ((when, press),)) for when in kept(PRESSES_AT)]
    # The key held now first, so that among plans that come out alike she goes on as she is.
    return sorted(plans, key=lambda plan: plan.first != held)


def best_plan(choosing: Any, held: str, goal: tuple[float | None, float | None], *,
              horizon: float = HORIZON_S, arrive_at: Any = None) -> Imagined | None:
    """The plan that comes out best for ``choosing`` (the real-time player's arithmetic of one decision), holding
    ``held`` now and meaning to be at ``goal``; None where there is nothing to imagine with: no thing of hers, or no way
    she knows of moving it."""
    scene = _the_scene(choosing, horizon, goal=goal)
    if scene is None:
        return None
    plans = plans_to_imagine(["", *scene.ways], list(scene.paths), held,
                             every=float(getattr(choosing, "next_picture_s", 0.0) or 0.0))
    if scene.relation is not None and scene.pushes is not None:
        cadence = max(STEP_S, float(getattr(choosing, 'next_picture_s', STEP_S)))
        plans.extend(Plan(sequence) for sequence in braking_pulse_holds(scene.pushes, cadence, horizon))
    arrival = None
    if arrive_at is not None and scene.pushes:
        cadence = max(STEP_S, float(getattr(choosing, "next_picture_s", STEP_S)))
        near = ((scene.size[0] + arrive_at.w) / 2, (scene.size[1] + arrive_at.h) / 2)
        gentle = choosing.meeting.gentle_below(arrive_at.kind) if hasattr(choosing.meeting, "gentle_below") else None
        if gentle is None:
            gentle = GENTLE_SHARE * max(math.hypot(*p) for p in scene.pushes.values())
        arrival_goal = goal
        if scene.relation is not None:
            arrival_goal = scene.relation.nearest(scene.start, scene.delay)
            # The centre region already accounts for both extents. Aim to
            # settle there; zero desired speed asserts no safe-contact limit.
            near, gentle = (0., 0.), 0.
        arrival = (arrival_holds(scene.start, scene.going, arrival_goal, scene.pushes, scene.times.tolist(), cadence, held,
                                 near=near, gentle=gentle) if arrival_goal is not None else None)
        if arrival:
            scene.arriving = True
            scene.arrival_near, scene.arrival_gentle = near, gentle
            scene.arrival_goal = arrival_goal
            plans.append(Plan(arrival))
    trajectories = {plan: _her_path(scene, plan) for plan in plans}
    _the_world_run_forward(choosing, scene, trajectories.values())
    imagined = [_run(scene, plan, goal, held, choosing.caution, trajectory=trajectories[plan]) for plan in plans]
    best = max(imagined, key=lambda one: one.worth)
    if scene.relation is not None:
        # Round-off in a nominally stopped velocity must not buy another
        # push/brake cycle. This is a score tie, not a geometric tolerance.
        tolerance = 64 * len(scene.times) * math.ulp(max(1., abs(float(best.worth))))
        tied = [one for one in imagined if abs(float(one.worth-best.worth)) <= tolerance
                and (one.gets, one.costs, one.covers) == (best.gets, best.costs, best.covers)]
        best = min(tied, key=lambda one: (len(one.plan.held)+len(one.plan.presses), one.plan.first != held))
    best.decides = (
        bool(arrival) or scene.relation is not None
        or len({(one.gets, one.costs, one.covers) for one in imagined}) > 1
        or _progress_past_an_obstruction(scene, best, goal)
    )
    best.crossings = _crossings(scene, *trajectories[best.plan][:2], choosing.caution)
    best.in_its_way = _crossings(scene, *trajectories[Plan(((0.0, ""),))][:2], choosing.caution)
    best.seen = _what_she_sees(choosing, scene, imagined)
    return best


def _progress_past_an_obstruction(scene: _Scene, planned: Imagined, goal: tuple[float | None, float | None]) -> bool:
    """Let a forecast guide steering when a straight approach has a known obstruction."""
    if scene.solids is None or all(value is None for value in goal):
        return False
    target = tuple(value if value is not None else scene.start[axis] for axis, value in enumerate(goal))
    contacts = scene.solids.first_entries(scene.start, target)
    if not contacts:
        return False
    remaining = math.hypot(*(planned.ends_at[axis] - value for axis, value in enumerate(goal) if value is not None))
    direct_remaining = math.dist(scene.start, target) * (1.0 - contacts[0].fraction)
    return remaining < math.nextafter(direct_remaining, 0.0)


def _what_she_sees(choosing: Any, scene: _Scene, imagined: Sequence[Imagined]) -> Any:
    """Where she and each thing can be over the moment, from the paths of every plan imagined
    (core/agency/the_ways_each_can_go.py)."""
    from core.agency.the_ways_each_can_go import what_she_sees
    from core.agency.what_meeting_things_does import AVOID, SHOOT

    costly = [number for number, worth in zip(scene.numbers, scene.worth.tolist(), strict=False) if worth < 0]
    costly_kinds = {int(thing.kind) for thing in scene.things if int(thing.number) in set(costly)}
    stance = getattr(getattr(choosing, "meeting", None), "stance", None)

    def costs(kind: int) -> bool:
        """Whether meeting a thing of ``kind`` costs her: as one in sight does, else as her record of the kind says."""
        return kind in costly_kinds or (callable(stance) and stance(kind) in (AVOID, SHOOT))

    try:
        return what_she_sees(scene.size, scene.start, scene.times, [one.path for one in imagined if one.path is not None],
                             scene.things, costly, getattr(choosing, "physics", None),
                             tuple(getattr(getattr(choosing, "moves", None), "shape", ())[:2]) or None, costs,
                             around=list(choosing.others()) if hasattr(choosing, "others") else ())
    except (TypeError, ValueError, AttributeError) as exc:
        logger.debug("Where she and each thing can be was not seen: %s", exc)
        return None


def _the_scene(choosing: Any, horizon: float, *, goal: tuple | None = None) -> _Scene | None:
    mine = getattr(choosing, "mine", None)
    ways = dict(getattr(choosing, "ways", {}) or {})
    if mine is None or getattr(choosing, "moves", None) is None or not hasattr(choosing, "others"):
        return None
    tall, wide = choosing.moves.shape
    times = np.arange(1, int(round(horizon / STEP_S)) + 1) * STEP_S
    moving = ways.get(getattr(choosing, "held_now", ""), (0.0, 0.0))
    response = float(getattr(choosing, "response_s", 0.0) or 0.0)
    # What she holds now goes on moving her while the next command is on its way.
    start = (mine.x + moving[0] * response, mine.y + moving[1] * response)
    paths: dict[str, Callable[[float], tuple[float, float]]] = {}
    presses = getattr(choosing, "press_paths", None)
    for key in getattr(choosing, "lifts", []) or []:
        path = presses(key) if callable(presses) else None
        if path is not None:
            paths[key] = path
    if not ways and not paths:
        return None
    scene = _Scene(times=times, start=start, size=(float(mine.w), float(mine.h)),
                   bounds=(mine.w / 2, mine.h / 2, wide - mine.w / 2, tall - mine.h / 2), ways=ways,
                   rest=tuple(getattr(choosing, "rest", (0.0, 0.0))), paths=paths,
                   barred=getattr(choosing, "barred", None), delay=response, ground=getattr(choosing, "ground", None))
    hers = getattr(choosing, "hers", None)
    if hers is not None and getattr(hers, "carried", False):
        # Carried on by its own going, a key adds to her going rather than setting it.
        pushes = {key: hers.push_of(key) for key in ["", *ways]}
        scene.pushes = {key: push for key, push in pushes.items() if push is not None}
        scene.going = (float(mine.vx), float(mine.vy))
        scene.start = (float(mine.x), float(mine.y))
        if response:
            held = getattr(choosing, "held_now", "")
            if held not in scene.pushes:
                return None
            ax, ay = scene.pushes[held]
            scene.start = (mine.x + mine.vx * response + .5 * ax * response ** 2,
                           mine.y + mine.vy * response + .5 * ay * response ** 2)
            scene.going = (mine.vx + ax * response, mine.vy + ay * response)
    region = current_requested_region(choosing, goal)
    if region is not None:
        target = choosing.goal_binding.thing
        path = _its_path(getattr(choosing, 'physics', None), target, horizon * max(PACES) + response)
        relation = RelationInPlan(region, (float(target.x), float(target.y)), path)
        bands = [[relation.bounds_after(response + float(when) * pace) for when in times] for pace in PACES]
        if all(bounds is not None for band in bands for bounds in band) and len(times) >= 2:
            scene.relation = relation
            scene.relation_bounds = np.asarray(bands)
            dt = float(times[-1] - times[-2])
            last = PACES.index(1.)
            scene.relation_velocity = tuple((scene.relation_bounds[last, -1, :2]
                                             - scene.relation_bounds[last, -2, :2]) / dt)
    scene.solids = _what_stops_her(choosing, mine)
    gravity = getattr(getattr(choosing, "physics", None), "gravity", None)
    if scene.solids is not None and scene.pushes is None and callable(gravity):
        pull = tuple(gravity(int(mine.kind)))
        if any(pull) and scene.solids.touches_toward((float(mine.x), float(mine.y)), pull):
            scene.support_gravity = pull
    if scene.solids is not None and response:
        observed = (float(mine.x), float(mine.y))
        displacement = (scene.start[0] - observed[0], scene.start[1] - observed[1])
        x, y, blocked = _moved_against(scene.solids, observed, displacement)
        scene.start = _within(x, y, scene.bounds)
        scene.going = tuple(0.0 if axis in blocked else speed for axis, speed in enumerate(scene.going))
    return scene


@dataclass(frozen=True, slots=True)
class _NearbyForecast:
    when: float
    thing: Any
    worth: float
    path: Callable[[float], tuple[float, float] | None]
    swerve: float
    chase: tuple[tuple[float, float], float, float] | None


def _the_world_run_forward(choosing: Any, scene: _Scene, trajectories: Iterable[_BodyPath]) -> None:
    """Every thing that matters to her, nearest first, run forward under the world's own going."""
    from core.agency.what_meeting_things_does import AVOID, CLICK, MEET, SHOOT

    worth_of = {MEET: GAIN, CLICK: GAIN, AVOID: -LOSS, SHOOT: -LOSS}
    # A kind that costs her as much getting by her as touching her is nothing to keep clear of (what_meeting_things_does).
    anyway = getattr(getattr(choosing, "meeting", None), "lands_anyway", ())
    stances = [(t, choosing.stance(t)) for t in choosing.others()]
    things = [(t, 0.0 if int(t.kind) in anyway else worth_of.get(stance, 0.0)) for t, stance in stances]
    binding = getattr(choosing, 'goal_binding', None)
    if (binding is not None and getattr(getattr(binding, 'request', None), 'relation', None) in ('on', 'inside')
            and getattr(getattr(choosing, 'meeting', None), 'spatial_request', None) == binding.request):
        # Overlap with a requested region supplies no contact reward. Keep
        # independently known danger and all other earned interactions.
        things = [(t, w) for t, w in things if w <= 0. or t is not binding.thing]
    things = [(t, w) for t, w in things if w != 0.0]
    physics = getattr(choosing, "physics", None)
    # Bound the body centres at each sample over the actual candidates,
    # including presses, carried motion, and contact with observed solids.
    body_positions = np.stack([np.column_stack(trajectory[:2]) for trajectory in trajectories])
    body_bounds = body_positions.min(axis=0), body_positions.max(axis=0)
    scene.answer_s = float(choosing.answer_s()) if hasattr(choosing, "answer_s") else 0.0
    comes = getattr(choosing, "comes", None) if scene.answer_s >= CHASED_WHERE_ANSWERING_S else None
    swerve = getattr(choosing, "swerve", None)
    swerve_time = np.minimum(scene.times, scene.answer_s)
    from core.agency.what_comes_for_her import how_it_turns

    around = [t for t, _stance in stances]
    construed = []
    for thing, worth in things:
        path = _its_path(physics, thing, float(scene.times[-1]) * max(PACES) + scene.delay, among=around)
        if scene.delay:
            def delayed(after: float, original: Callable[[float], tuple[float, float] | None] = path) -> tuple[float, float] | None:
                return original(after + scene.delay)
            path = delayed
        sideways = float(swerve(thing)) if callable(swerve) else 0.0
        margin = 2.0 * choosing.caution + swerve_time * sideways if worth < 0 else np.zeros_like(scene.times)
        chase = None
        if comes is not None and comes.comes_for_her(thing, max(scene.size)):
            turn = how_it_turns(getattr(thing, "path", None))
            top = max(turn[1] if turn else 0.0, math.hypot(float(thing.vx), float(thing.vy)))
            start = (float(thing.x) + float(thing.vx) * scene.delay, float(thing.y) + float(thing.vy) * scene.delay)
            chase = (start, turn[0] if turn else math.inf, top)
            # The opposing path depends on the body's choice. Until
            # scoring each choice, its speed bounds its possible reach.
            soonest = _soonest_within_reach(
                lambda _, origin=start: origin, scene, body_bounds, thing, margin + scene.times * max(PACES) * top,
            )
        else:
            soonest = _soonest_within_reach(path, scene, body_bounds, thing, margin)
        if soonest is not None:
            construed.append(_NearbyForecast(soonest, thing, worth, path, sideways, chase))
    construed.sort(key=lambda one: one.when)
    construed = construed[:MOST_THINGS]
    things = [(entry.thing, entry.worth) for entry in construed]
    steps, count = len(scene.times), len(things)
    where = np.zeros((len(PACES), steps, count, 2))
    there = np.ones((len(PACES), steps, count), dtype=bool)
    for column, entry in enumerate(construed):
        for layer, pace in enumerate(PACES):
            for row, when in enumerate(scene.times):
                spot = entry.path(float(when) * pace)
                if spot is None:
                    there[layer, row:, column] = False
                    break
                where[layer, row, column] = spot
    scene.where, scene.there = where, there
    scene.sizes = np.array([[float(t.w), float(t.h)] for t, _w in things]).reshape(count, 2)
    scene.worth = np.array([w for _t, w in things])
    meeting = getattr(choosing, "meeting", None)
    split = getattr(meeting, "split_by_a_term", None)
    scene.kinds = tuple(int(t.kind) for t, _w in things)
    scene.numbers = tuple(int(getattr(t, "number", column)) for column, (t, _w) in enumerate(things))
    scene.things = tuple(t for t, _w in things)
    # Only what her record of meeting its kind alone says of a thing is judged meeting by meeting: not what a tell
    # shown, a reach that cost her or a request said of it (``judged_by_its_meetings``).
    judged = getattr(choosing, "judged_by_its_meetings", None)
    record = getattr(meeting, "stance", None)
    stance_of = dict((id(t), stance) for t, stance in stances)

    def by_its_meetings(thing: Any) -> bool:
        if callable(judged):
            return bool(judged(thing))
        return not callable(record) or stance_of.get(id(thing)) == record(int(thing.kind))

    scene.by_terms = np.array([bool(callable(split) and split(int(t.kind)) and by_its_meetings(t)) for t, _w in things],
                              dtype=bool).reshape(count)
    scene.met_as = getattr(meeting, "stance_of_a_meeting", None) if scene.by_terms.any() else None
    if scene.met_as is not None:
        from core.agency.how_a_meeting_comes import down_by_the_pull

        scene.down = down_by_the_pull(getattr(choosing, "physics", None), getattr(getattr(choosing, "mine", None), "kind", None))
    scene.swerves = np.array([entry.swerve for entry in construed])
    if scene.swerves.any() and getattr(choosing, "physics", None) is not None:
        from core.agency.the_ways_each_can_go import swerve_shares

        scene.swerve_shares = swerve_shares(choosing.physics, [t for t, _w in things])
    scene.chasing = np.array([entry.chase is not None for entry in construed], dtype=bool)
    chase_parameters = [entry.chase or ((0., 0.), math.inf, 0.) for entry in construed]
    scene.chase_from = np.asarray([start for start, _, _ in chase_parameters]).reshape(count, 2)
    scene.chase_going = np.array([[float(t.vx), float(t.vy)] for t, _w in things]).reshape(count, 2)
    scene.chase_turn = np.asarray([turn for _, turn, _ in chase_parameters])
    scene.chase_top = np.asarray([top for _, _, top in chase_parameters])
    if scene.pushes is not None:
        # What she comes onto, she comes onto gently: under the speed meeting it has been found to cost above, or a
        # gentle share of her going where that is not known yet.
        meeting = choosing.meeting
        fastest = max([math.hypot(*push) for push in scene.pushes.values()] + [1.0])
        gentle = [meeting.gentle_below(t.kind) if hasattr(meeting, "gentle_below") else None for t, _w in things]
        scene.gentle = np.array([g if g is not None else GENTLE_SHARE * fastest for g in gentle])


def _soonest_within_reach(
    path: Callable[[float], tuple[float, float] | None], scene: _Scene,
    body_bounds: tuple[np.ndarray, np.ndarray], thing: Any, margin: np.ndarray,
) -> float | None:
    """Keep any object that could overlap the evaluated paths' envelope."""
    reach = (np.asarray(scene.size) + (float(thing.w), float(thing.h))) / 2
    lower = body_bounds[0] - reach - margin[:, None]
    upper = body_bounds[1] + reach + margin[:, None]
    for when, (min_x, min_y), (max_x, max_y) in zip(scene.times, lower, upper, strict=True):
        for pace in PACES:
            spot = path(float(when) * pace)
            if spot is not None and min_x <= spot[0] <= max_x and min_y <= spot[1] <= max_y:
                return float(when)
    return None


def _its_path(physics: Any, thing: Any, seconds: float, *, among: Any = ()) -> Callable[[float], tuple[float, float] | None]:
    """Where a thing will be after so many seconds: by the program its kind was found to go by, where one foretells it
    better than the world's physics (core/cognition/how_each_kind_is_made_to_go.py); else under the world's physics as
    learned where they are known, else along its going; None once it has left."""
    told = _told_ahead(physics, thing, seconds)
    if told is not None:
        return told
    imagined = None
    if physics is not None and getattr(thing, "moved", False):
        try:
            imagined = physics.imagine(thing, seconds, step=STEP_S, among=among)
        except (AttributeError, TypeError, ValueError, ZeroDivisionError) as exc:
            logger.debug("Its physics could not imagine the thing ahead: %s", exc)
            imagined = None
    if imagined is None or not getattr(imagined, "path", None):
        return lambda after: thing.where_at(after)
    points = imagined.path
    leaves = getattr(imagined, "ends", "") == "leaves"
    last = points[-1][0]

    def at(after: float) -> tuple[float, float] | None:
        if after > last:
            return None if leaves else (points[-1][1], points[-1][2])
        index = min(len(points) - 1, max(0, int(round(after / STEP_S))))
        return points[index][1], points[index][2]

    return at


def _told_ahead(physics: Any, thing: Any, seconds: float) -> Callable[[float], tuple[float, float]] | None:
    """Where a thing will be after so many seconds by the program kept for its kind, a step at a time; None where no
    program is kept for it."""
    told = getattr(physics, "how_each_goes", None)
    as_seen = getattr(physics, "as_seen", None)
    if told is None or not callable(as_seen) or not getattr(thing, "moved", False):
        return None
    after = np.arange(1, int(round(seconds / STEP_S)) + 1) * STEP_S
    if not len(after):
        return None
    try:
        places = told.ahead(int(thing.kind), int(thing.number), as_seen(thing, float(thing.seen)), after)
    except (AttributeError, TypeError, ValueError, ZeroDivisionError) as exc:
        logger.debug("The program kept for its kind could not foretell it: %s", exc)
        return None
    if places is None:
        return None

    def at(when: float) -> tuple[float, float]:
        if when <= 0.0:
            return float(thing.x), float(thing.y)
        index = min(len(after) - 1, max(0, int(round(when / STEP_S)) - 1))
        return float(places[index][0]), float(places[index][1])

    return at


def _her_path(scene: _Scene, plan: Plan) -> _BodyPath:
    """Where her thing goes under ``plan``, step by step, and how fast at each; how a carried body is going at the
    end, and the way she last went. Where something is known to stop her (``scene.solids``), her whole body is moved
    against it, what a press does with the rest (``_moved_against``)."""
    if scene.solids is not None:
        return _her_path_among_solids(scene, plan)
    times = scene.times
    vx, vy = scene.rest
    xs, ys = np.empty(len(times)), np.empty(len(times))
    speeds = np.zeros(len(times))
    x, y = scene.start
    low_x, low_y, high_x, high_y = scene.bounds
    previous = 0.0
    going = scene.going
    for index, when in enumerate(times):
        key = next(key for start, key in reversed(plan.held) if start <= when - STEP_S / 2 or start == 0.0)
        step = float(when) - previous
        if scene.pushes is not None:
            push = scene.pushes.get(key, scene.pushes.get("", (0.0, 0.0)))
            going = (going[0] + push[0] * step, going[1] + push[1] * step)
            vx, vy = going
        else:
            vx, vy = scene.ways.get(key, scene.rest) if key else scene.rest
        speeds[index] = math.hypot(vx, vy)
        previous = float(when)
        nx, ny = x + vx * step, y + vy * step
        if not _barred(scene.barred, nx, ny):
            x, y = nx, ny
        x = min(max(x, low_x), high_x) if high_x >= low_x else x
        y = min(max(y, low_y), high_y) if high_y >= low_y else y
        xs[index], ys[index] = x, y
    for at, press in plan.presses:
        path = scene.paths.get(press)
        if path is None:
            continue
        for index, when in enumerate(times):
            if when >= at:
                dx, dy = path(float(when) - at)
                xs[index] += dx
                ys[index] += dy
    return xs, ys, speeds, going, (vx, vy)


def _her_path_among_solids(scene: _Scene, plan: Plan) -> _BodyPath:
    """Her path where something is known to stop her: at each step what her keys move her, moved against what stops
    her, and then what her presses move her since the step before, moved against it too.

    A press's path is how far it carries her from where she would otherwise be. What she was stopped short of is still
    to come and is tried again at the next step, so a jump into a ledge above her waits under it until its path comes
    back down past where she is, and a jump onto a ledge stays on it: the rest of its path is down into the ledge."""
    times = scene.times
    vx, vy = scene.rest
    xs, ys = np.empty(len(times)), np.empty(len(times))
    speeds = np.zeros(len(times))
    x, y = scene.start
    previous = 0.0
    going = scene.going
    presses = [(at, scene.paths[press]) for at, press in plan.presses if press in scene.paths]
    gravity = scene.support_gravity
    offsets = None
    if presses:
        offsets = np.zeros((len(times), 2))
        for at, path in presses:
            first = int(np.searchsorted(times, at))
            for index in range(first, len(times)):
                dx, dy = path(float(times[index]) - at)
                # A measured displacement along the pull can already
                # include gravity. Orthogonal motion can compose with it.
                if gravity is not None and dx * gravity[0] + dy * gravity[1] != 0.0:
                    gravity = None
                offsets[index, 0] += dx
                offsets[index, 1] += dy
    carried = (0.0, 0.0)
    fall = (0.0, 0.0)
    for index, when in enumerate(times):
        key = next(key for start, key in reversed(plan.held) if start <= when - STEP_S / 2 or start == 0.0)
        step = float(when) - previous
        if scene.pushes is not None:
            push = scene.pushes.get(key, scene.pushes.get("", (0.0, 0.0)))
            going = (going[0] + push[0] * step, going[1] + push[1] * step)
            vx, vy = going
        else:
            vx, vy = scene.ways.get(key, scene.rest) if key else scene.rest
        speeds[index] = math.hypot(vx, vy)
        previous = float(when)
        if not _barred(scene.barred, x + vx * step, y + vy * step):
            x, y, stopped = _moved_against(scene.solids, (x, y), (vx * step, vy * step))
            if scene.pushes is not None and stopped:
                # A carried body stopped along a way keeps none of its going that way, as a body does at a face that
                # gives nothing back (core/worlds/physics.py).
                going = tuple(0.0 if axis in stopped else part for axis, part in enumerate(going))
                vx, vy = going
        if gravity is not None:
            if scene.solids.touches_toward((x, y), gravity):
                fall = (0.0, 0.0)
            else:
                x, y, landed = _moved_against(
                    scene.solids, (x, y),
                    tuple(speed * step + pull * step * step / 2 for speed, pull in zip(fall, gravity, strict=True)),
                )
                fall = tuple(0.0 if axis in landed else speed + gravity[axis] * step
                             for axis, speed in enumerate(fall))
        x, y = _within(x, y, scene.bounds)
        if offsets is not None:
            meant = offsets[index]
            if meant[0] != carried[0] or meant[1] != carried[1]:
                before = (x, y)
                x, y, _stopped = _moved_against(scene.solids, (x, y), (meant[0] - carried[0], meant[1] - carried[1]))
                x, y = _within(x, y, scene.bounds)
                carried = (carried[0] + x - before[0], carried[1] + y - before[1])
        xs[index], ys[index] = x, y
    return xs, ys, speeds, going, (vx, vy)


def _within(x: float, y: float, bounds: tuple[float, float, float, float]) -> tuple[float, float]:
    low_x, low_y, high_x, high_y = bounds
    x = min(max(x, low_x), high_x) if high_x >= low_x else x
    y = min(max(y, low_y), high_y) if high_y >= low_y else y
    return x, y


def _moved_against(solids: Any, at: tuple[float, float], by: tuple[float, float]) -> tuple[float, float, frozenset[int]]:
    """Advance from the current pose, allowing exit from coarse occupancy cells."""
    position, blocked = solids.slide(at, by, observed_free_start=True)
    return float(position[0]), float(position[1]), blocked


def _what_stops_her(choosing: Any, mine: Any) -> Any:
    """What stops her body, as boxes to sweep it against (core/cognition/swept_boxes.py), or None where nothing is known
    to: the walls her way round them has found (core/agency/a_way_through.py), and the still things she meets as
    nothing but in her way, of a kind seen to stop her (core/cognition/what_a_meeting_does_to_a_going.py) or found
    to be in her way (core/agency/who_is_who.py). What is worth meeting or costs her is not among them: meeting it is
    weighed, not stopped at."""
    from core.agency.what_meeting_things_does import IGNORE
    from core.cognition.swept_boxes import SweptBoxes

    boxes: list[tuple[tuple[float, float], tuple[float, float]]] = []
    through = getattr(choosing, "way_through", None)
    cell = float(getattr(through, "cell", 0.0) or 0.0) if through is not None else 0.0
    if cell > 0.0 and not getattr(choosing.moves, "view_is_moving", False):
        boxes += [(((cx + 0.5) * cell, (cy + 0.5) * cell), (cell, cell))
                  for cx, cy in sorted(through.terrain_obstructions)]
    meetings = getattr(getattr(choosing, "physics", None), "meetings", None)
    solid = meetings.solid_to(int(mine.kind)) if meetings is not None else {}
    who = getattr(choosing, "who", None)
    stance = getattr(choosing, "stance", None)
    at = getattr(choosing, "at", None)
    others = getattr(choosing, "others", None)
    for thing in (others() if callable(others) else ()):
        if getattr(thing, "moved", False) or not float(thing.w) > 0.0 or not float(thing.h) > 0.0:
            continue
        if at is not None and getattr(thing, "seen", None) != at:
            continue
        in_her_way = who is not None and _found_in_her_way(who, thing)
        if int(thing.kind) not in solid and not in_her_way:
            continue
        if callable(stance) and stance(thing) != IGNORE:
            continue
        boxes.append(((float(thing.x), float(thing.y)), (float(thing.w), float(thing.h))))
    if not boxes:
        return None
    return SweptBoxes(boxes, (float(mine.w), float(mine.h)))


def _found_in_her_way(who: Any, thing: Any) -> bool:
    from core.agency.who_is_who import IN_HER_WAY

    found = who.of(thing)
    return bool(getattr(found, "sure", False)) and getattr(found, "name", None) == IN_HER_WAY


def _run(scene: _Scene, plan: Plan, goal: tuple[float | None, float | None], held: str, caution: float,
         *, trajectory: _BodyPath) -> Imagined:
    """Her thing run under ``plan``, held against the world as it goes, and what that comes to."""
    times = scene.times
    xs, ys, speeds, going, (vx, vy) = trajectory
    worth, gets, costs = 0.0, 0, 0
    if scene.worth.size:
        # The plan held against the world at each pace, and what it comes to taken over all of them.
        for layer in range(len(PACES)):
            met, got, lost = _what_it_meets(scene, layer, xs, ys, caution, speeds,
                                            _chased(scene, layer, xs, ys) if scene.chasing.any() else None)
            worth += met / len(PACES)
            gets, costs = (got, lost) if PACES[layer] == 1.0 else (gets, costs)
    covers = 0
    if scene.ground is not None:
        met, covers = _ground_gone_over(scene.ground, xs, ys)
        worth += met
    gx, gy = goal
    relation_forecast = None
    if gx is not None or gy is not None:
        reach = max(1.0, max((math.hypot(*way) for way in scene.ways.values()), default=1.0) * float(times[-1]))
        if scene.arriving:
            reach = max(reach, math.hypot((scene.start[0] - gx) if gx is not None else 0.,
                                         (scene.start[1] - gy) if gy is not None else 0.))
        far = math.hypot((xs[-1] - gx) if gx is not None else 0.0, (ys[-1] - gy) if gy is not None else 0.0)
        if scene.relation is not None:
            bands = scene.relation_bounds
            dx = np.maximum(0., np.maximum(bands[:, :, 0]-xs, xs-bands[:, :, 2]))
            dy = np.maximum(0., np.maximum(bands[:, :, 1]-ys, ys-bands[:, :, 3]))
            distances = np.hypot(dx, dy)
            far = float(distances[:, -1].mean())
            # Track the region throughout the forecast. An endpoint alone
            # can prefer a detour that only returns at the horizon's end.
            worth -= FAR_FROM_THE_GOAL * min(2., float(distances.mean()) / reach)
            relative_speed = math.hypot(vx-scene.relation_velocity[0], vy-scene.relation_velocity[1])
            worth -= FAR_FROM_THE_GOAL * min(2., relative_speed * float(times[-1]) / reach)
            relation_forecast = RelationForecast(scene.relation.region, far, float(distances.mean()), relative_speed)
        worth -= FAR_FROM_THE_GOAL * min(2.0, far / reach)
        if scene.arriving and scene.pushes is not None:
            # A plan ending near the place at speed still has to stop. Give
            # it the cost of half that remaining room beyond the horizon.
            room = stopping_distance(going, scene.arrival_goal, scene.pushes)
            worth -= FAR_FROM_THE_GOAL * .5 * room / reach
            excess = arrival_excess((float(xs[-1]), float(ys[-1])), going, scene.arrival_goal, scene.pushes,
                                    scene.arrival_near, scene.arrival_gentle)
            worth -= LOSS * excess / max(1., scene.arrival_gentle)
    # A fixed switch tax can leave a current geometric constraint unmet.
    # Region tracking already scores waiting, and the scene owns delivery
    # delay. Stable plan ordering still resolves equal alternatives.
    if scene.relation is None:
        if plan.first != held:
            worth -= CHANGING
        if not plan.first and len(plan.held) > 1:
            worth -= WAITING * plan.held[1][0]
    return Imagined(plan, worth, gets, costs, (float(xs[-1]), float(ys[-1])), covers, relation=relation_forecast,
                    path=(xs, ys))


def _chased(scene: _Scene, layer: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Where each thing is at each step, at one pace, with those that come for her turned toward where her path has her
    then, as fast as each has been seen to turn and no faster than it has been seen to go: one seen turning at once
    goes straight at her and no further."""
    where = scene.where[layer].copy()
    pace = PACES[layer]
    for column in np.flatnonzero(scene.chasing):
        x, y = scene.chase_from[column]
        vx, vy = scene.chase_going[column] * pace
        turn, top = float(scene.chase_turn[column]) * pace, float(scene.chase_top[column]) * pace
        previous = 0.0
        for row, when in enumerate(scene.times):
            step = float(when) - previous
            previous = float(when)
            dx, dy = float(xs[row]) - x, float(ys[row]) - y
            far = math.hypot(dx, dy)
            if not math.isfinite(turn):
                go = min(far, top * step)
                x, y = (x + dx / far * go, y + dy / far * go) if far > 1e-9 else (x, y)
            else:
                if far > 1e-9:
                    vx, vy = vx + dx / far * turn * step, vy + dy / far * turn * step
                speed = math.hypot(vx, vy)
                if speed > top > 0.0:
                    vx, vy = vx * top / speed, vy * top / speed
                x, y = x + vx * step, y + vy * step
            where[row, column] = (x, y)
    return where


def _ground_gone_over(ground: Any, xs: np.ndarray, ys: np.ndarray) -> tuple[float, int]:
    """What a path's going over ground not yet gone over is worth, each new cell the sooner the better, and how many."""
    worth, new = 0.0, set()
    for index, (x, y) in enumerate(zip(xs, ys, strict=True)):
        cell = ground.cell_of(*ground.mark_of(float(x), float(y)))
        if cell is not None and cell not in ground.marked and cell not in new:
            new.add(cell)
            worth += A_CELL_GONE_OVER * (SOONER ** index)
    return worth, len(new)


def _what_it_meets(scene: _Scene, layer: int, xs: np.ndarray, ys: np.ndarray, caution: float,
                   speeds: np.ndarray | None = None, where: np.ndarray | None = None) -> tuple[float, int, int]:
    """What her path meets in the world run at one pace: its worth, how many worth getting it gets, how many cost her.
    A carried body coming onto a thing faster than it can be met breaks on it: that meeting costs. ``where`` is where
    each thing is at each step, where it is not the world's own going (things that come for her)."""
    where, there = (scene.where[layer] if where is None else where), scene.there[layer]
    apart_x = np.abs(where[:, :, 0] - xs[:, None])
    apart_y = np.abs(where[:, :, 1] - ys[:, None])
    reach_x = (scene.sizes[:, 0][None, :] + scene.size[0]) / 2
    reach_y = (scene.sizes[:, 1][None, :] + scene.size[1]) / 2
    costly = scene.worth < 0
    berth = np.broadcast_to(_berth(scene, caution, costly), (*apart_x.shape, 2))
    meets = (apart_x <= reach_x + berth[..., 0]) & (apart_y <= reach_y + berth[..., 1]) & there
    worth, gets, costs, lost_at = 0.0, 0, 0, len(xs)
    firsts = [int(hits[0]) if hits.size else -1 for hits in (np.flatnonzero(meets[:, c]) for c in range(scene.worth.size))]
    if scene.pushes is not None and speeds is not None and scene.gentle.size:
        # Contact can begin between two imagined pictures. The greatest
        # endpoint speed bounds a constant push's speed through that step.
        through_step = np.maximum(speeds, np.r_[math.hypot(*scene.going), speeds[:-1]])
        for column, first in enumerate(firsts):
            if first >= 0 and not costly[column] and through_step[first] > scene.gentle[column]:
                costly = costly.copy()
                costly[column] = True
    value = scene.worth
    if scene.met_as is not None and scene.by_terms.size == costly.size and scene.by_terms.any():
        firsts, costly, value = _as_each_would_be_met(scene, where, there, xs, ys, apart_x, apart_y, reach_x, reach_y,
                                                      berth, firsts, costly)
    for column, first in enumerate(firsts):
        if first >= 0 and costly[column]:
            costs += 1
            worth += -LOSS * caution * (SOONER ** first)
            lost_at = min(lost_at, first)
    for column, first in enumerate(firsts):
        # What is got after she has been hit is not got.
        if first >= 0 and not costly[column] and first < lost_at:
            gets += 1
            worth += value[column] * (SOONER ** first)
    return worth, gets, costs


def _berth(scene: _Scene, caution: float, costly: np.ndarray) -> np.ndarray:
    """What costs her is given a berth, the wider the lower she is; and as wide again as it could swerve off its going in
    the time before she can answer it, which no plan made now can see coming, along the ways it can go: a thing never
    seen to go up cannot swerve up (core/agency/the_ways_each_can_go.py). By step (or one for every step), thing, and
    across then down."""
    base = np.where(costly, 2.0 * caution, 0.0)[None, :, None]
    if not (scene.swerves.size == costly.size and scene.swerves.any()):
        return np.repeat(base, 2, axis=2)
    unsure = np.minimum(scene.times, scene.answer_s)[:, None] * scene.swerves[None, :]
    unsure = np.where(costly[None, :], unsure, 0.0)
    shares = scene.swerve_shares if scene.swerve_shares.shape == (costly.size, 2) else np.ones((costly.size, 2))
    return base + unsure[:, :, None] * shares[None, :, :]


def _crossings(scene: _Scene, xs: np.ndarray, ys: np.ndarray, caution: float) -> tuple[Crossing, ...]:
    """What her way under ``plan`` meets at the pace she measured the world going, soonest first: each thing, when, how
    the meeting would come, and what she judges it would come to (``Crossing``)."""
    if not scene.worth.size:
        return ()
    layer = PACES.index(1.0)
    where = _chased(scene, layer, xs, ys) if scene.chasing.any() else scene.where[layer]
    there = scene.there[layer]
    apart_x = np.abs(where[:, :, 0] - xs[:, None])
    apart_y = np.abs(where[:, :, 1] - ys[:, None])
    reach_x = (scene.sizes[:, 0][None, :] + scene.size[0]) / 2
    reach_y = (scene.sizes[:, 1][None, :] + scene.size[1]) / 2
    berth = np.broadcast_to(_berth(scene, caution, scene.worth < 0), (*apart_x.shape, 2))
    meets = (apart_x <= reach_x + berth[..., 0]) & (apart_y <= reach_y + berth[..., 1]) & there
    firsts = [int(hits[0]) if hits.size else -1 for hits in (np.flatnonzero(meets[:, c]) for c in range(scene.worth.size))]
    costly, value = scene.worth < 0, scene.worth
    if scene.met_as is not None and scene.by_terms.size == costly.size and scene.by_terms.any():
        firsts, costly, value = _as_each_would_be_met(scene, where, there, xs, ys, apart_x, apart_y, reach_x, reach_y,
                                                      berth, firsts, costly)
    found = []
    for column, first in enumerate(firsts):
        if first < 0:
            continue
        how = _how_they_would_meet(scene, where, xs, ys, column, first,
                                   tuple(berth[first, column].tolist()) if costly[column] else (0.0, 0.0))
        comes_to = "cost" if costly[column] else "gain" if value[column] > 0 else "nothing"
        found.append(Crossing(scene.numbers[column] if column < len(scene.numbers) else column, scene.kinds[column],
                              float(scene.times[first]), how, comes_to))
    return tuple(sorted(found, key=lambda crossing: crossing.after_s))


def _how_they_would_meet(scene: _Scene, where: np.ndarray, xs: np.ndarray, ys: np.ndarray, column: int,
                         step: int, grown: tuple[float, float] = (0.0, 0.0)) -> frozenset[str]:
    """How her imagined path and a thing's would meet at ``step``, told from the step before it as a meeting seen is
    told from the picture before it (core/agency/how_a_meeting_comes.py). ``grown`` is the berth the thing is given
    on each side, across and down: a meeting within it is told as the thing that large would be met."""
    from core.agency.how_a_meeting_comes import how_it_met

    if step > 0:
        before, then = step - 1, float(scene.times[step - 1])
        her_before = (float(xs[before]), float(ys[before]))
        its_before = (float(where[before, column, 0]), float(where[before, column, 1]))
    else:
        then = 0.0
        her_before = scene.start
        # Where it stood as the plan began: its first step taken back along its going.
        ahead = where[min(1, len(scene.times) - 1), column]
        its_before = (float(2 * where[0, column, 0] - ahead[0]), float(2 * where[0, column, 1] - ahead[1]))
    span = max(float(scene.times[step]) - then, STEP_S / 2)
    her_going = ((float(xs[step]) - her_before[0]) / span, (float(ys[step]) - her_before[1]) / span)
    its_going = ((float(where[step, column, 0]) - its_before[0]) / span,
                 (float(where[step, column, 1]) - its_before[1]) / span)
    size = (float(scene.sizes[column, 0]) + 2 * grown[0], float(scene.sizes[column, 1]) + 2 * grown[1])
    return how_it_met(her_before, scene.size, her_going, its_before, size, its_going, scene.down)


def _as_each_would_be_met(scene: _Scene, where: np.ndarray, there: np.ndarray, xs: np.ndarray, ys: np.ndarray,
                          apart_x: np.ndarray, apart_y: np.ndarray, reach_x: np.ndarray, reach_y: np.ndarray,
                          berth: np.ndarray, firsts: list[int], costly: np.ndarray
                          ) -> tuple[list[int], np.ndarray, np.ndarray]:
    """For things whose meeting turns on a term (core/agency/meeting_by_what_she_is.py), what this path's meeting with
    each would come to, taken in the order the path meets them.

    How each would be met is a term (core/agency/how_a_meeting_comes.py), and so is what the path met before it: a
    thing met after another, within the moment imagined, is met "after" that kind, as a ghost met after the thing that
    turns the tables is met. Come within its berth the way that costs, it costs there, as any costly thing does. Come
    within it the way that pays, what counts is whether the path then touches it, and how: a path that goes over a
    thing without touching it meets nothing."""
    from core.agency.what_meeting_things_does import MEET

    firsts, costly, value = list(firsts), costly.copy(), scene.worth.astype(float).copy()
    # What the path touches, and when, taken in the order it happens: what a costly thing's berth is entered at is not
    # a meeting of it, and whatever a path that enters it comes to, it costs.
    met_before: list[tuple[int, int]] = []
    coming = [(first, column, False) for column, first in enumerate(firsts) if first >= 0]
    heapq.heapify(coming)
    while coming:
        step, column, touched = heapq.heappop(coming)
        kind = scene.kinds[column]
        if not scene.by_terms[column]:
            if not costly[column]:
                met_before.append((step, kind))
            continue
        after = frozenset(f"after {k}" for at, k in met_before if at < step and k != kind)
        if not touched:
            grown = tuple(berth[step, column].tolist())
            if scene.met_as(kind, _how_they_would_meet(scene, where, xs, ys, column, step, grown) | after) != MEET:
                costly[column] = True
                continue
            touching = ((apart_x[:, column] <= reach_x[0, column]) & (apart_y[:, column] <= reach_y[0, column])
                        & there[:, column])
            touches = np.flatnonzero(touching)
            firsts[column] = int(touches[0]) if touches.size else -1
            if touches.size:
                heapq.heappush(coming, (firsts[column], column, True))
            continue
        if scene.met_as(kind, _how_they_would_meet(scene, where, xs, ys, column, step) | after) == MEET:
            costly[column] = False
            value[column] = GAIN
            met_before.append((step, kind))
        else:
            costly[column] = True
    return firsts, costly, value


def _barred(barred: Any, x: float, y: float) -> bool:
    if not barred:
        return False
    cells, cell = barred
    return bool(cell) and (int(x // cell), int(y // cell)) in cells
