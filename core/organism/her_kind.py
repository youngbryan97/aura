"""Creatures of her kind: variants of her that live by what they choose, split, inherit and die, in a world that is not hers.

Each creature chooses as she does, by the learner under her own choices (core/agency/what_acts_are_worth.py), from offers put as
hers are (``Option``), and learns from what came of them by her own reckoning (``CameOf.reward``). It differs from her in its
``Temper``: how unsure it starts, how noisy it takes an outcome to be, how much one sort of act says of another, how fast old
outcomes fade, and how boldly it tries what it is unsure of. In her those five are set by hand.

Nothing here ranks creatures or picks parents. A creature is fed by what its choices come to and by nothing else, food is shared
among all that are alive, and living costs the same for each. One that has enough for two splits in two; one with nothing left
dies, and each may die of age. The child has its parent's temper, a little changed, and none of what its parent learned.

That descendants fare better than founders shows selection only beside two lineages that differ in one thing each: one whose
children get a founder's temper and not their parent's, and one in which a creature is fed what another's choice came to, so
that as much food goes round and none of it turns on the temper of whoever eats it. ``fares`` puts a temper alone in worlds none of them lived in, which is how each is judged.

She is one continuing individual and no part of this: creatures are made and end in memory, and nothing is promoted into her here.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import astuple, dataclass, field, fields

import numpy as np

from core.agency.what_acts_are_worth import Temper, WhatActsAreWorth
from core.agency.what_she_does_next import CameOf, Option

__all__ = ["Creature", "Life", "World", "bred", "drawn_wide", "fares", "lived"]

#: What living a day costs, against a day's food of at most one; what a child is given; and the days a life is long on average.
#: Set by whether populations last, on worlds 1 to 4, before it was looked at whether anything was selected.
UPKEEP, A_CHILD, LONG = 0.1, 6.0, 160.0
#: How far a child's temper may be from its parent's, as a spread in its own (logarithmic) measure.
CHANGES_BY = 0.12
#: How many creatures the world feeds in full.
ROOM = 40


@dataclass(slots=True)
class World:
    """Sorts of act, each with a worth of its own that something known beforehand says part of. Which sort is worth what changes
    without notice, two of them trading places, so there is as much to be had on any day as on any other."""

    seed: int
    #: How often the worth of a sort changes, and how far one outcome is from it: each world has its own where none is given.
    changes: float | None = None
    noise: float | None = None
    sorts: int = 6
    offers: int = 4
    rng: np.random.Generator = field(init=False)
    worth: np.ndarray = field(init=False)
    says: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng([self.seed, 11])
        changes, noise = float(np.exp(self.rng.uniform(math.log(1 / 400), math.log(1 / 25)))), float(self.rng.uniform(0.1, 0.5))
        self.changes = changes if self.changes is None else self.changes
        self.noise = noise if self.noise is None else self.noise
        self.worth = self.rng.permutation(np.linspace(-0.9, 0.9, self.sorts))
        self.says = self.rng.uniform(-0.5, 0.5, self.sorts)

    def turns(self) -> None:
        """A day goes by."""
        for sort in np.flatnonzero(self.rng.random(self.sorts) < self.changes):
            other = int(self.rng.integers(self.sorts))
            self.worth[[sort, other]] = self.worth[[other, sort]]
            self.says[sort] = self.rng.uniform(-0.5, 0.5)

    def offered(self) -> list[tuple[int, Option]]:
        out = []
        for sort in self.rng.choice(self.sorts, self.offers, replace=False):
            wanted = float(self.rng.random())
            out.append((int(sort), Option(f"{sort}", f"sort {sort}", "", known={"wanted": wanted})))
        return out

    def came(self, sort: int, option: Option) -> CameOf:
        """What an act comes to: how far it got, as hers is told."""
        worth = self.worth[sort] + self.says[sort] * (option.known["wanted"] - 0.5) + self.rng.normal(0.0, self.noise)
        return CameOf(got=float(np.clip((worth + 1.0) / 2.0, 0.0, 1.0)))


class Creature:
    """One that chooses as she does, with a temper of its own."""

    __slots__ = ("born", "children", "food", "learned", "parent", "rng", "temper", "ends", "ate", "days")

    def __init__(self, temper: Temper, rng: np.random.Generator, *, born: int = 0, food: float = A_CHILD, parent: Creature | None = None) -> None:
        self.temper, self.rng, self.born, self.food, self.parent = temper, rng, born, food, parent
        self.learned = WhatActsAreWorth(temper)
        self.children, self.ate, self.days = 0, 0.0, 0
        self.ends = born + rng.exponential(LONG)

    def chooses(self, offers: Sequence[tuple[int, Option]]) -> tuple[int, Option] | None:
        """By a draw of what acts are worth, as she does; None where it rests, where she would."""
        learned = self.learned
        rows = [learned._vector(option.features(), grow=True) for _sort, option in offers]
        rows = [np.concatenate([row, np.zeros(len(learned._names) - len(row))]) for row in rows]
        mean, spread = learned._posterior()
        drawn = learned._drawn(mean, spread, self.rng)
        best = max(range(len(rows)), key=lambda at: float(rows[at] @ drawn))
        return None if rows[best] @ drawn <= 0.0 and rows[best] @ mean < 0.0 else offers[best]

    def does(self, world: World, offers: Sequence[tuple[int, Option]]) -> float:
        """Lives a day: what the act it chose came to, and nothing where it rested."""
        self.days += 1
        chosen = self.chooses(offers)
        if chosen is None:
            return 0.0
        sort, option = chosen
        reward = world.came(sort, option).reward(option.cost_s)
        self.learned._take_in(option.features(), reward, 1.0)
        return reward


# ── what is inherited ────────────────────────────────────────────────

def _measured(temper: Temper) -> np.ndarray:
    """A temper in the measure its parts change in: how many outcomes are remembered, and not the rate they fade at."""
    unsure, noise, shared, keeps, bold = astuple(temper)
    return np.log([unsure, noise, shared, 1.0 / (1.0 - keeps), bold])


def _temper(measured: np.ndarray) -> Temper:
    unsure, noise, shared, remembers, bold = np.exp(np.clip(measured, _LEAST, _MOST))
    return Temper(float(unsure), float(noise), float(shared), 1.0 - 1.0 / float(remembers), float(bold))


#: The tempers founders are drawn from, and the furthest any may go: wide of hers on every side.
_LEAST, _MOST = np.log([0.02, 0.02, 0.02, 4.0, 0.05]), np.log([5.0, 5.0, 2.0, 4000.0, 5.0])


def drawn_wide(rng: np.random.Generator) -> Temper:
    return _temper(rng.uniform(_LEAST, _MOST))


def bred(parent: Temper, rng: np.random.Generator) -> Temper:
    return _temper(_measured(parent) + rng.normal(0.0, CHANGES_BY, len(fields(Temper))) * (_MOST - _LEAST) / 2.0)


# ── lives ────────────────────────────────────────────────────────────

@dataclass(slots=True)
class Life:
    """What came of a population: who is left, who has died, and how many there were."""

    left: list[Creature]
    ended: list[Creature]
    founders: list[Temper]
    alive: list[int]
    generations: float

    def selection(self) -> np.ndarray:
        """How much more of each part of a temper was handed on than there was: the covariance of how many children a creature
        had, beside the average, with what it was born with (Price 1970). Of those whose lives are over."""
        if len(self.ended) < 2:
            return np.zeros(len(fields(Temper)))
        had = np.array([one.children for one in self.ended], dtype=float)
        born_with = np.array([_measured(one.temper) for one in self.ended])
        return ((had / max(had.mean(), 1e-9) - 1.0)[:, None] * (born_with - born_with.mean(axis=0))).mean(axis=0)

    def resembles(self) -> float:
        """How like its parent a child is, over the parts of a temper: the slope of child on parent."""
        pairs = [(_measured(one.parent.temper), _measured(one.temper)) for one in (*self.left, *self.ended) if one.parent is not None]
        if len(pairs) < 3:
            return 0.0
        of, on = (np.array(side) - np.array(side).mean(axis=0) for side in zip(*pairs, strict=True))
        return float((of * on).sum() / max((of * of).sum(), 1e-12))


def lived(seed: int, *, days: int = 1500, inherits: bool = True, chooses_its_food: bool = True,
          changes: float | None = None, noise: float | None = None) -> Life:
    """A population from founders drawn wide, for so many days. ``inherits`` and ``chooses_its_food`` are what is taken away
    from the two it is held beside."""
    rng, world = np.random.default_rng([seed, 5]), World(seed, changes, noise)
    founders = [drawn_wide(rng) for _ in range(ROOM)]
    alive = [Creature(temper, np.random.default_rng([seed, 7, at])) for at, temper in enumerate(founders)]
    ended: list[Creature] = []
    counted, made, depth = [], len(alive), {id(one): 0 for one in alive}
    for day in range(days):
        world.turns()
        came = np.array([one.does(world, world.offered()) for one in alive])
        if not chooses_its_food:
            came = came[rng.permutation(len(alive))]
        # There is so much food in a day: where more are alive than it feeds, each gets less. What goes wrong is paid in full.
        fed = np.where(came > 0.0, came * min(1.0, ROOM / len(alive)), came)
        still = []
        for one, food in zip(alive, fed, strict=True):
            one.ate += float(food)
            one.food += float(food) - UPKEEP
            if one.food <= 0.0 or day >= one.ends:
                ended.append(one)
                continue
            still.append(one)
            if one.food >= 2.0 * A_CHILD:
                one.food -= A_CHILD
                one.children += 1
                own = np.random.default_rng([seed, 7, made])
                made += 1
                of = one.temper if inherits else founders[int(rng.integers(len(founders)))]
                child = Creature(bred(of, rng), own, born=day, parent=one)
                depth[id(child)] = depth[id(one)] + 1
                still.append(child)
        alive = still
        counted.append(len(alive))
        if not alive:
            break
    return Life(alive, ended, founders, counted, float(np.mean([depth[id(one)] for one in alive])) if alive else 0.0)


def fares(temper: Temper, worlds: Sequence[int], *, days: int = 300) -> float:
    """What a day comes to on average for a creature of this temper, alone, over whole new lives in each of these worlds."""
    came = []
    for seed in worlds:
        world, one = World(seed), Creature(temper, np.random.default_rng([seed, 13]))
        for _ in range(days):
            world.turns()
            came.append(one.does(world, world.offered()))
    return float(np.mean(came))
