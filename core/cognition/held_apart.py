"""Unknowns held apart around the few that join them, every way weighed exactly.

What could still be (core/cognition/what_could_still_be.py) holds the ways some unknowns could be as blocks, and a block
splits along every unknown an observation tells apart. Where the unknowns fall into groups that touch one another only
through a few shared unknowns, the blocks multiply as the groups do. A game naming seven things, each thing's place, role
and motion joined to the others only by how the player moves and whether it jumps, split into blocks that took 23 GB on 5
December 2026; it was then held to 10,000 blocks, and past them weighed only roughly.

Here each group is one table: the weight of each of its ways, for each way the shared unknowns could be. Given the shared
unknowns the groups are apart, so every answer is summed group by group (variable elimination on a star), and what is held
grows as the groups are added together. Nothing is set aside, and every share is exact.

What happens is told as it is to what could still be: an observation, which may bear on the shared unknowns and on one
group, or sets of values together that cannot be. Those may span several groups, as one whole way that was tried and
could not be begun does. They are kept as boxes apart from one another, and what each still holds is taken off every
answer, worked out from the tables as they are when it is asked. An observation bearing on two groups would join them,
and is refused.

Nothing here knows what the unknowns are about.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.cognition.what_could_still_be import RuledOut, _without

__all__ = ["HeldApart"]


def _log_sum(rows: np.ndarray) -> np.ndarray:
    """log(sum(exp(rows))) along the last axis, -inf where every entry is."""
    top = np.max(rows, axis=-1)
    safe = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return np.where(np.isfinite(top), safe + np.log(np.sum(np.exp(rows - safe[..., None]), axis=-1)), -np.inf)


@dataclass
class HeldApart:
    """Every way some unknowns could be, held as one table per group of them for each way the unknowns they share could
    be; and what cannot be that spans groups, as boxes apart from one another."""

    unknowns: dict[str, tuple]
    shared: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    #: The log of how likely all that happened was, for each way the shared unknowns could be.
    weights: np.ndarray
    #: For each group, the log of how likely what happened was under each of its ways, for each way the shared could be.
    tables: list[np.ndarray]
    #: What cannot be and spans groups: every unknown's values, apart from one another.
    boxes: list[dict[str, frozenset]] = field(default_factory=list)
    ruled_out: list[RuledOut] = field(default_factory=list)
    observed: int = 0
    #: Each shared way and each group's ways, as the index of each unknown's value.
    _at: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @classmethod
    def of(cls, unknowns: Mapping[str, Iterable[Hashable]], apart: Sequence[Sequence[str]]) -> HeldApart:
        """Every way ``unknowns`` could be, each group of ``apart`` held apart from the others; the unknowns in no group
        are what the groups share."""
        held = {str(name): tuple(dict.fromkeys(values)) for name, values in unknowns.items()}
        if any(not values for values in held.values()):
            raise ValueError("an unknown with no value it could take leaves no way at all")
        groups = tuple(tuple(group) for group in apart)
        grouped = [name for group in groups for name in group]
        if len(set(grouped)) != len(grouped) or not set(grouped) <= set(held):
            raise ValueError("each unknown held apart is an unknown here, in one group")
        shared = tuple(name for name in held if name not in set(grouped))
        at: dict[str, np.ndarray] = {}
        for names in (shared, *groups):
            combos = list(itertools.product(*(range(len(held[name])) for name in names)))
            for i, name in enumerate(names):
                at[name] = np.array([c[i] for c in combos], dtype=np.int64)
        ways = len(at[shared[0]]) if shared else 1
        return cls(unknowns=held, shared=shared, groups=groups, weights=np.zeros(ways),
                   tables=[np.zeros((ways, math.prod(len(held[n]) for n in group))) for group in groups], _at=at)

    # ── where an unknown is held ───────────────────────────────────────────────────────────────────────────────────────

    def _group_of(self, name: str) -> int | None:
        return next((g for g, names in enumerate(self.groups) if name in names), None)

    def _shared_fits(self, values: Mapping[str, frozenset]) -> np.ndarray:
        fits = np.ones(len(self.weights), dtype=bool)
        for name in self.shared:
            if name in values:
                fits &= np.isin(self._at[name], [self.unknowns[name].index(v) for v in values[name]])
        return fits

    def _group_fits(self, g: int, values: Mapping[str, frozenset]) -> np.ndarray:
        fits = np.ones(self.tables[g].shape[1], dtype=bool)
        for name in self.groups[g]:
            if name in values:
                fits &= np.isin(self._at[name], [self.unknowns[name].index(v) for v in values[name]])
        return fits

    # ── what happens ────────────────────────────────────────────────────────────────────────────────────────────────

    def observe(self, reads: Sequence[str], likelihood: Callable[..., float], because: str = "") -> int:
        """What happened, told by how likely it would have been for each set of values of the unknowns it bears on
        (``likelihood(*values)``, in the order of ``reads``), as to what could still be. How many ways died."""
        reads = tuple(reads)
        unknown = [r for r in reads if r not in self.unknowns]
        if unknown:
            raise KeyError(f"not unknowns here: {unknown}")
        touched = {g for r in reads if (g := self._group_of(r)) is not None}
        if len(touched) > 1:
            raise ValueError("an observation bearing on two groups held apart would join them")
        before = self.ways()
        self.observed += 1
        g = touched.pop() if touched else None
        shape = self.weights.shape if g is None else self.tables[g].shape
        # The index of each read unknown's value in each cell: a shared unknown runs down the rows, a group's across.
        def cells(r: str) -> np.ndarray:
            if g is None:
                return self._at[r]
            return np.broadcast_to(self._at[r][:, None] if r in self.shared else self._at[r][None, :], shape)

        size = int(np.prod(shape))
        stacked = np.stack([cells(r).reshape(-1) for r in reads]) if reads else np.zeros((0, size), dtype=np.int64)
        if reads:
            combos, where = np.unique(stacked.T, axis=0, return_inverse=True)
            where = np.asarray(where).reshape(shape)
        else:
            combos, where = np.zeros((1, 0), dtype=np.int64), np.zeros(shape, dtype=np.int64)
        chances = np.array([max(0.0, float(likelihood(*(self.unknowns[r][int(i)] for r, i in zip(reads, combo, strict=True))))) for combo in combos])
        with np.errstate(divide="ignore"):
            logs = np.log(chances)[where]
        alive = np.isfinite(self.weights if g is None else self.tables[g] + self.weights[:, None])
        for k, chance in enumerate(chances):
            if chance <= 0.0 and np.any(alive & (where == k)):
                self.ruled_out.append(RuledOut(tuple((r, (self.unknowns[r][int(i)],)) for r, i in zip(reads, combos[k], strict=True)),
                                               self.observed, because))
        if g is None:
            self.weights = self.weights + logs
        else:
            self.tables[g] = self.tables[g] + logs
        return before - self.ways()

    def exclude_products(self, exclusions: Iterable[tuple[Mapping[str, Iterable[Hashable]], str]]) -> int:
        """Sets of values together that cannot be, each with why, as one observation. How many ways were ruled out."""
        refuted = []
        for values, because in exclusions:
            if any(name not in self.unknowns for name in values):
                raise KeyError("the refutation refers to a different possibility space")
            box = {name: frozenset(group).intersection(self.unknowns[name]) for name, group in values.items()}
            if all(box.values()):
                refuted.append((box, because))
        if not refuted:
            return 0
        before = self.ways()
        self.observed += 1
        for box, because in refuted:
            touched = {g for name in box if (g := self._group_of(name)) is not None}
            if len(touched) <= 1:
                shared = self._shared_fits(box)
                if not touched:
                    self.weights = np.where(shared, -np.inf, self.weights)
                else:
                    g = touched.pop()
                    self.tables[g] = np.where(shared[:, None] & self._group_fits(g, box)[None, :], -np.inf, self.tables[g])
            else:
                whole = {name: frozenset(values) for name, values in self.unknowns.items()} | box
                pieces = [whole]
                for held in self.boxes:
                    pieces = [p for piece in pieces for p in _without(piece, held)]
                self.boxes.extend(pieces)
            self.ruled_out.append(RuledOut(tuple((name, tuple(sorted(group, key=repr))) for name, group in box.items()), self.observed, because))
        return before - self.ways()

    # ── what is held now ────────────────────────────────────────────────────────────────────────────────────────────

    def _by_value(self, name: str, within: Mapping[str, frozenset] | None = None) -> tuple[np.ndarray, list[int]]:
        """For each value of ``name``, the log weight of every way left that gives it, within ``within``, and how many
        such ways there are; boxes not taken off."""
        within = within or {}
        shared = np.where(self._shared_fits(within), self.weights, -np.inf)
        fits = [self._group_fits(g, within) for g in range(len(self.groups))]
        sums = [_log_sum(np.where(f[None, :], t, -np.inf)) for f, t in zip(fits, self.tables, strict=True)]
        counts = [(np.isfinite(t) & f[None, :]).sum(axis=1) for f, t in zip(fits, self.tables, strict=True)]
        live = np.isfinite(shared)
        values = len(self.unknowns[name])
        g = self._group_of(name)
        if g is None:
            rows = shared + sum(sums, np.zeros_like(shared))
            weight = np.array([_log_sum(rows[self._at[name] == v]) if np.any(self._at[name] == v) else -np.inf for v in range(values)])
            count = [sum(int(math.prod(int(c[s]) for c in counts)) for s in np.flatnonzero(live & (self._at[name] == v))) for v in range(values)]
            return weight, count
        others = shared + sum((s for i, s in enumerate(sums) if i != g), np.zeros_like(shared))
        joint = np.where(fits[g][None, :], others[:, None] + self.tables[g], -np.inf)
        weight = np.array([_log_sum(joint[:, self._at[name] == v].reshape(-1)) for v in range(values)])
        count = []
        for v in range(values):
            here = (np.isfinite(self.tables[g]) & fits[g][None, :] & (self._at[name] == v)[None, :]).sum(axis=1)
            count.append(sum(int(here[s]) * math.prod(int(c[s]) for i, c in enumerate(counts) if i != g) for s in np.flatnonzero(live)))
        return weight, count

    def _left(self, name: str) -> tuple[list[float], list[int], float]:
        """For each value of ``name``, its share of the weight of every way left before it is made one, how many ways
        left give it, and the log it is shared on."""
        weight, count = self._by_value(name)
        top = float(np.max(weight)) if np.any(np.isfinite(weight)) else -math.inf
        if not math.isfinite(top):
            return [0.0] * len(weight), [0] * len(weight), top
        mass = [math.exp(w - top) if math.isfinite(w) else 0.0 for w in weight]
        for box in self.boxes:
            inside, held = self._by_value(name, box)
            mass = [m - (math.exp(w - top) if math.isfinite(w) else 0.0) for m, w in zip(mass, inside, strict=True)]
            count = [c - h for c, h in zip(count, held, strict=True)]
        return [max(0.0, m) if c > 0 else 0.0 for m, c in zip(mass, count, strict=True)], count, top

    def ways(self) -> int:
        """How many ways are left, counted without writing them out."""
        name = next(iter(self.unknowns))
        return sum(self._left(name)[1])

    def written(self) -> int:
        """How many weights stand for the ways left."""
        return int(self.weights.size + sum(t.size for t in self.tables))

    def spread(self, name: str) -> dict[Any, float]:
        """How likely each value of ``name`` is now, over every way left."""
        mass, count, _top = self._left(name)
        total = sum(mass)
        if total <= 0.0:
            return {}
        values = self.unknowns[name]
        return {values[v]: m / total for v, m in sorted(enumerate(mass), key=lambda kv: -kv[1]) if count[v] > 0}

    def chance(self, name: str, value: Hashable) -> float:
        return self.spread(name).get(value, 0.0)

    def chance_of(self, values: Mapping[str, Hashable]) -> float:
        """How likely it is now that each unknown named has the value given, together, over every way left."""
        name = next(iter(self.unknowns))
        mass, _count, top = self._left(name)
        everything = sum(mass)
        if everything <= 0.0:
            return 0.0

        def total(weights: np.ndarray) -> float:
            return sum(math.exp(w - top) for w in weights if math.isfinite(w))

        within = {n: frozenset([v]) for n, v in values.items()}
        hit = total(self._by_value(name, within)[0])
        for box in self.boxes:
            both = {n: box[n] & within[n] if n in within else box[n] for n in box}
            if all(both.values()):
                hit -= total(self._by_value(name, both)[0])
        return max(0.0, hit) / everything

    def most_likely(self, name: str) -> Any:
        spread = self.spread(name)
        return next(iter(spread)) if spread else None

    def off_by_at_most(self) -> float:
        """Every way left is weighed by everything that happened, so no share is off."""
        return 0.0

    def exact(self) -> bool:
        return True

    def could_be(self, name: str) -> set:
        """Every value ``name`` could still be."""
        _mass, count, _top = self._left(name)
        return {self.unknowns[name][v] for v, c in enumerate(count) if c > 0}

    tracked = could_be

    def settled(self, name: str) -> Any:
        """The one value ``name`` could still be; None while it could be more than one."""
        left = self.could_be(name)
        return next(iter(left)) if len(left) == 1 else None

    def why_not(self, name: str, value: Hashable) -> list[str]:
        """What ruled out ways in which ``name`` was ``value``, in the order it happened."""
        return [r.because for r in self.ruled_out if any(n == name and value in vs for n, vs in r.values)]

    def why_not_these(self, values: Mapping[str, Hashable]) -> list[str]:
        """What ruled out ways giving each unknown named the value given, whatever the unknowns not named are."""
        return [r.because for r in self.ruled_out if all(n in values and values[n] in vs for n, vs in r.values)]
