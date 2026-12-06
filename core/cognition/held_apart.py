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
could not be begun does. Disjoint exclusion boxes allow integer support to be counted directly. For probabilities,
a local assignment retains only boxes that still match its choices. Group tables merge assignments with the same
remaining exclusions, and log-space sums combine the surviving mass. An observation bearing on two groups would
join them, and is refused.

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
        chances = np.array([
            float(likelihood(*(self.unknowns[r][int(i)] for r, i in zip(reads, combo, strict=True))))
            for combo in combos
        ])
        if not np.all(np.isfinite(chances)):
            raise ValueError("observation likelihoods must be finite")
        with np.errstate(divide="ignore"):
            logs = np.log(np.maximum(chances, 0.0))[where]
        self.observed += 1
        for k in np.flatnonzero(chances <= 0.0):
            fields = tuple((r, (self.unknowns[r][int(i)],)) for r, i in zip(reads, combos[k], strict=True))
            if self._count({name: frozenset(items) for name, items in fields}):
                self.ruled_out.append(RuledOut(fields, self.observed, because))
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

    def _unrestricted_marginal(self, name: str) -> np.ndarray:
        """Sum each value's log weights when no boxes span groups."""
        sums = [_log_sum(table) for table in self.tables]
        g = self._group_of(name)
        if g is None:
            rows = self.weights + sum(sums, np.zeros_like(self.weights))
            return np.array([_log_sum(rows[self._at[name] == v]) for v in range(len(self.unknowns[name]))])

        others = self.weights + sum((mass for i, mass in enumerate(sums) if i != g), np.zeros_like(self.weights))
        joint = others[:, None] + self.tables[g]
        return np.array([_log_sum(joint[:, self._at[name] == v].reshape(-1)) for v in range(len(self.unknowns[name]))])

    def _count_product(self, within: Mapping[str, frozenset]) -> int:
        live = self._shared_fits(within) & np.isfinite(self.weights)
        counts = [
            (np.isfinite(table) & self._group_fits(g, within)[None, :]).sum(axis=1)
            for g, table in enumerate(self.tables)
        ]
        return sum(math.prod(int(count[row]) for count in counts) for row in np.flatnonzero(live))

    def _count(self, within: Mapping[str, frozenset]) -> int:
        count = self._count_product(within)
        for box in self.boxes:
            both = {name: values & within[name] if name in within else values for name, values in box.items()}
            if all(both.values()):
                count -= self._count_product(both)
        return count

    def _box_membership(self) -> tuple[list[int], ...]:
        """For each local assignment, carry the boxes whose local constraints it meets."""
        def encode(width: int, fits: Callable[[Mapping[str, frozenset]], np.ndarray]) -> list[int]:
            membership = [0] * width
            for index, box in enumerate(self.boxes):
                bit = 1 << index
                for position in np.flatnonzero(fits(box)):
                    membership[position] |= bit
            return membership

        return (encode(len(self.weights), self._shared_fits), *(
            encode(table.shape[1], lambda box, g=g: self._group_fits(g, box))
            for g, table in enumerate(self.tables)
        ))

    def _log_weight(
        self, within: Mapping[str, frozenset], membership: tuple[list[int], ...],
    ) -> float:
        def positions(fits: np.ndarray, masks: list[int]) -> dict[int, list[int]]:
            groups: dict[int, list[int]] = {}
            for position in np.flatnonzero(fits):
                groups.setdefault(masks[position], []).append(int(position))
            return groups

        by_group = [
            positions(self._group_fits(g, within), membership[g + 1])
            for g in range(len(self.groups))
        ]
        # A box with every remaining choice inside it has already ruled out
        # the path. Intersect local masks to recognize that before expanding.
        forced = [(1 << len(self.boxes)) - 1] * (len(by_group) + 1)
        for g in reversed(range(len(by_group))):
            forced[g] = forced[g + 1]
            for matched in by_group[g]:
                forced[g] &= matched
        states: dict[int, np.ndarray] = {}
        for matched, rows in positions(self._shared_fits(within) & np.isfinite(self.weights), membership[0]).items():
            if matched & forced[0]:
                continue
            vector = np.full_like(self.weights, -np.inf)
            vector[rows] = self.weights[rows]
            states[matched] = vector
        for g, table in enumerate(self.tables):
            next_states: dict[int, np.ndarray] = {}
            for matched, columns in by_group[g].items():
                local = _log_sum(table[:, columns])
                for still_applicable, weight in states.items():
                    after = still_applicable & matched
                    if after & forced[g + 1]:
                        continue
                    contribution = weight + local
                    if not np.any(np.isfinite(contribution)):
                        continue
                    if after in next_states:
                        np.logaddexp(next_states[after], contribution, out=next_states[after])
                    else:
                        next_states[after] = contribution
            states = next_states
            if not states:
                return -math.inf
        surviving = states.get(0)
        return float(_log_sum(surviving)) if surviving is not None else -math.inf

    def ways(self) -> int:
        """How many ways are left, counted without writing them out."""
        return self._count({})

    def written(self) -> int:
        """How many weights stand for the ways left."""
        return int(self.weights.size + sum(t.size for t in self.tables))

    def spread(self, name: str) -> dict[Any, float]:
        """How likely each value of ``name`` is now, over every way left."""
        values = self.unknowns[name]
        if self.boxes:
            membership = self._box_membership()
            logs = [(value, self._log_weight({name: frozenset((value,))}, membership))
                    for value in values]
        else:
            logs = list(zip(values, self._unrestricted_marginal(name), strict=True))

        surviving = [(value, weight) for value, weight in logs if math.isfinite(weight)]
        if not surviving:
            return {}
        top = max(weight for _, weight in surviving)
        masses = [(value, math.exp(weight - top)) for value, weight in surviving]
        total = math.fsum(weight for _, weight in masses)
        return {value: weight / total for value, weight in sorted(masses, key=lambda item: -item[1])}

    def chance(self, name: str, value: Hashable) -> float:
        return self.spread(name).get(value, 0.0)

    def chance_of(self, values: Mapping[str, Hashable]) -> float:
        """How likely it is now that the named unknowns have the given values together."""
        if values.keys() - self.unknowns.keys():
            raise KeyError("the values belong to a different possibility space")
        if any(value not in self.unknowns[name] for name, value in values.items()):
            return 0.0
        within = {name: frozenset((value,)) for name, value in values.items()}
        membership = self._box_membership()
        hit = self._log_weight(within, membership)
        if not math.isfinite(hit):
            return 0.0
        everything = self._log_weight({}, membership)
        return math.exp(min(0.0, hit - everything))

    def most_likely(self, name: str) -> Any:
        spread = self.spread(name)
        return next(iter(spread)) if spread else None

    def off_by_at_most(self) -> float:
        """No error comes from setting ways aside. Reported shares still use floating point."""
        return 0.0

    def exact(self) -> bool:
        return True

    def could_be(self, name: str) -> set:
        """Every value ``name`` could still be."""
        return {value for value in self.unknowns[name] if self._count({name: frozenset((value,))})}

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
