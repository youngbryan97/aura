"""Exact affine images over retained integer supports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from types import MappingProxyType

from core.cognition.integer_possibilities import (
    IntegerAffineCoordinate, IntegerChoices, IntegerPossibilities, IntegerProgressions, affine_congruence, choices_size,
)


class AffineProofLimit(RuntimeError):
    """The image or its conditioning could not be established within the proof fragment."""


@dataclass(slots=True)
class AffineWork:
    remaining: int
    max_bits: int
    spent: int = 0

    def charge(self, amount: int) -> None:
        if amount > self.remaining:
            raise AffineProofLimit("coupled affine proof exceeded the computation budget")
        self.remaining -= amount
        self.spent += amount

    def check(self, *values: int) -> None:
        if any(value.bit_length() > self.max_bits for value in values):
            raise AffineProofLimit("coupled affine proof exceeded the integer budget")


def _reduced_rows(
    rows: Sequence[Sequence[int]], columns: int, work: AffineWork,
) -> tuple[list[list[Fraction]], tuple[int, ...]]:
    """Reduce an exact matrix while charging for row operations."""
    result = [[Fraction(value) for value in row] for row in rows]
    width = len(result[0]) if result else columns
    pivots = []
    for column in range(columns):
        at = len(pivots)
        work.charge(len(result))
        pivot = next((index for index in range(at, len(result)) if result[index][column]), None)
        if pivot is None:
            continue
        work.charge(width)
        divisor = result[pivot][column]
        result[at], result[pivot] = result[pivot], result[at]
        result[at] = [value / divisor for value in result[at]]
        for value in result[at]:
            work.check(value.numerator, value.denominator)
        for index, row in enumerate(result):
            if index == at or not row[column]:
                continue
            work.charge(width)
            factor = row[column]
            result[index] = [left - factor * right for left, right in zip(row, result[at], strict=True)]
            for value in result[index]:
                work.check(value.numerator, value.denominator)
        pivots.append(column)
    return result, tuple(pivots)


def _bounds(axis: IntegerChoices) -> tuple[int, int]:
    if isinstance(axis, IntegerProgressions):
        return axis.pieces[0][0], axis.pieces[-1][-1]
    if isinstance(axis, range):
        return axis[0], axis[-1]
    return min(axis), max(axis)


@dataclass(frozen=True, slots=True)
class AffineExpression:
    terms: tuple[tuple[str, int], ...]
    offset: int

    def bounds(self, domains: Mapping[str, IntegerChoices], work: AffineWork) -> tuple[int, int]:
        low = high = self.offset
        for name, coefficient in self.terms:
            axis = domains[name]
            work.charge(len(axis) if isinstance(axis, frozenset) else 1)
            first, last = _bounds(axis)
            a, b = first * coefficient, last * coefficient
            work.check(a, b)
            low += min(a, b)
            high += max(a, b)
            work.check(low, high)
        return low, high


@dataclass(frozen=True, slots=True)
class _RationalCoordinate:
    source: str
    scale: Fraction
    offset: Fraction

    def integer_residue(self, axis: IntegerAffineCoordinate, work: AffineWork) -> tuple[int, int] | None:
        scale = self.scale * axis.scale
        offset = self.scale * axis.offset + self.offset
        unit = lcm(scale.denominator, offset.denominator)
        factor = scale.numerator * (unit // scale.denominator)
        target = -offset.numerator * (unit // offset.denominator)
        work.charge(1)
        work.check(unit, factor, target)
        return affine_congruence(factor, target, unit)


@dataclass(frozen=True, slots=True)
class LinearIntegerFrame:
    """A visible coordinate system over an injective image of a factored support."""

    worlds: IntegerPossibilities
    coordinates: Mapping[str, AffineExpression]

    @classmethod
    def from_worlds(cls, worlds: IntegerPossibilities) -> LinearIntegerFrame:
        return cls(worlds, MappingProxyType({
            name: AffineExpression(((name, 1),), 0) for name in worlds.unknowns
        }))

    def advance(self, changes: Mapping[str, AffineExpression], work: AffineWork) -> LinearIntegerFrame:
        fixed = {name: next(iter(axis)) for name, axis in self.worlds.unknowns.items() if choices_size(axis) == 1}
        composed = {}
        used = set()
        for name in self.coordinates:
            change = changes.get(name)
            if change is None:
                change = AffineExpression(((name, 1),), 0)
            work.charge(1 + len(change.terms))
            work.check(change.offset)
            terms: dict[str, int] = {}
            offset = change.offset
            for source, scale in change.terms:
                prior = self.coordinates[source]
                work.charge(1 + len(prior.terms))
                offset += scale * prior.offset
                work.check(offset)
                for axis, weight in prior.terms:
                    if axis in fixed:
                        offset += scale * weight * fixed[axis]
                        work.check(offset)
                    else:
                        terms[axis] = terms.get(axis, 0) + scale * weight
                        work.check(terms[axis])
            expression = AffineExpression(tuple(sorted((key, value) for key, value in terms.items() if value)), offset)
            expression.bounds(self.worlds.unknowns, work)
            used.update(key for key, _ in expression.terms)
            composed[name] = expression

        axes = sorted(used)
        matrix = [dict(expression.terms) for expression in composed.values()]
        work.charge(len(axes) * len(matrix))
        _, pivots = _reduced_rows([[row.get(axis, 0) for axis in axes] for row in matrix], len(axes), work)
        if len(pivots) != len(axes):
            raise AffineProofLimit("the coupled image has a kernel and its distinct states have not been counted")
        worlds = self.worlds
        if used != worlds.unknowns.keys():
            projection = worlds.project(used, max_work=work.remaining)
            work.charge(projection.work)
            if projection.worlds is None:
                raise AffineProofLimit(projection.reason)
            worlds = projection.worlds
        return LinearIntegerFrame(worlds, MappingProxyType(composed))

    def conditioned(self, observed: Mapping[str, int], work: AffineWork) -> LinearIntegerFrame | None:
        """Intersect with measured coordinates without enumerating the compatible states."""
        if not observed:
            return self
        axes = sorted(self.worlds.unknowns)
        equations = []
        for name, value in observed.items():
            expression = self.coordinates[name]
            low, high = expression.bounds(self.worlds.unknowns, work)
            if value < low or value > high:
                return None
            terms = dict(expression.terms)
            target = value - expression.offset
            work.check(target)
            work.charge(len(axes) + 1)
            equations.append([*(terms.get(axis, 0) for axis in axes), target])
        rows, pivots = _reduced_rows(equations, len(axes), work)
        if any(row[-1] for row in rows[len(pivots):]):
            return None
        bindings = {}
        dependent = {}
        free = tuple(index for index in range(len(axes)) if index not in pivots)
        unsupported = False
        for row, pivot in zip(rows[:len(pivots)], pivots, strict=True):
            work.charge(len(axes) + 1)
            dependencies = [(axes[index], -row[index]) for index in free if row[index]]
            if len(dependencies) > 1:
                unsupported = True
                continue
            value = row[-1]
            name = axes[pivot]
            if dependencies:
                source, scale = dependencies[0]
                dependent[name] = _RationalCoordinate(source, scale, value)
                continue
            if value.denominator != 1 or value.numerator not in self.worlds.unknowns[name]:
                return None
            bindings[name] = value.numerator
        if unsupported:
            raise AffineProofLimit("the observation retains coupled free inputs whose support has not been counted")
        if not dependent:
            worlds, spent = self.worlds.conditioned_within(bindings, max_work=work.remaining)
            work.charge(spent)
            if worlds is None:
                raise AffineProofLimit("measured bindings exceeded the computation budget")
            return LinearIntegerFrame(worlds, self.coordinates)

        parameters = {axes[index]: IntegerAffineCoordinate(axes[index], 1, 0) for index in free}
        for coordinate in dependent.values():
            axis = parameters[coordinate.source]
            congruence = coordinate.integer_residue(axis, work)
            if congruence is None:
                return None
            residue, period = congruence
            scale, offset = axis.scale * period, axis.scale * residue + axis.offset
            work.check(scale, offset)
            parameters[coordinate.source] = IntegerAffineCoordinate(coordinate.source, scale, offset)

        lifted = {**parameters, **{name: IntegerAffineCoordinate(None, 0, value) for name, value in bindings.items()}}
        for name, coordinate in dependent.items():
            work.charge(1)
            axis = parameters[coordinate.source]
            scale, offset = coordinate.scale * axis.scale, coordinate.scale * axis.offset + coordinate.offset
            if scale.denominator != 1 or offset.denominator != 1:
                raise AffineProofLimit("the integer lattice could not be established")
            work.check(scale.numerator, offset.numerator)
            lifted[name] = IntegerAffineCoordinate(coordinate.source, scale.numerator, offset.numerator)

        support = self.worlds.pullback_affine(lifted, max_work=work.remaining)
        work.charge(support.work)
        worlds = support.worlds
        if worlds is None:
            raise AffineProofLimit(support.reason)
        if not worlds.term_count:
            return None
        coordinates = {}
        for name, coordinate in self.coordinates.items():
            terms: dict[str, int] = {}
            offset = coordinate.offset
            for axis, coefficient in coordinate.terms:
                work.charge(1)
                lift = lifted[axis]
                offset += coefficient * lift.offset
                work.check(offset)
                if lift.source is not None:
                    terms[lift.source] = terms.get(lift.source, 0) + coefficient * lift.scale
                    work.check(terms[lift.source])
            expression = AffineExpression(tuple(sorted((axis, weight) for axis, weight in terms.items() if weight)), offset)
            expression.bounds(worlds.unknowns, work)
            coordinates[name] = expression
        return LinearIntegerFrame(worlds, MappingProxyType(coordinates))
