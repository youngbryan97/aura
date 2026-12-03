"""Bind a proposed operation and its arguments against declared requirements.

The caller supplies grounded candidates and linguistic evidence. The shared
solver binds each admissible operation under its own argument contract. The
comparison retains the best alternative across operations and within the
same operation. This offline seam grants no dispatch authority.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from core.learning.semantic_argument_optimization import ArgumentOptimizationIncompleteError
from core.learning.semantic_context_binding import (
    BindingContext,
    BindingRelation,
    BindingRole,
    GroundedBinding,
    SourceKey,
    bind_context_roles,
    candidate_cost,
)


@dataclass(frozen=True, slots=True)
class OptionArguments:
    required: frozenset[str] = frozenset()
    inactive: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        required, inactive = frozenset(self.required), frozenset(self.inactive)
        if required & inactive:
            raise ValueError("an option cannot require and deactivate the same argument")
        object.__setattr__(self, "required", required)
        object.__setattr__(self, "inactive", inactive)


@dataclass(frozen=True, slots=True)
class ArgumentInterpretation:
    binding: GroundedBinding
    inactive_roles: frozenset[str] = frozenset()


type BoundRoles = tuple[tuple[str, SourceKey | None], ...]


def bind_argument_options(
    context: BindingContext,
    selector: BindingRole,
    arguments: Sequence[BindingRole],
    contracts: Mapping[SourceKey, OptionArguments],
    *,
    costs: Mapping[tuple[str, SourceKey], float],
    relations: Sequence[BindingRelation] = (),
    required_by_request: frozenset[str] = frozenset(),
    accepts: Callable[[BoundRoles], bool] | None = None,
    minimum_margin: float = 0.0,
    time_limit_s: float = 5.0,
) -> ArgumentInterpretation:
    """Compare every evidenced option over one shared time budget."""
    if (not math.isfinite(time_limit_s) or time_limit_s <= 0
            or not math.isfinite(minimum_margin) or minimum_margin < 0
            or (accepts is not None and not callable(accepts))):
        raise ValueError("invalid binding options budget, margin or acceptance check")
    argument_names = {role.identity for role in arguments}
    if selector.identity in argument_names or len(argument_names) != len(arguments):
        raise ValueError("operation and argument roles must be distinct")
    if required_by_request - argument_names:
        raise ValueError("the request requires an unknown argument role")
    sources = {item.key: item for item in context.referents}
    if (contracts.keys() - sources.keys()
            or any((option.required | option.inactive) - argument_names for option in contracts.values())):
        raise ValueError("option contract references an unknown operation or argument")

    deadline = time.monotonic() + time_limit_s
    solutions: list[tuple[GroundedBinding, OptionArguments]] = []
    considered = False
    for option_key, option in contracts.items():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ArgumentOptimizationIncompleteError("operation_binding_budget_exhausted")
        choice_cost = candidate_cost(
            context, selector, sources[option_key], observed_cost=costs.get((selector.identity, option_key)),
        )
        if choice_cost is None:
            continue
        considered = True
        if option.inactive & required_by_request:
            continue
        operation = replace(selector, referents=(option_key,), embedding=(), unbound_cost=None)
        conditioned = [operation]
        for role in arguments:
            if role.identity in option.inactive:
                role = replace(role, referents=(), unbound_cost=0.0)
            elif role.identity in option.required or role.identity in required_by_request:
                role = replace(role, unbound_cost=None)
            conditioned.append(role)
        found = bind_context_roles(
            context, conditioned, costs={**costs, (selector.identity, option_key): choice_cost},
            relations=relations, time_limit_s=remaining, assignment_filter=accepts,
        )
        if time.monotonic() > deadline:
            raise ArgumentOptimizationIncompleteError("operation_binding_budget_exhausted")
        if found.energy is not None:
            solutions.append((found, option))

    if not solutions:
        status = "infeasible" if considered else "unsupported"
        return ArgumentInterpretation(GroundedBinding((), None, (), None, status, ()))

    solutions.sort(key=lambda row: row[0].energy)
    best, option = solutions[0]
    rival, gap = best.alternatives, best.margin
    if len(solutions) > 1:
        across = solutions[1][0]
        across_gap = across.energy - best.energy
        if gap is None or across_gap < gap:
            rival, gap = across.bindings, across_gap

    tolerance = 1e-7 * (1.0 + abs(best.energy))
    if best.status == "ambiguous" or (gap is not None and gap <= minimum_margin + tolerance):
        status = "ambiguous"
    elif any(source is None and role not in option.inactive for role, source in best.bindings):
        status = "partial"
    else:
        status = "bound"
    return ArgumentInterpretation(replace(best, alternatives=rival, margin=gap, status=status), option.inactive)
