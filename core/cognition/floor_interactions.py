"""Exact additive interaction and removal effects over Boolean components."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from core.cognition.floor_polynomial import polynomial_floor_form
from core.cognition.floor_problem import _MAX_BITS
from core.cognition.the_floor_she_stands_on import OutOfFuel, _Meter

if TYPE_CHECKING:
    from core.cognition.floor_problem import FloorInteractionsProblem, FloorProblemRequest, _Compiler


def check_interactions(
    request: FloorProblemRequest, problem: FloorInteractionsProblem, compiler: _Compiler,
) -> dict[str, Any]:
    """Check a proposed additive partition and quantify measured-subset removal."""
    names = tuple(problem.variables)
    name_set = set(names)
    removed = set(problem.removed)
    if len(name_set) != len(names) or removed - name_set:
        raise ValueError("interventions require distinct declared components")
    assignment: dict[str, int] = {}
    if problem.partition is not None:
        assignment = {name: group for group, members in enumerate(problem.partition) for name in members}
        if assignment.keys() != name_set or sum(map(len, problem.partition)) != len(names):
            raise ValueError("the proposed partition must assign each component once")

    program = compiler.program(problem.polynomial, names)
    meter = _Meter(request.fuel, integer_bits=_MAX_BITS)
    try:
        form = polynomial_floor_form(program.code, (None,) * len(names), meter=meter, boolean=True)
        if form is None or len(form) > request.space:
            return {"status": "unresolved", "reason": "the Boolean interaction form could not be represented",
                    "work": meter.used}
        meter.step((1 + len(names)) * len(form))
    except OutOfFuel as exc:
        return {"status": "unresolved", "reason": str(exc), "work": meter.used}
    interactions = {
        tuple(name for name, power in zip(names, reversed(powers), strict=True) if power): coefficient
        for powers, coefficient in form.items()
    }
    linked: dict[str, set[str]] = {}
    crossing = None
    baseline = interactions.pop((), 0)
    total = remaining = baseline
    for support, coefficient in interactions.items():
        first, *rest = support
        linked.setdefault(first, set()).update(rest)
        for other in rest:
            linked.setdefault(other, set()).add(first)
        total += coefficient
        if removed.isdisjoint(support):
            remaining += coefficient
        if crossing is None and assignment and len({assignment[name] for name in support}) > 1:
            crossing = {"components": list(support), "coefficient": str(coefficient)}
    active = set(linked)
    components = []
    while active:
        name = min(active)
        pending = [name]
        active.remove(name)
        for member in pending:
            added = linked[member] & active
            active.difference_update(added)
            pending.extend(added)
        components.append(sorted(pending))
    answer = {
        "status": "proved", "work": meter.used, "configurations": str(1 << len(names)),
        "baseline": str(baseline), "full_value": str(total), "after_removal": str(remaining),
        "removal_effect": str(total - remaining), "independent_components": components,
        "irrelevant_components": sorted(name_set - linked.keys()),
        "terms": [{"components": list(support), "coefficient": str(coefficient)}
                  for support, coefficient in sorted(interactions.items())],
    }
    if problem.partition is not None:
        answer["partition_preserves_additive_output"] = crossing is None
        if crossing is not None:
            answer["crossing_interaction"] = crossing
    size = 0
    for part in json.JSONEncoder(separators=(",", ":")).iterencode(answer):
        size += len(part)
        if size > 96_000:
            return {"status": "unresolved", "reason": "the interactions exceeded the receipt size budget",
                    "work": meter.used}
    return answer
