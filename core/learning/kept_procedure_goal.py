"""Plan a pure computation from named inputs and previously checked rules."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.cognition.cognitive_event import EventGraph
from core.cognition.procedure import (
    Backend,
    Effect,
    Precondition,
    Procedure,
    ProcedureRegistry,
    Reversibility,
    Signature,
)
from core.cognition.procedure_execution import BackendResult
from core.cognition.procedure_planning import (
    ProcedurePlan,
    execute_procedure_plan,
    plan_procedure_candidates,
)
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.learning.observed_procedure import (
    MAX_SOURCE_BYTES,
    _check,
    _restore,
    read_application_inputs,
)
from core.learning.procedure_induction import Program
from core.learning.prose_observations import valid_label
from core.learning.semantic_program_ir import semantic_value_to_json
from core.runtime.chat_delivery_journal import canonical_request_hash

MAX_GOAL_RECIPES = 24


def _kind(value: Any) -> str:
    if type(value) is int:
        return "integer"
    if isinstance(value, tuple) and all(type(item) is int for item in value):
        return "integer_sequence"
    raise ValueError("This planner needs whole numbers and lists of whole numbers.")


def _dependency_recipes(
    artifacts: tuple[dict[str, Any], ...], initial: set[str], target: str,
) -> dict[str, dict[str, Any]]:
    """Find ancestors of the requested result before replaying any artifact."""
    writers: dict[str, list[dict[str, Any]]] = {}
    for artifact in artifacts:
        examples = artifact.get("examples")
        if isinstance(examples, dict) and valid_label(examples.get("outcome")):
            writers.setdefault(examples["outcome"], []).append(artifact)
    needed = [target]
    visited = set(initial)
    selected = {}
    while needed:
        result = needed.pop()
        if result in visited:
            continue
        visited.add(result)
        for artifact in writers.get(result, ()):
            reference, examples = artifact.get("receipt_sha256"), artifact["examples"]
            fields = examples.get("fields")
            if (not isinstance(reference, str) or not isinstance(fields, list)
                    or not all(map(valid_label, fields))):
                raise ValueError("A kept prerequisite could not be read.")
            if reference in selected and selected[reference] != artifact:
                raise ValueError("Conflicting records identify the same rule.")
            selected[reference] = artifact
            needed.extend(fields)
            if len(selected) > MAX_GOAL_RECIPES:
                raise ValueError("Too many retained rules reach this result to check them in one turn.")
    return selected


def _register_recipe(
    registry: ProcedureRegistry, artifact: dict[str, Any],
) -> tuple[Procedure, Program]:
    reference, examples = artifact["receipt_sha256"], artifact["examples"]
    program, rows = _restore(artifact)
    first = rows[0]
    signature = Signature(
        preconditions=tuple(Precondition(name, _kind(value))
                            for name, value in zip(examples["fields"], first.inputs, strict=True)),
        effects=(Effect(examples["outcome"], _kind(first.output)),),
    )
    procedure = registry.intern(reference, reference, f"Compute {examples['outcome']}", Backend.FLOOR,
                                signature, program=reference, reversibility=Reversibility.REVERSIBLE)
    return procedure, program


def _uses_supplied_inputs(plan: ProcedurePlan, registry: ProcedureRegistry, initial: set[str]) -> bool:
    read = set()
    written = set(initial)
    for procedure_id in plan.procedure_ids:
        step = registry.get(procedure_id)
        if step is None:
            return False
        read.update(requirement.key for requirement in step.signature.preconditions)
        for effect in step.signature.effects:
            if effect.key in written:
                return False
            written.add(effect.key)
    return initial <= read


def _reachable(initial: Mapping[str, Any], procedures: tuple[Procedure, ...]) -> tuple[str, ...]:
    """Remove candidates without a typed path from the caller's observations."""
    available = {(name, _kind(value)) for name, value in initial.items()}
    reachable = set()
    while True:
        before = len(available)
        for procedure in procedures:
            effect, = procedure.signature.effects
            if effect.key in initial or any((item.key, item.kind) not in available
                                            for item in procedure.signature.preconditions):
                continue
            reachable.add(procedure.procedure_id)
            available.add((effect.key, effect.kind))
        if len(available) == before:
            return tuple(sorted(reachable))


def compute_kept_goal(
    condition: str, target: str, artifacts: tuple[dict[str, Any], ...], source: str,
) -> tuple[str, str, dict[str, Any]]:
    """Use the normal planner and Floor executor on a local, reversible rule graph."""
    if not valid_label(target) or len(condition) > MAX_SOURCE_BYTES:
        return "missing", "", {}
    try:
        initial = read_application_inputs(condition)
        for value in initial.values():
            _kind(value)
    except ValueError:
        return "missing", "", {}
    if target in initial:
        return "missing", "", {}
    try:
        recipes = _dependency_recipes(artifacts, set(initial), target)
        if not recipes:
            return "missing", "", {}
        registry = ProcedureRegistry()
        programs: dict[str, Program] = {}
        procedures = []
        for reference, recipe in sorted(recipes.items()):
            procedure, programs[reference] = _register_recipe(registry, recipe)
            procedures.append(procedure)
        eligible = _reachable(initial, tuple(procedures))
        goals = {effect.kind for procedure in procedures if procedure.procedure_id in eligible
                 for effect in procedure.signature.effects if effect.key == target}
        if not goals:
            return "missing", "", {}

        source_sha = canonical_request_hash({"condition": condition, "target": target, "source": source})
        roots = {key: frozenset({"owner-measurement:" + source_sha}) for key in initial}

        def floor_step(procedure: Procedure, state: Mapping[str, Any], context: Mapping[str, Any]) -> BackendResult:
            reference = procedure.program
            record = recipes[reference]
            inputs = tuple(state[field] for field in record["examples"]["fields"])
            value, evidence = _check(programs[reference], inputs, source_sha)
            name = record["examples"]["outcome"]
            return BackendResult({name: value}, {
                "rule_receipt": reference, "outcome": name, "value": semantic_value_to_json(value),
                "floor_receipt": evidence,
            })

        backends = {Backend.FLOOR: floor_step}
        paths: dict[frozenset[str], ProcedurePlan] = {}
        for kind in sorted(goals):
            found = plan_procedure_candidates(
                registry, initial, (Precondition(target, kind),), backends=backends,
                eligible=eligible, state_sources=roots, require_owned_inputs=True, max_steps=len(eligible) + 1,
                max_expansions=256, max_plans=32,
            )
            if not found.complete:
                return "open", "The retained dependencies exceeded the planning budget.", {}
            for plan in found.plans:
                if _uses_supplied_inputs(plan, registry, set(initial)):
                    paths.setdefault(frozenset(plan.procedure_ids), plan)
        if not paths:
            return "missing", "", {}
        if len(paths) != 1:
            return "open", "Several combinations of kept rules can reach this result from these inputs.", {}

        plan, = paths.values()
        outcome = execute_procedure_plan(
            registry, plan, initial, backends=backends, state_sources=roots,
            require_owned_inputs=True, closed_types=True, event_graph=EventGraph(),
        )
        executed = outcome.execution
        if not outcome.completed or executed is None:
            return "open", "A step in the proposed calculation did not pass its check.", {}
        proof = {
            "schema": "aura.kept_procedure_goal.v1", "source_sha256": source_sha, "outcome": target,
            "result": semantic_value_to_json(executed.resulting_state[target]),
            "steps": [step.evidence for step in executed.steps],
        }
        return "checked", "", {**proof, "receipt_sha256": canonical_request_hash(proof)}
    except (ValueError, TypeError, KeyError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return "open", (str(exc) or type(exc).__name__)[:240], {}
