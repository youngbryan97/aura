"""Plan a pure computation from named inputs and previously checked rules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import product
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
    _same_constant,
)
from core.cognition.procedure_execution import BackendResult
from core.cognition.procedure_planning import (
    ProcedurePlan,
    execute_procedure_plan,
    plan_procedure,
    plan_procedure_candidates,
)
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.learning.labelled_sequences import LabelledApplication, result_kind
from core.learning.observed_procedure import (
    MAX_SOURCE_BYTES,
    _check,
    _restore,
    check_labelled_program,
    read_application_inputs,
)
from core.learning.procedure_induction import Program
from core.learning.prose_observations import valid_label
from core.learning.semantic_program_ir import semantic_value_to_json
from core.runtime.chat_delivery_journal import canonical_request_hash

MAX_GOAL_RECIPES = 24
MAX_GOAL_RESULTS = 4
MAX_GOAL_EXPANSIONS = 256


@dataclass(frozen=True, slots=True)
class _RuleReplay:
    artifact: dict[str, Any]
    program: Program
    output_type: type
    named_objects: bool


def _kind(value: Any, *, named_objects: bool = False) -> str:
    if type(value) is int:
        return "integer"
    if named_objects and isinstance(value, tuple) and all(type(item) is str for item in value):
        return "string_sequence"
    if isinstance(value, tuple) and all(type(item) is int for item in value):
        return "integer_sequence"
    raise ValueError("Each input needs a whole number or a list of whole numbers or object names.")


def _dependency_recipes(
    artifacts: tuple[dict[str, Any], ...], initial: set[str], targets: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Find ancestors of the requested result before replaying any artifact."""
    writers: dict[str, list[dict[str, Any]]] = {}
    for artifact in artifacts:
        examples = artifact.get("examples")
        if isinstance(examples, dict) and valid_label(examples.get("outcome")):
            writers.setdefault(examples["outcome"], []).append(artifact)
    needed = list(targets)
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
) -> tuple[Procedure, ...]:
    reference, examples = artifact["receipt_sha256"], artifact["examples"]
    program, rows = _restore(artifact)
    first = rows[0]
    ordered = tuple(zip(examples["fields"], first.inputs, strict=True))
    variants = [(False, tuple(_kind(value) for _, value in ordered), _kind(first.output))]
    if any(isinstance(value, tuple) for value in first.inputs):
        try:
            transported = result_kind(program, first.inputs)
        except ValueError:
            pass
        else:
            inputs = tuple("string_sequence" if isinstance(value, tuple) else "integer" for _, value in ordered)
            outputs = {"integer": "integer", "object": "string", "sequence": "string_sequence"}
            variants.append((True, inputs, outputs[transported]))
    procedures = []
    for names, kinds, result in variants:
        signature = Signature(
            preconditions=tuple(Precondition(key, kind) for (key, _), kind in zip(ordered, kinds, strict=True)),
            effects=(Effect(examples["outcome"], result),),
        )
        binding = canonical_request_hash({"rule": reference, "named_objects": names})
        procedures.append(registry.intern(binding, binding, f"Compute {examples['outcome']}", Backend.FLOOR,
                                         signature, program=_RuleReplay(artifact, program, type(first.output), names),
                                         reversibility=Reversibility.REVERSIBLE))
    return tuple(procedures)


def _floor_step(procedure: Procedure, state: Mapping[str, Any], source: str) -> BackendResult:
    replay = procedure.program
    record = replay.artifact
    inputs = tuple(state[field] for field in record["examples"]["fields"])
    checks = ()
    if replay.named_objects:
        alphabet = tuple(dict.fromkeys(name for value in inputs if isinstance(value, tuple) for name in value))
        _, value, checks = check_labelled_program(
            replay.program, LabelledApplication(record, inputs, alphabet), replay.output_type, source,
        )
        receipt = checks[0]
        rendered = list(value) if isinstance(value, tuple) else value
    else:
        value, receipt = _check(replay.program, inputs, source)
        rendered = semantic_value_to_json(value)
    outcome = record["examples"]["outcome"]
    return BackendResult({outcome: value}, {
        "rule_receipt": record["receipt_sha256"], "outcome": outcome, "value": rendered, "floor_receipt": receipt,
        **({"renaming_checks": checks} if checks else {}),
    })


def _unused_inputs(
    plan: ProcedurePlan, registry: ProcedureRegistry, initial: set[str],
) -> set[str] | None:
    read = set()
    written = set(initial)
    for procedure_id in plan.procedure_ids:
        step = registry.get(procedure_id)
        if step is None:
            return None
        read.update(requirement.key for requirement in step.signature.preconditions)
        for effect in step.signature.effects:
            if effect.key in written:
                return None
            written.add(effect.key)
    return initial - read


def _reachable(initial: Mapping[str, str], procedures: tuple[Procedure, ...]) -> tuple[str, ...]:
    """Remove candidates without a typed path from the caller's observations."""
    available = set(initial.items())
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


def _result_dependencies(plan: ProcedurePlan, registry: ProcedureRegistry, result: str) -> frozenset[str]:
    """Trace one result to the exact set of rules that can change its value."""
    needed = {result}
    dependencies = set()
    for identity in reversed(plan.procedure_ids):
        procedure = registry.get(identity)
        if procedure is None:
            raise ValueError("A planned rule is no longer available.")
        effect, = procedure.signature.effects
        if effect.key in needed:
            needed.remove(effect.key)
            needed.update(item.key for item in procedure.signature.preconditions)
            dependencies.add(identity)
    return frozenset(dependencies)


def _result_plan(plan: ProcedurePlan, result: str, dependencies: frozenset[str]) -> ProcedurePlan:
    selected = tuple(i for i, identity in enumerate(plan.procedure_ids) if identity in dependencies)
    return replace(
        plan,
        requirements=tuple(item for item in plan.requirements if item.key == result),
        procedure_ids=tuple(plan.procedure_ids[i] for i in selected),
        value_obligations=tuple((identity, need) for identity, need in plan.value_obligations if identity in dependencies),
        execution_bindings=(tuple(plan.execution_bindings[i] for i in selected)
                            if plan.execution_bindings is not None else None),
    )


def kept_goal_rule_receipts(proof: Mapping[str, Any]) -> tuple[str, ...]:
    """Include every rule whose checked result contributes to the answer."""
    used = dict.fromkeys(step["rule_receipt"] for step in proof["steps"])
    for paths in proof.get("agreeing_paths", {}).values():
        for path in paths:
            used.update(dict.fromkeys(step["rule_receipt"] for step in path))
    return tuple(used)


def compute_kept_goal(
    condition: str, target: str, artifacts: tuple[dict[str, Any], ...], source: str,
) -> tuple[str, str, dict[str, Any]]:
    """Compute one outcome with the original single-outcome receipt format."""
    return compute_kept_goals(condition, (target,), artifacts, source)


def compute_kept_goals(
    condition: str, targets: tuple[str, ...], artifacts: tuple[dict[str, Any], ...], source: str,
) -> tuple[str, str, dict[str, Any]]:
    """Plan the requested outcomes together and independently check each step."""
    if (not 1 <= len(targets) <= MAX_GOAL_RESULTS or not all(map(valid_label, targets))
            or len(set(targets)) != len(targets) or len(condition) > MAX_SOURCE_BYTES):
        return "missing", "", {}
    try:
        initial = read_application_inputs(condition)
        named_objects = any(isinstance(value, tuple) and any(type(item) is str for item in value)
                            for value in initial.values())
        types = {name: _kind(value, named_objects=named_objects) for name, value in initial.items()}
    except ValueError:
        return "missing", "", {}
    if set(targets) & initial.keys():
        return "missing", "", {}
    try:
        recipes = _dependency_recipes(artifacts, set(initial), targets)
        if not recipes:
            return "missing", "", {}
        registry = ProcedureRegistry()
        procedures = tuple(procedure for _, recipe in sorted(recipes.items())
                           for procedure in _register_recipe(registry, recipe))
        eligible = _reachable(types, procedures)
        kinds = {target: set() for target in targets}
        for procedure in procedures:
            effect, = procedure.signature.effects
            if effect.key in kinds and procedure.procedure_id in eligible:
                kinds[effect.key].add(effect.kind)
        goals = [tuple(Precondition(name, kind) for kind in sorted(options))
                 for name, options in kinds.items() if options]
        unresolved = [name for name, options in kinds.items() if not options]
        if not goals:
            return "missing", "", {}

        single = len(targets) == 1
        target_record = {"target": targets[0]} if single else {"targets": targets}
        source_sha = canonical_request_hash({"condition": condition, **target_record, "source": source})
        roots = {key: frozenset({"owner-measurement:" + source_sha}) for key in initial}

        def floor_step(procedure: Procedure, state: Mapping[str, Any], context: Mapping[str, Any]) -> BackendResult:
            return _floor_step(procedure, state, source_sha)

        backends = {Backend.FLOOR: floor_step}
        def replay(candidate: ProcedurePlan) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
            outcome = execute_procedure_plan(
                registry, candidate, initial, backends=backends, state_sources=roots,
                require_owned_inputs=True, closed_types=True, event_graph=EventGraph(),
            )
            if not outcome.completed or outcome.execution is None:
                return None
            steps = [step.evidence for step in outcome.execution.steps]
            return steps, {step["outcome"]: step["value"] for step in steps}

        paths: dict[frozenset[str], tuple[ProcedurePlan, set[str]]] = {}
        budget = MAX_GOAL_EXPANSIONS
        for requirements in product(*goals):
            if budget < 1:
                return "open", "The retained dependencies exceeded the planning budget.", {}
            found = plan_procedure_candidates(
                registry, initial, requirements, backends=backends,
                eligible=eligible, state_sources=roots, require_owned_inputs=True, max_steps=len(eligible) + 1,
                max_expansions=budget, max_plans=32,
            )
            budget -= found.expanded
            if not found.complete:
                return "open", "The retained dependencies exceeded the planning budget.", {}
            for plan in found.plans:
                unused = _unused_inputs(plan, registry, set(initial))
                if unused is not None and (not unused or unresolved):
                    paths.setdefault(frozenset(plan.procedure_ids), (plan, unused))
        if not paths:
            return "missing", "", {}

        plan, unused = next(iter(paths.values()))
        ambiguous = []
        agreed = {}
        agreeing_paths = {}
        agreed_inputs = set()
        if len(paths) > 1:
            settled = set()
            stable = []
            alternative_budget = MAX_GOAL_EXPANSIONS
            for need in plan.requirements:
                components = {
                    _result_dependencies(candidate, registry, need.key): candidate
                    for candidate, _ in paths.values()
                }
                if len(components) == 1:
                    settled.update(next(iter(components)))
                    stable.append(need)
                    continue
                evidence = []
                supplied = set()
                expected = None
                for dependencies, candidate in components.items():
                    fragment = _result_plan(candidate, need.key, dependencies)
                    alternative_budget -= len(fragment.procedure_ids)
                    unused_fragment = _unused_inputs(fragment, registry, set(initial))
                    if alternative_budget < 0 or unused_fragment is None:
                        break
                    try:
                        checked = replay(fragment)
                    except (ValueError, TypeError, KeyError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck):
                        checked = None
                    if checked is None or need.key not in checked[1]:
                        break
                    value = checked[1][need.key]
                    if evidence and not _same_constant(expected, value):
                        break
                    expected = value
                    evidence.append(checked[0])
                    supplied.update(initial.keys() - unused_fragment)
                else:
                    agreed[need.key] = expected
                    agreeing_paths[need.key] = evidence
                    agreed_inputs.update(supplied)
                    continue
                ambiguous.append(need.key)
            if not settled and not agreed:
                return "open", "Several combinations of kept rules can reach the requested results.", {}
            if settled:
                if budget < 1:
                    return "open", "The retained dependencies exceeded the planning budget.", {}
                plan = plan_procedure(
                    registry, initial, tuple(stable), backends=backends, eligible=settled,
                    state_sources=roots, require_owned_inputs=True, max_steps=len(settled), max_expansions=budget,
                )
                unused = _unused_inputs(plan, registry, set(initial))
                if not plan.found or unused is None:
                    return "open", "The independent results could not be checked within the planning budget.", {}
            else:
                plan, unused = None, set(initial)

        observed = replay(plan) if plan is not None else ([], {})
        if observed is None:
            return "open", "A step in the proposed calculation did not pass its check.", {}
        steps, by_name = observed
        by_name.update(agreed)
        unused.difference_update(agreed_inputs)
        if single:
            target, = targets
            proof = {"schema": "aura.kept_procedure_goal.v1", "outcome": target, "result": by_name[target]}
        else:
            proof = {
                "schema": "aura.kept_procedure_goals.v1",
                "results": {name: by_name[name] for name in targets if name not in unresolved + ambiguous},
                "unresolved": unresolved, "ambiguous": ambiguous, "unused_inputs": sorted(unused),
            }
        proof.update(source_sha256=source_sha, steps=steps)
        if agreeing_paths:
            proof["agreeing_paths"] = agreeing_paths
        return ("partial" if unresolved or ambiguous else "checked"), "", {
            **proof, "receipt_sha256": canonical_request_hash(proof),
        }
    except (ValueError, TypeError, KeyError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return "open", (str(exc) or type(exc).__name__)[:240], {}
