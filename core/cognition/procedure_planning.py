"""Plan from typed task requirements over the existing procedure registry.

Requirements carry grounded state keys, not prose similarities. Callers that
need a particular computation also restrict eligible procedure identities.
Planning never invokes a backend or treats a signature as an observed value.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from typing import TYPE_CHECKING, Any, Literal

from core.cognition.procedure import (
    Backend,
    Effect,
    Precondition,
    Procedure,
    ProcedureInventoryStatus,
    ProcedureRegistry,
    _effect_may_meet,
    compose,
    contradictory_preconditions,
    validate_structural_declaration,
)
from core.cognition.procedure_execution import (
    BackendExecutor,
    BackendResult,
    ProcedureExecution,
    _executable_procedure_ids,
    _known_non_model_roots,
    execute_procedure,
)
from core.verify.invariants import invariant

if TYPE_CHECKING:
    from core.cognition.cognitive_event import EventGraph


@dataclass(frozen=True, slots=True)
class ProcedurePlan:
    """A dependency proposal; success requires subsequent observed execution."""

    requirements: tuple[Precondition, ...]
    procedure_ids: tuple[str, ...]
    found: bool
    expanded: int
    reason: str
    value_obligations: tuple[tuple[str, Precondition], ...] = ()
    execution_bindings: tuple[tuple, ...] | None = None
    frontier: tuple[ProcedureFrontier, ...] = ()
    frontier_truncated: bool = False
    require_owned_inputs: bool = False
    common_missing_providers: tuple[Precondition, ...] | None = None
    inventory_status: ProcedureInventoryStatus | None = None
    conflicting_requirements: tuple[Precondition, ...] = ()

    def requirements_without_provider(self) -> tuple[Precondition, ...]:
        """Read unsupported observables from the retained planning frontier."""
        return _without_provider(self.frontier)

    def shared_provider_gaps(self) -> tuple[Precondition, ...] | None:
        """Read missing producer declarations common to an exhausted search."""
        if self.found or self.reason == "contradictory_requirements":
            return ()
        return self.common_missing_providers

    def verify_bindings(self, registry: ProcedureRegistry) -> None:
        """Check that this plan still addresses the procedures it selected."""
        if self.execution_bindings is None:
            return
        current = tuple(registry.plan_binding(identity) for identity in self.procedure_ids)
        if None in current:
            raise ValueError("planned procedure is no longer available")
        if current != self.execution_bindings:
            raise ValueError("planned procedure contract changed")


@dataclass(frozen=True, slots=True)
class ProcedureGoalExecution:
    plan: ProcedurePlan
    execution: ProcedureExecution | None
    requirements_met: bool

    @property
    def completed(self) -> bool:
        return self.plan.found and self.requirements_met and (
            self.execution is None or self.execution.completed
        )


@dataclass(frozen=True, slots=True)
class ProcedurePlanSearch:
    """Plans found within the caller's dependency-search bounds."""

    requirements: tuple[Precondition, ...]
    plans: tuple[ProcedurePlan, ...]
    expanded: int
    complete: bool
    reason: str
    frontier: tuple[ProcedureFrontier, ...] = ()
    frontier_truncated: bool = False
    common_missing_providers: tuple[Precondition, ...] | None = None
    inventory_status: ProcedureInventoryStatus | None = None
    conflicting_requirements: tuple[Precondition, ...] = ()

    def missing_observations(self) -> tuple[Precondition, ...]:
        """Expose inputs that still need an observation from an admitted source."""
        return tuple(item for _, item in _canonical([
            need.requirement for path in self.frontier for need in path.obstructions
            if need.state in {"unobserved", "unowned"}
        ]))

    def requirements_without_provider(self) -> tuple[Precondition, ...]:
        """Report task observables with no declared producer in the admitted search.

        These can prompt a new observation or a capability investigation.
        Existing providers with unbound inputs remain visible on the frontier.
        """
        return _without_provider(self.frontier)

    def shared_provider_gaps(self) -> tuple[Precondition, ...] | None:
        """Read common gaps, with None for an incomplete dependency search."""
        if self.plans or self.reason == "contradictory_requirements":
            return ()
        return self.common_missing_providers


@dataclass(frozen=True, slots=True)
class ProcedureObstruction:
    requirement: Precondition
    state: Literal["unobserved", "unowned", "incompatible"]
    providers: tuple[str, ...] = ()
    unavailable_providers: tuple[str, ...] = ()
    excluded_providers: tuple[str, ...] = ()


type _FrontierReason = Literal["no_predecessor", "depth_limit", "expansion_limit", "circular_predecessor"]


@dataclass(frozen=True, slots=True)
class ProcedureFrontier:
    """A partial dependency path and the obligations still keeping it open."""

    procedure_ids: tuple[str, ...]
    execution_bindings: tuple[tuple, ...]
    obstructions: tuple[ProcedureObstruction, ...]
    value_obligations: tuple[tuple[str, Precondition], ...]
    reason: _FrontierReason


def _without_provider(frontier: Sequence[ProcedureFrontier]) -> tuple[Precondition, ...]:
    return tuple(item for _, item in _canonical([
        need.requirement for path in frontier for need in path.obstructions
        if not need.providers and not need.unavailable_providers
    ]))


def _requirement_key(requirement: Precondition) -> str:
    # Typed JSON constants cover the shared signature's persistent value space.
    return json.dumps(
        [requirement.key, requirement.kind, requirement.negated, _constant_identity(requirement.equals)],
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def _constant_identity(value: Any) -> Any:
    if value is None or type(value) in (str, bool, int, float):
        return (type(value).__name__, value)
    if type(value) in (list, tuple):
        return (type(value).__name__, [_constant_identity(item) for item in value])
    if type(value) is dict and all(type(key) is str for key in value):
        return ("dict", [(key, _constant_identity(value[key])) for key in sorted(value)])
    raise ValueError("procedure requirements need typed serializable constants")


def _canonical(requirements: Sequence[Precondition]) -> tuple[tuple[str, Precondition], ...]:
    return tuple(sorted({_requirement_key(item): item for item in requirements}.items()))


def _minimal_conflict(requirements: tuple[Precondition, ...]) -> tuple[Precondition, ...]:
    """Keep a conflicting set whose individual members are all necessary to the proof."""
    conflict = contradictory_preconditions(requirements)
    if not conflict:
        return ()
    for index in reversed(range(len(conflict))):
        reduced = (*conflict[:index], *conflict[index + 1:])
        if contradictory_preconditions(reduced):
            conflict = reduced
    return conflict


def _regress(
    requirements: Sequence[Precondition], procedure: Procedure,
) -> tuple[tuple[Precondition, ...], tuple[tuple[str, Precondition], ...]] | None:
    effects = {effect.key: effect for effect in procedure.signature.effects}
    remaining = []
    contributed = False
    obligations = []
    for requirement in requirements:
        effect = effects.get(requirement.key)
        if effect is None:
            remaining.append(requirement)
        elif not _effect_may_meet(effect, requirement):
            return None
        else:
            contributed = True
            if effect.requires_observation and requirement.equals is not None:
                obligations.append((procedure.procedure_id, requirement))
    before = (*remaining, *procedure.signature.preconditions)
    if not contributed or contradictory_preconditions(before):
        return None
    return before, tuple(obligations)


def _owned_sources(
    state_sources: Mapping[str, frozenset[str]] | None, require_owned_inputs: bool,
) -> Mapping[str, frozenset[str]] | None:
    if type(require_owned_inputs) is not bool:
        raise ValueError("owned input mode must be boolean")
    return (state_sources or {}) if require_owned_inputs else None


def _satisfies(
    requirement: Precondition,
    state: Mapping[str, Any],
    owned_sources: Mapping[str, frozenset[str]] | None,
) -> bool:
    return (
        (owned_sources is None or _known_non_model_roots(owned_sources.get(requirement.key)))
        and requirement.satisfied_by(state)
    )


def plan_procedure(
    registry: ProcedureRegistry,
    state: Mapping[str, Any],
    requirements: Sequence[Precondition],
    *,
    eligible: Collection[str] | None = None,
    backends: Mapping[Backend, BackendExecutor] | None = None,
    state_sources: Mapping[str, frozenset[str]] | None = None,
    require_owned_inputs: bool = False,
    max_steps: int,
    max_expansions: int,
) -> ProcedurePlan:
    """Backward dependency search, with explicit caller-owned work bounds.

    Shorter plans are considered first, then the registry's measured values.
    Only compatible declared effects advance search. Ownership applies to the
    initial goal and every required input. A computed value carries an
    equality obligation until execution observes it.
    No match is a statement about this finite search, not general inability.
    """

    search = _search_procedure_plans(registry, state, requirements, eligible=eligible, backends=backends,
        max_steps=max_steps, max_expansions=max_expansions, max_plans=1, distinct_paths=False,
        state_sources=state_sources, require_owned_inputs=require_owned_inputs)
    return search.plans[0] if search.plans else ProcedurePlan(
        search.requirements, (), False, search.expanded, search.reason, frontier=search.frontier,
        frontier_truncated=search.frontier_truncated, require_owned_inputs=require_owned_inputs,
        common_missing_providers=search.common_missing_providers, inventory_status=search.inventory_status,
        conflicting_requirements=search.conflicting_requirements,
    )


def plan_procedure_candidates(
    registry: ProcedureRegistry,
    state: Mapping[str, Any],
    requirements: Sequence[Precondition],
    *,
    eligible: Collection[str] | None = None,
    backends: Mapping[Backend, BackendExecutor] | None = None,
    state_sources: Mapping[str, frozenset[str]] | None = None,
    require_owned_inputs: bool = False,
    max_steps: int,
    max_expansions: int,
    max_plans: int,
) -> ProcedurePlanSearch:
    """Retain distinct execution paths even when they share prerequisites.

    This enumerates dependency-directed proposals, not arbitrary programs or
    padding after an already satisfied goal. Hitting any supplied bound is
    reported separately from exhausting the dependency frontier.
    """
    return _search_procedure_plans(registry, state, requirements, eligible=eligible, backends=backends,
        max_steps=max_steps, max_expansions=max_expansions, max_plans=max_plans, distinct_paths=True,
        state_sources=state_sources, require_owned_inputs=require_owned_inputs)


def _minimum_producer_steps(providers: Sequence[frozenset[int]]) -> int:
    """A lower bound on steps needed to establish all unmet requirements.

    Each disjoint provider group requires a separate invocation. Within a
    group, one invocation can establish at most its maximum coverage. This
    relaxes prerequisites and execution outcomes, keeping the result a
    lower bound even when the true task needs more steps.
    """
    if not providers:
        return 1  # The caller already knows at least one requirement is unmet.
    parents = list(range(len(providers)))
    first_seen: dict[int, int] = {}
    coverage = Counter[int]()

    def component(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, options in enumerate(providers):
        for option in options:
            previous = first_seen.setdefault(option, index)
            parents[component(index)] = component(previous)
        coverage.update(options)
    obligations = Counter(component(index) for index in range(len(providers)))
    largest: dict[int, int] = {}
    for option, first in first_seen.items():
        group = component(first)
        largest[group] = max(largest.get(group, 0), coverage[option])
    return sum((required + largest[group] - 1) // largest[group] for group, required in obligations.items())


def _search_procedure_plans(
    registry: ProcedureRegistry,
    state: Mapping[str, Any],
    requirements: Sequence[Precondition],
    *,
    eligible: Collection[str] | None,
    backends: Mapping[Backend, BackendExecutor] | None,
    max_steps: int,
    max_expansions: int,
    max_plans: int,
    distinct_paths: bool,
    state_sources: Mapping[str, frozenset[str]] | None,
    require_owned_inputs: bool,
) -> ProcedurePlanSearch:
    owned_sources = _owned_sources(state_sources, require_owned_inputs)
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if type(max_expansions) is not int or max_expansions < 1:
        raise ValueError("max_expansions must be a positive integer")
    if type(max_plans) is not int or max_plans < 1:
        raise ValueError("max_plans must be a positive integer")
    requested = tuple(requirements)
    if not requested or any(not isinstance(item, Precondition) or not item.key for item in requested):
        raise ValueError("a task needs nonempty typed requirements")
    initial = _canonical(requested)
    conflict = _minimal_conflict(tuple(item for _, item in initial))
    if conflict:
        return ProcedurePlanSearch(
            requested, (), 0, True, "contradictory_requirements", conflicting_requirements=conflict,
        )
    if all(_satisfies(item, state, owned_sources) for item in requested):
        satisfied = ProcedurePlan(requested, (), True, 0, "already_satisfied",
                                  require_owned_inputs=require_owned_inputs)
        return ProcedurePlanSearch(requested, (satisfied,), 0, True, "already_satisfied")
    allowed = frozenset(eligible) if eligible is not None else None
    inventory_revision = registry.inventory_revision(refresh=allowed is None)
    reachable = (
        {p.procedure_id: p for p in registry.procedures()} if allowed is None
        else registry.execution_snapshot(allowed)
    )
    candidates = sorted(
        (p for p in reachable.values() if not p.retired and (allowed is None or p.procedure_id in allowed)),
        key=lambda p: (-p.value.net, p.procedure_id),
    )
    executable = (
        frozenset(p.procedure_id for p in candidates) if backends is None else
        _executable_procedure_ids(reachable, backends)
    )
    by_effect: dict[str, list[tuple[str, Effect]]] = {}
    ordered_candidates = {procedure.procedure_id: index for index, procedure in enumerate(candidates)}
    for procedure in candidates:
        for effect in procedure.signature.effects:
            by_effect.setdefault(effect.key, []).append((procedure.procedure_id, effect))
    provider_cache: dict[str, frozenset[int]] = {}
    initial_truth: dict[str, bool] = {}

    def satisfied(pair: tuple[str, Precondition]) -> bool:
        key, item = pair
        if key not in initial_truth:
            initial_truth[key] = _satisfies(item, state, owned_sources)
        return initial_truth[key]

    def providers_for(pair: tuple[str, Precondition]) -> frozenset[int]:
        key, item = pair
        if key not in provider_cache:
            provider_cache[key] = frozenset(
                ordered_candidates[identity] for identity, effect in by_effect.get(item.key, ())
                if identity in executable and _effect_may_meet(effect, item)
            )
        return provider_cache[key]

    def lower_bound(needed: tuple[tuple[str, Precondition], ...]) -> int:
        groups = [providers for pair in needed if not satisfied(pair) and (providers := providers_for(pair))]
        return _minimum_producer_steps(groups)

    sequence = count()
    initial_key = (tuple(key for key, _ in initial), ())
    ancestry = frozenset() if distinct_paths else frozenset({initial_key})
    frontier = [(0 if distinct_paths else lower_bound(initial), (), next(sequence), initial, (), (), ancestry)]
    seen = {(initial_key, ()) if distinct_paths else initial_key: (0, ())}
    plans = []
    blocked: list[ProcedureFrontier] = []
    truncated = False
    expanded = 0
    depth_limited = False
    excluded_by_effect: dict[str, list[tuple[str, Effect]]] = {}
    excluded_indexed = False
    common_gaps: dict[str, Precondition] | None = None
    stale_evidence = False

    def keep_blocked(
        needed: tuple[tuple[str, Precondition], ...], path: tuple[str, ...],
        observations: tuple[tuple[str, Precondition], ...], reason: _FrontierReason,
    ) -> None:
        nonlocal truncated, excluded_indexed, common_gaps, stale_evidence
        bindings = tuple(registry.plan_binding(identity) for identity in path)
        if None in bindings:
            truncated = True
            stale_evidence = True
            return
        if allowed is not None and not excluded_indexed:
            for procedure in registry.procedures():
                if procedure.retired or procedure.procedure_id in allowed:
                    continue
                for effect in procedure.signature.effects:
                    excluded_by_effect.setdefault(effect.key, []).append((procedure.procedure_id, effect))
            excluded_indexed = True
        missing = []
        for _, item in needed:
            if _satisfies(item, state, owned_sources):
                continue
            if item.key not in state:
                obstruction = "unobserved"
            elif owned_sources is not None and not _known_non_model_roots(owned_sources.get(item.key)):
                obstruction = "unowned"
            else:
                obstruction = "incompatible"
            providers = tuple(identity for identity, effect in by_effect.get(item.key, ()) if _effect_may_meet(effect, item))
            missing.append(ProcedureObstruction(
                item, obstruction,
                tuple(identity for identity in providers if identity in executable),
                tuple(identity for identity in providers if identity not in executable),
                tuple(sorted(identity for identity, effect in excluded_by_effect.get(item.key, ())
                             if _effect_may_meet(effect, item))),
            ))
        if missing:
            if len(blocked) < max_plans:
                blocked.append(ProcedureFrontier(path, bindings, tuple(missing), observations, reason))
            else:
                truncated = True
        # An observed seed could open a circular branch without the gaps of
        # other branches. Count it even when its detailed report is truncated.
        if reason in ("no_predecessor", "circular_predecessor") and common_gaps != {}:
            gaps = {_requirement_key(need.requirement): need.requirement for need in missing
                    if need.state == "unobserved" and not (
                        need.providers or need.unavailable_providers or need.excluded_providers
                    )}
            common_gaps = gaps if common_gaps is None else {key: gaps[key] for key in common_gaps if key in gaps}

    def result(complete: bool, reason: str) -> ProcedurePlanSearch:
        inventory = registry.inventory_status(inventory_revision)
        gap_summary = tuple(common_gaps[key] for key in sorted(common_gaps)) if common_gaps else ()
        return ProcedurePlanSearch(
            requested, tuple(plans), expanded, complete, reason, tuple(blocked), truncated,
            gap_summary if complete and not stale_evidence and inventory == "current" else None, inventory,
        )

    def search_key(
        needed: tuple[tuple[str, Precondition], ...], observations: tuple[tuple[str, Precondition], ...],
        path: tuple[str, ...],
    ) -> Hashable:
        key = (
            tuple(key for key, _ in needed),
            tuple((owner, _requirement_key(check)) for owner, check in observations),
        )
        return (key, path) if distinct_paths else key

    while frontier:
        _, ranks, _order, needed, suffix, obligations, ancestry = heappop(frontier)
        if seen[search_key(needed, obligations, suffix)] != (len(suffix), ranks):
            continue
        if len(suffix) >= max_steps:
            depth_limited = True
            keep_blocked(needed, suffix, obligations, "depth_limit")
            continue
        relevant = set().union(*(providers_for(pair) for pair in needed))
        has_predecessor = False
        for index in sorted(relevant):
            procedure = candidates[index]
            if expanded >= max_expansions:
                keep_blocked(needed, suffix, obligations, "expansion_limit")
                truncated = truncated or bool(frontier)
                return result(False, "expansion_limit")
            expanded += 1
            regressed = _regress(tuple(item for _, item in needed), procedure)
            if regressed is None:
                continue
            has_predecessor = True
            requirements_before, added_obligations = regressed
            canonical = _canonical(requirements_before)
            path = (procedure.procedure_id, *suffix)
            pending_observations = (*added_obligations, *obligations)
            if all(satisfied(pair) for pair in canonical):
                bindings = tuple(registry.plan_binding(identity) for identity in path)
                if None in bindings:
                    truncated = True
                    stale_evidence = True
                    continue
                plans.append(ProcedurePlan(
                    requested, path, True, expanded,
                    "value_observation_required" if pending_observations else "dependencies_satisfied",
                    pending_observations, bindings, require_owned_inputs=require_owned_inputs,
                ))
                if len(plans) >= max_plans:
                    return result(False, "plan_limit")
                continue
            key = search_key(canonical, pending_observations, path)
            if key in ancestry:
                # The shortest-plan search already prunes this repetition.
                # Keep the required seed and the contracts of the closed loop.
                keep_blocked(canonical, path, pending_observations, "circular_predecessor")
                continue
            order = len(path), (*ranks, index)
            prior = seen.get(key)
            if prior is not None and prior <= order:
                continue
            seen[key] = order
            # Multi-plan discovery keeps its breadth-first enumeration. The
            # ordinary shortest-plan query can skip permutations that are
            # provably unable to lead to a shorter plan.
            expected = len(path) + (0 if distinct_paths else lower_bound(canonical))
            next_ancestry = ancestry if distinct_paths else ancestry | {key}
            heappush(frontier, (expected, order[1], next(sequence), canonical, path,
                                pending_observations, next_ancestry))
        if not has_predecessor:
            keep_blocked(needed, suffix, obligations, "no_predecessor")
    return result(not depth_limited, "depth_limit" if depth_limited else "frontier_exhausted" if plans else "no_dependency_plan")


def _checkpoints(plan: ProcedurePlan, parts: Sequence[Procedure]) -> tuple[tuple[Precondition, ...], ...]:
    """Recover measured requirements for each occurrence of a procedure."""
    if len(parts) < 2:
        return ()
    required = plan.requirements
    checkpoints: list[tuple[Precondition, ...]] = []
    for procedure in reversed(parts):
        regressed = _regress(required, procedure)
        if regressed is None:
            raise ValueError("planned effects no longer meet their obligations")
        before, observations = regressed
        required = tuple(item for _, item in _canonical(before))
        checkpoints.append(tuple(item for _, item in observations))
    # The last step's accepted outputs already undergo the final goal check.
    checkpoints[0] = ()
    return tuple(reversed(checkpoints)) if any(checkpoints) else ()


def execute_procedure_plan(
    registry: ProcedureRegistry,
    plan: ProcedurePlan,
    state: Mapping[str, Any],
    *,
    backends: Mapping[Backend, BackendExecutor],
    context: Mapping[str, Any] | None = None,
    closed_types: bool = False,
    state_sources: Mapping[str, frozenset[str]] | None = None,
    context_sources: Mapping[str, frozenset[str]] | None = None,
    require_owned_inputs: bool = False,
    event_graph: EventGraph | None = None,
) -> ProcedureGoalExecution:
    """Run through the shared executor and check the task's actual final state.

    A met structural requirement is not independent semantic correctness and
    does not update the registry's learned success rate.
    """

    if type(closed_types) is not bool:
        raise ValueError("closed type mode must be boolean")
    if type(require_owned_inputs) is not bool:
        raise ValueError("owned input mode must be boolean")
    require_owned_inputs = require_owned_inputs or plan.require_owned_inputs
    if not plan.requirements:
        raise ValueError("a task needs nonempty typed requirements")

    def established(values: Mapping[str, Any], sources: Mapping[str, frozenset[str]] | None) -> bool:
        owned_sources = _owned_sources(sources, require_owned_inputs)
        return all(_satisfies(item, values, owned_sources) for item in plan.requirements)
    if closed_types:
        for item in plan.requirements:
            validate_structural_declaration(item.kind, item.equals)
    if not plan.found:
        return ProcedureGoalExecution(plan, None, False)
    if not plan.procedure_ids:
        return ProcedureGoalExecution(
            plan, None, established(state, state_sources),
        )
    plan.verify_bindings(registry)
    parts = [registry.get(identity) for identity in plan.procedure_ids]
    if any(part is None or part.retired for part in parts):
        raise ValueError("planned procedure is no longer available")
    checkpoints = _checkpoints(plan, parts)
    procedure = parts[0] if len(parts) == 1 else compose(registry, parts, intern=True)
    from core.cognition.cognitive_event import get_event_graph
    from core.cognition.procedure_trace import record_procedure_goal

    graph = get_event_graph() if event_graph is None else event_graph
    execution = execute_procedure(
        registry, procedure.procedure_id, state, backends=backends, context=context,
        closed_types=closed_types, state_sources=state_sources, context_sources=context_sources,
        step_postconditions=checkpoints,
        require_owned_inputs=require_owned_inputs,
        expected_bindings=tuple(zip(plan.procedure_ids, plan.execution_bindings, strict=True))
        if plan.execution_bindings is not None else (),
        event_graph=graph,
    )
    met = established(execution.resulting_state, execution.state_sources)
    record_procedure_goal(graph, execution, {item.key for item in plan.requirements}, met=met)
    return ProcedureGoalExecution(plan, execution, met)


@invariant(
    "procedure.task_goal_constrains_reuse", scope="procedure",
    owner="core/cognition/procedure_planning.py", observational=False,
)
def _goal_bound_reuse_holds() -> tuple:
    """A matching input cannot select an effect opposed to the task goal."""

    from core.cognition.procedure import Signature

    registry = ProcedureRegistry()
    registry.register("opposite", Backend.TOOL,
        Signature(effects=(Effect("enabled", "boolean", False),)))
    intended = registry.register("requested", Backend.TOOL,
        Signature(effects=(Effect("enabled", "boolean", True),)))
    plan = plan_procedure(registry, {}, (Precondition("enabled", "boolean", True),),
        max_steps=1, max_expansions=2)
    assert plan.found and plan.procedure_ids == (intended.procedure_id,)
    computed = registry.register("computed", Backend.TOOL,
        Signature(effects=(Effect("count", "integer"),)))
    proposed = plan_procedure(registry, {}, (Precondition("count", "integer", 5),),
        eligible=(computed.procedure_id,), max_steps=1, max_expansions=1)
    observed = execute_procedure_plan(registry, proposed, {}, backends={
        Backend.TOOL: lambda p, s, c: BackendResult({"count": 4}),
    })
    assert proposed.value_obligations and not observed.completed
    return ()
