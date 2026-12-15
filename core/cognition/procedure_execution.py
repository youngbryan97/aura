"""Execute common procedures through the existing tool-plan executor.

Backend callbacks retain their own authority checks. Supplying a callback is
not permission to bypass its gateway. Signatures describe required outputs;
only values returned by a backend enter the execution state.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from inspect import iscoroutinefunction
from types import MappingProxyType
from typing import Any
import time

from core.cognition.cognitive_event import EventGraph, get_event_graph
from core.cognition.procedure import (
    Backend,
    Precondition,
    Procedure,
    ProcedureRegistry,
    _kind_accepts_value,
    _same_constant,
    validate_structural_declaration,
)
from core.cognition.tool_plan import Execution, Executor, Op, Plan, PlanFailed, Step
from core.cognition.procedure_trace import ObservedProcedureInputs, ProcedureTrace
from core.runtime.evidence_ancestry import MODEL_ROOT, UNKNOWN_ROOT, note_evidence, observe_evidence
from core.verify.invariants import invariant


@dataclass(frozen=True, slots=True)
class BackendResult:
    """Explicit writes and backend evidence from one execution."""

    outputs: Mapping[str, Any]
    evidence: Any = None


BackendExecutor = Callable[[Procedure, Mapping[str, Any], Mapping[str, Any]], BackendResult]


@dataclass(frozen=True, slots=True)
class ProcedureStepResult:
    procedure_id: str
    backend: Backend
    output_keys: tuple[str, ...] = ()
    evidence: Any = None
    error: str = ""
    event_id: int = 0
    trace_errors: tuple[str, ...] = ()
    evidence_roots: frozenset[str] = frozenset()
    state_reads: tuple[str, ...] = ()
    context_reads: tuple[str, ...] = ()
    input_writers: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class ProcedureExecution:
    """Execution evidence, without inferring task correctness or rollback."""

    procedure_id: str
    resulting_state: dict[str, Any]
    steps: tuple[ProcedureStepResult, ...]
    execution: Execution
    closed_types_checked: bool = False
    state_sources: dict[str, frozenset[str]] | None = None

    @property
    def completed(self) -> bool:
        return not self.execution.failed

    @property
    def trace_complete(self) -> bool:
        return bool(self.steps) and all(step.event_id and not step.trace_errors for step in self.steps)


def _events(
    registry: ProcedureRegistry,
    procedure_id: str,
    backends: Mapping[Backend, BackendExecutor],
    *, checks: int = 0, expected_bindings: Sequence[tuple[str, tuple]] = (),
) -> list[tuple[str, Procedure, int | None]]:
    """Resolve a finite composition before invoking any backend."""

    procedures = registry.execution_snapshot((procedure_id,), expected_bindings=expected_bindings)
    events: list[tuple[str, Procedure, int | None]] = []
    active: set[str] = set()
    pending = [(False, procedure_id, 0 if checks == 1 else None)]
    while pending:
        leaving, identity, occurrence = pending.pop()
        split_root = not events and checks > 1
        procedure = procedures.get(identity)
        if procedure is None or procedure.retired:
            raise ValueError(f"procedure unavailable: {identity}")
        if leaving:
            active.remove(identity)
            events.append(("exit", procedure, occurrence))
            continue
        if identity in active:
            raise ValueError(f"cyclic procedure composition: {identity}")
        composed = procedure.origin is not None and procedure.origin.learner == "compose"
        if split_root and (not composed or len(procedure.parts) != checks):
            raise ValueError("procedure checks do not match the composition")
        if composed:
            if not procedure.parts or procedure.program != procedure.parts:
                raise ValueError(f"composition program differs from its parts: {identity}")
            active.add(identity)
            events.append(("enter", procedure, None))
            pending.append((True, identity, occurrence))
            pending.extend((False, part, index if split_root else None)
                           for index, part in reversed(tuple(enumerate(procedure.parts))))
        else:
            if issue := _backend_issue(procedure.backend, backends):
                raise ValueError(issue)
            events.append(("leaf", procedure, occurrence))
    return events


def _backend_issue(backend: Backend, handlers: Mapping[Backend, BackendExecutor]) -> str:
    handler = handlers.get(backend)
    if not callable(handler):
        return f"procedure backend unavailable: {backend}"
    if iscoroutinefunction(handler) or iscoroutinefunction(getattr(handler, "__call__", None)):
        return f"procedure backend needs a synchronous adapter: {backend}"
    return ""


def _executable_procedure_ids(
    procedures: Mapping[str, Procedure], backends: Mapping[Backend, BackendExecutor],
) -> frozenset[str]:
    """Check every structural leaf once across the registered composition DAG."""
    ready = set()
    parents: dict[str, set[str]] = {}
    remaining: dict[str, set[str]] = {}
    for identity, procedure in procedures.items():
        if procedure.retired:
            continue
        if procedure.origin is None or procedure.origin.learner != "compose":
            if not _backend_issue(procedure.backend, backends):
                ready.add(identity)
            continue
        if not procedure.parts or procedure.program != procedure.parts:
            continue
        parts = remaining[identity] = set(procedure.parts)
        for child in parts:
            parents.setdefault(child, set()).add(identity)

    pending = list(ready)
    while pending:
        child = pending.pop()
        for parent in parents.get(child, ()):
            missing = remaining[parent]
            missing.remove(child)
            if not missing:
                ready.add(parent)
                pending.append(parent)
    return frozenset(ready)


def _check_effects(procedure: Procedure, outputs: Mapping[str, Any]) -> None:
    for effect in procedure.signature.effects:
        if effect.key not in outputs:
            raise PlanFailed(f"{procedure.procedure_id}: missing output {effect.key!r}")
        actual = outputs[effect.key]
        if effect.absent:
            if actual is not None:
                raise PlanFailed(f"{procedure.procedure_id}: output {effect.key!r} is still present")
            continue
        if actual is None or not _kind_accepts_value(effect.kind, actual):
            raise PlanFailed(f"{procedure.procedure_id}: wrong output type for {effect.key!r}")
        if not effect.requires_observation and not _same_constant(actual, effect.value):
            raise PlanFailed(f"{procedure.procedure_id}: wrong output value for {effect.key!r}")


def execute_procedure(
    registry: ProcedureRegistry,
    procedure_id: str,
    state: Mapping[str, Any],
    *,
    backends: Mapping[Backend, BackendExecutor],
    context: Mapping[str, Any] | None = None,
    event_graph: EventGraph | None = None,
    parent_events: Sequence[int] = (),
    closed_types: bool = False,
    state_sources: Mapping[str, frozenset[str]] | None = None,
    context_sources: Mapping[str, frozenset[str]] | None = None,
    step_postconditions: Sequence[tuple[Precondition, ...]] = (),
    require_owned_inputs: bool = False,
    expected_bindings: Sequence[tuple[str, tuple]] = (),
) -> ProcedureExecution:
    """Run a registered composition with caller-supplied backend capabilities.

The call budget equals the finite program's leaf count. No elapsed timer
truncates it. Backend resource limits and cancellation remain in force.
Execution completion is not a correctness observation for ``record_use``.
External effects cannot be rolled back by discarding the local state.
Owned-input execution exposes only declared state and caller-owned context.
"""

    if type(closed_types) is not bool:
        raise ValueError("closed type mode must be boolean")
    if type(require_owned_inputs) is not bool:
        raise ValueError("owned input mode must be boolean")
    handlers = dict(backends)
    events = _events(
        registry, procedure_id, handlers, checks=len(step_postconditions), expected_bindings=expected_bindings,
    )
    if closed_types:
        for items in step_postconditions:
            for item in items:
                validate_structural_declaration(item.kind, item.equals)
        for _, procedure, _ in events:
            procedure.signature.validate_structural_types()
    current = deepcopy(dict(state))
    state_roots = {key: frozenset(value) for key, value in (state_sources or {}).items()}
    request_roots = {key: frozenset(value) for key, value in (context_sources or {}).items()}
    request_context = MappingProxyType({
        key: deepcopy(value) if key in request_roots else value for key, value in (context or {}).items()
    })
    guard_roots: list[frozenset[str]] = []
    value_roots: set[str] = set()
    records: list[ProcedureStepResult] = []
    tools: dict[str, Callable[..., Any]] = {}
    instructions: list[Step] = []
    trace = ProcedureTrace(event_graph if event_graph is not None else get_event_graph(), parent_events)

    def dependency_reads(state_view: ObservedProcedureInputs, context_view: ObservedProcedureInputs) -> dict[str, Any]:
        keys = tuple(sorted(state_view.keys_read))
        return {
            "state_reads": keys,
            "context_reads": tuple(sorted(context_view.keys_read)),
            "input_writers": tuple((key, trace.writers[key]) for key in keys if key in trace.writers),
        }

    def invoke(procedure: Procedure, state: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal current
        started = time.monotonic()
        allowed = procedure.signature.keys
        inputs = {key: value for key, value in state.items() if key in allowed} if require_owned_inputs else dict(state)
        observed_state = ObservedProcedureInputs(
            deepcopy(inputs), namespace="procedure:state:", owner=procedure.procedure_id,
            source_roots=state_roots,
            allowed_keys=allowed if require_owned_inputs else None,
        )
        context_snapshot = {
            key: deepcopy(value) if key in request_roots else value for key, value in request_context.items()
            if not require_owned_inputs or _known_non_model_roots(request_roots.get(key))
        }
        observed_context = ObservedProcedureInputs(
            context_snapshot, namespace="procedure:context:", owner=procedure.procedure_id,
            source_roots=request_roots,
            allowed_keys=frozenset(context_snapshot) if require_owned_inputs else None,
        )
        ancestry = None
        try:
            with observe_evidence(propagate=False) as ancestry:
                for guard in guard_roots:
                    note_evidence(guard)
                note_evidence(frozenset(value_roots))
                try:
                    if not procedure.signature.matches(observed_state):
                        raise PlanFailed(f"{procedure.procedure_id}: preconditions do not match")
                    if require_owned_inputs and allowed and not _known_non_model_roots(ancestry.snapshot()):
                        raise PlanFailed(f"{procedure.procedure_id}: preconditions lack owned evidence")
                finally:
                    observed_state.begin_backend_reads()
                result = handlers[procedure.backend](procedure, observed_state, observed_context)
            roots = ancestry.snapshot() or frozenset({UNKNOWN_ROOT})
            if require_owned_inputs and (MODEL_ROOT in roots or (
                UNKNOWN_ROOT in roots and (observed_state.keys_read or observed_context.keys_read)
            )):
                raise PlanFailed(f"{procedure.procedure_id}: result depends on an unavailable or unowned input")
            if not isinstance(result, BackendResult) or not isinstance(result.outputs, Mapping):
                raise TypeError("procedure backend must return explicit BackendResult outputs")
            outputs = deepcopy(dict(result.outputs))
            declared = {effect.key for effect in procedure.signature.effects}
            if outputs.keys() - declared:
                raise PlanFailed(f"{procedure.procedure_id}: undeclared output writes")
            _check_effects(procedure, outputs)
            dependencies = dependency_reads(observed_state, observed_context)
            current = {**state, **outputs}
            state_roots.update(dict.fromkeys(outputs, roots))
            trace_result = trace.record(
                procedure.procedure_id, procedure.backend.value, observed_state, observed_context,
                outputs=tuple(outputs), duration_s=time.monotonic() - started, evidence_roots=roots,
            )
            records.append(ProcedureStepResult(
                procedure.procedure_id, procedure.backend, tuple(outputs), result.evidence,
                event_id=trace_result.event_id, trace_errors=trace_result.errors, evidence_roots=roots,
                **dependencies,
            ))
            return current
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            roots = (ancestry.snapshot() if ancestry is not None else None) or frozenset({UNKNOWN_ROOT})
            trace_result = trace.record(
                procedure.procedure_id, procedure.backend.value, observed_state, observed_context,
                outputs=(), duration_s=time.monotonic() - started, error=error, evidence_roots=roots,
            )
            records.append(ProcedureStepResult(
                procedure.procedure_id, procedure.backend, error=error,
                event_id=trace_result.event_id, trace_errors=trace_result.errors, evidence_roots=roots,
                **dependency_reads(observed_state, observed_context),
            ))
            raise

    def enters(state: Mapping[str, Any], procedure: Procedure) -> bool:
        observed = ObservedProcedureInputs(
            state, namespace="procedure:state:", owner=procedure.procedure_id, source_roots=state_roots,
        )
        with observe_evidence(propagate=False) as ancestry:
            matches = procedure.signature.matches(observed)
        if matches:
            roots = ancestry.snapshot()
            if require_owned_inputs and procedure.signature.keys and not _known_non_model_roots(roots):
                raise PlanFailed(f"{procedure.procedure_id}: composition preconditions lack owned evidence")
            guard_roots.append(roots)
        return matches

    def validates(state: Mapping[str, Any], procedure: Procedure, items: tuple[Precondition, ...]) -> bool:
        observed = ObservedProcedureInputs(
            state, namespace="procedure:state:", owner=procedure.procedure_id, source_roots=state_roots,
        )
        with observe_evidence(propagate=False) as ancestry:
            for requirement in items:
                if not requirement.satisfied_by(observed):
                    raise PlanFailed(f"{procedure.procedure_id}: measured output {requirement.key!r} conflicts with the plan")
        value_roots.update(ancestry.snapshot())
        return True

    for event, procedure, occurrence in events:
        if event == "leaf":
            identity = procedure.procedure_id
            tools[identity] = lambda state, p=procedure: invoke(p, state)
            instructions.append(Step(Op.CALL, into="state", tool=identity, args={"state": "$state"}))
        elif event == "enter":
            instructions.append(Step(
                Op.ASSERT, over="state", fn=lambda state, p=procedure: enters(state, p),
                message=f"{procedure.procedure_id}: composite preconditions do not match",
            ))
        else:
            def effects_hold(state: Mapping[str, Any], p: Procedure = procedure) -> bool:
                _check_effects(p, state)
                guard_roots.pop()
                return True

            instructions.append(Step(Op.ASSERT, over="state", fn=effects_hold))
        if occurrence is not None and (checks := step_postconditions[occurrence]):
            instructions.append(Step(Op.ASSERT, over="state", fn=lambda state, p=procedure, items=checks: validates(state, p, items)))
    instructions.append(Step(Op.RETURN, over="state"))
    plan = Plan(
        name=procedure_id, steps=tuple(instructions),
        max_calls=sum(event == "leaf" for event, _, _ in events),
    )
    execution = Executor().run(
        plan, tools=tools, permitted=frozenset(tools), bindings={"state": current},
    )
    return ProcedureExecution(procedure_id, current, tuple(records), execution, closed_types, state_roots)


def _known_non_model_roots(roots: frozenset[str] | None) -> bool:
    return bool(roots and MODEL_ROOT not in roots and UNKNOWN_ROOT not in roots)


@invariant(
    "procedure.explicit_typed_outputs", scope="procedure",
    owner="core/cognition/procedure_execution.py", observational=False,
)
def _explicit_typed_outputs_hold() -> tuple:
    """A declared integer effect cannot replace a computed integer."""

    from core.cognition.procedure import Effect, Signature

    registry = ProcedureRegistry()
    procedure = registry.register(
        "typed output probe", Backend.TOOL, Signature(effects=(Effect("result", "integer"),)),
    )
    _check_effects(procedure, {"result": 0})
    for outputs in ({}, {"result": True}):
        try:
            _check_effects(procedure, outputs)
        except PlanFailed:
            continue
        raise AssertionError("procedure output check accepted a missing or mistyped value")
    return ()


@invariant(
    "procedure.closed_structural_declarations", scope="procedure",
    owner="core/cognition/procedure_execution.py", observational=False,
)
def _closed_structural_declarations_hold() -> tuple:
    """Nominal presence labels cannot grant closed structural evidence."""
    from core.cognition.procedure import Effect, Signature

    Signature(effects=(Effect("result", "integer", 1),)).validate_structural_types()
    for effect in (Effect("result", "unregistered"), Effect("result", "integer", True)):
        try:
            Signature(effects=(effect,)).validate_structural_types()
        except ValueError:
            continue
        raise AssertionError("closed structural evidence accepted an invalid declaration")
    return ()
