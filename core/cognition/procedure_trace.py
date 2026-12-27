"""Observed procedure reads and writes in the existing cognitive event graph.

This records dependencies at the mapping boundary, not semantic necessity.
Copying an entire mapping conservatively records the entire mapping as read.
Raw values and backend evidence payloads are not retained in this graph.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
from hmac import digest
import logging
from secrets import token_bytes
from typing import TYPE_CHECKING, Any

from core.cognition.cognitive_event import (
    Epistemic, EventGraph, Phase, ReadDependency, reads,
)
from core.runtime.evidence_ancestry import UNKNOWN_ROOT, note_evidence
from core.runtime.errors import record_degradation
from core.verify.invariants import invariant

if TYPE_CHECKING:
    from core.cognition.procedure_execution import ProcedureExecution

#: What a trace may survive. A digest that will not hash, a store that will
#: not take the event, a degradation sink that is down: each is recorded on
#: the trace by name and the answer goes out. A bug in the trace itself
#: (an assertion, a name that does not exist) is not one of these.
_TRACE_RECOVERABLE = (
    AttributeError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)

logger = logging.getLogger(__name__)

_SCOPE_KEY = token_bytes(32)
_STATE_PREFIX = "procedure:state:"


def _procedure_scope() -> str:
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    if scope is None or not all((scope.session_id, scope.principal_id, scope.principal_surface)):
        return ""
    identity = (scope.session_id, scope.principal_id, scope.principal_surface)
    return digest(_SCOPE_KEY, repr(identity).encode(), sha256).hex()


class ObservedProcedureInputs(Mapping[str, Any]):
    """Read-only top-level view that records actual key lookups and enumeration."""

    def __init__(
        self, values: Mapping[str, Any], *, namespace: str, owner: str,
        source_roots: Mapping[str, frozenset[str]] | None = None,
        allowed_keys: frozenset[str] | None = None,
    ) -> None:
        self._values = values
        self._source_roots = source_roots or {}
        self._namespace = namespace
        self._owner = owner
        self._allowed_keys = allowed_keys
        self.dependencies: dict[str, ReadDependency] = {}
        self.keys_read: set[str] = set()
        self.guard_keys_read: set[str] = set()
        self.backend_keys_read: set[str] = set()
        self.errors: set[str] = set()

    def begin_backend_reads(self) -> None:
        self.guard_keys_read = self.backend_keys_read
        self.backend_keys_read = set()

    def _dependency(self, key: str, value: Any) -> ReadDependency:
        try:
            return reads(((key, value),), owner=self._owner)[0]
        except _TRACE_RECOVERABLE as exc:
            self.errors.add("read_digest:" + type(exc).__name__)
            return ReadDependency(key, Epistemic.INACCESSIBLE, owner=self._owner)

    def _record(self, key: str, value: Any, *, present: bool, presence_only: bool = False) -> None:
        roots = self._source_roots.get(key) if present else None
        note_evidence(roots or frozenset({UNKNOWN_ROOT}))
        name = self._namespace + key
        if presence_only:
            name = "procedure:presence:" + name
        if name in self.dependencies:
            return
        dependency = self._dependency(name, value)
        # False is an observed local value. The absence of a binding is separate.
        if present and dependency.status is not Epistemic.INACCESSIBLE:
            dependency = replace(dependency, status=Epistemic.OBSERVED)
        self.dependencies[dependency.key] = dependency

    def __getitem__(self, key: str) -> Any:
        self.keys_read.add(key)
        self.backend_keys_read.add(key)
        if self._allowed_keys is not None and key not in self._allowed_keys:
            self._record(key, None, present=False)
            raise PermissionError(f"{self._owner}: an input is outside the delegated contract")
        if key not in self._values:
            self._record(key, None, present=False)
            raise KeyError(key)
        value = self._values[key]
        self._record(key, value, present=True)
        return value

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        self.keys_read.add(key)
        if self._allowed_keys is not None and key not in self._allowed_keys:
            self._record(key, None, present=False, presence_only=True)
            raise PermissionError(f"{self._owner}: an input is outside the delegated contract")
        present = key in self._values
        self._record(key, True if present else None, present=present, presence_only=True)
        return present

    def __iter__(self) -> Iterator[str]:
        self._record_structure()
        return iter(self._values)

    def __len__(self) -> int:
        self._record_structure()
        return len(self._values)

    def _record_structure(self) -> None:
        key = "procedure:keys:" + self._namespace
        if key not in self.dependencies:
            dependency = self._dependency(key, tuple(self._values))
            self.dependencies[key] = dependency
        self.keys_read.update(self._values)
        if not self._values:
            note_evidence(frozenset({UNKNOWN_ROOT}))
        for key in self._values:
            note_evidence(self._source_roots.get(key) or frozenset({UNKNOWN_ROOT}))


@dataclass(frozen=True, slots=True)
class ProcedureTraceResult:
    event_id: int
    errors: tuple[str, ...] = ()


class ProcedureTrace:
    """Per-execution data provenance; no cross-request writer state."""

    def __init__(self, graph: EventGraph, parents: Sequence[int] = ()) -> None:
        self.graph = graph
        self.parents = tuple(parents)
        self.writers: dict[str, int] = {}
        self._scope = _procedure_scope()

    def record(
        self,
        procedure_id: str,
        backend: str,
        state: ObservedProcedureInputs,
        context: ObservedProcedureInputs,
        *,
        outputs: Sequence[str],
        duration_s: float,
        error: str = "",
        evidence_roots: frozenset[str] = frozenset(),
    ) -> ProcedureTraceResult:
        missing = tuple(sorted(key for key in state.keys_read if self.writers.get(key) == 0))
        parents = tuple(sorted({
            *self.parents,
            *(self.writers[key] for key in state.keys_read if self.writers.get(key)),
        }))
        errors = {*state.errors, *context.errors}
        if missing:
            errors.add("upstream_event_unavailable")
        # Only explicit lookups of a present, readable value can establish a
        # transfer. Enumerating the map remains a conservative trace parent.
        value_reads = {
            key: writer
            for key in state.guard_keys_read | state.backend_keys_read
            if (writer := self.writers.get(key)) and
            state.dependencies[_STATE_PREFIX + key].status is Epistemic.OBSERVED
        }
        event_id = 0
        try:
            event = self.graph.record(
                Phase.APPLY, "procedure_execution", procedure_id, loop="procedure",
                parents=parents,
                reads=(*state.dependencies.values(), *context.dependencies.values()),
                produced=tuple(_STATE_PREFIX + key for key in outputs),
                duration_s=duration_s, outcome="failed" if error else "executed",
                detail={
                    "backend": backend, "procedure_id": procedure_id,
                    "correctness_measured": False, "dependency_basis": "observed_mapping_reads",
                    "error_type": error.partition(":")[0] if error else "",
                    "trace_errors": sorted(errors), "unrecorded_input_writers": missing,
                    "evidence_roots": sorted(evidence_roots),
                    "scope": self._scope,
                    "value_reads": tuple(
                        (key, writer, key in state.guard_keys_read, key in state.backend_keys_read)
                        for key, writer in sorted(value_reads.items())
                    ),
                },
            )
            event_id = event.seq
            if set(parents) - set(event.parents):
                errors.add("parent_event_not_retained")
        except _TRACE_RECOVERABLE as exc:
            errors.add("event_record:" + type(exc).__name__)
        if not error:
            for key in outputs:
                # A missing new event must not leave an older writer attached.
                self.writers[key] = event_id
        if errors:
            try:
                record_degradation(
                    "procedure_trace", RuntimeError(",".join(sorted(errors))),
                    action="retain execution result with incomplete dependency evidence",
                    enforce_failure_policy=False,
                )
            except _TRACE_RECOVERABLE as exc:
                errors.add("degradation_record:" + type(exc).__name__)
                logger.warning("Procedure trace reporting failed: %s", type(exc).__name__)
        return ProcedureTraceResult(event_id, tuple(sorted(errors)))


@dataclass(frozen=True, slots=True)
class ProcedureReadEvidence:
    producer: str
    consumer: str
    field: str
    guard_reads: int
    backend_reads: int


def record_procedure_goal(
    graph: EventGraph, execution: ProcedureExecution, goal_keys: Collection[str], *, met: bool,
) -> None:
    """Retain which completed writes were observed by the structural goal check."""
    if not (scope := _procedure_scope()):
        return
    try:
        writers = {key: step.event_id for step in execution.steps for key in step.output_keys}
        steps = tuple(step.event_id for step in execution.steps if step.event_id)
        anchors = tuple(sorted({writers[key] for key in goal_keys if writers.get(key)}))
        graph.record(
            Phase.VERIFY, "procedure_goal", execution.procedure_id, loop="procedure", parents=steps,
            outcome="requirements_met" if execution.completed and met else "requirements_open",
            detail={"scope": scope, "steps": steps, "goal_writers": anchors,
                    "complete_step_trace": execution.trace_complete,
                    "correctness_measured": False},
        )
    except _TRACE_RECOVERABLE as exc:
        logger.warning("Procedure goal trace unavailable: %s", type(exc).__name__)


@dataclass(frozen=True, slots=True)
class ProcedureGoalEvidence:
    attempts: int
    met: int
    cross_backend_reads: int
    missing_traces: int


def retained_procedure_goals(*, graph: EventGraph | None = None) -> ProcedureGoalEvidence | None:
    """Count checked structural goals whose trace contains a cross-backend read."""
    from core.cognition.cognitive_event import get_event_graph

    if not (scope := _procedure_scope()):
        return None
    timeline = get_event_graph() if graph is None else graph
    goals = tuple(event for event in timeline.organ_events("procedure_goal") if event.detail.get("scope") == scope)
    observed = {event.seq: event for event in timeline.organ_events("procedure_execution")
                if event.detail.get("scope") == scope}
    met = crossings = incomplete = 0
    for goal in goals:
        steps = set(goal.detail["steps"])
        if (not goal.detail["complete_step_trace"] or steps != set(goal.parents)
                or not steps <= observed.keys()):
            incomplete += 1
            continue
        if goal.outcome != "requirements_met":
            continue
        met += 1
        pending = list(goal.detail["goal_writers"])
        visited = set()
        cross_backend = False
        while pending:
            consumer_id = pending.pop()
            if consumer_id in visited:
                continue
            visited.add(consumer_id)
            consumer = observed[consumer_id]
            for key, writer, _guard, backend in consumer.detail["value_reads"]:
                if not backend or writer not in steps or writer not in consumer.parents:
                    continue
                producer = observed[writer]
                if producer.outcome != "executed" or _STATE_PREFIX + key not in producer.produced:
                    continue
                cross_backend |= consumer.detail["backend"] != producer.detail["backend"]
                pending.append(writer)
        crossings += cross_backend
    return ProcedureGoalEvidence(len(goals), met, crossings, incomplete)


def retained_procedure_reads(
    allowed: Collection[tuple[str, str, str]], *, graph: EventGraph | None = None,
) -> tuple[ProcedureReadEvidence, ...] | None:
    """Project scoped execution reads onto caller-supplied public contracts.

    A link needs both ends in the same retained snapshot. No values, digests,
    execution identifiers, or historical contracts are returned. No authorized
    conversation scope gives None. Empty evidence gives an empty tuple.
    A failed consumer may have read a valid output before stopping.
    """
    from core.cognition.cognitive_event import get_event_graph

    if not (scope := _procedure_scope()):
        return None
    if not allowed:
        return ()
    timeline = get_event_graph() if graph is None else graph
    events = {event.seq: event for event in timeline.organ_events("procedure_execution")
              if event.outcome in {"executed", "failed"} and event.detail.get("scope") == scope}
    guard_reads: Counter[tuple[str, str, str]] = Counter()
    backend_reads: Counter[tuple[str, str, str]] = Counter()
    for consumer in events.values():
        for key, writer, guard, backend in consumer.detail.get("value_reads", ()):
            producer = events.get(writer)
            if (producer is None or producer.outcome != "executed" or writer not in consumer.parents
                    or _STATE_PREFIX + key not in producer.produced):
                continue
            link = (producer.label, consumer.label, key)
            if link in allowed:
                guard_reads[link] += guard
                backend_reads[link] += backend
    return tuple(
        ProcedureReadEvidence(*link, guard_reads[link], backend_reads[link])
        for link in sorted(guard_reads)
    )


@invariant(
    "procedure.local_false_is_observed", scope="procedure",
    owner="core/cognition/procedure_trace.py", observational=False,
)
def _false_binding_is_observed() -> tuple:
    values = ObservedProcedureInputs({"flag": False}, namespace="state:", owner="probe")
    assert values["flag"] is False
    assert values.get("missing") is None
    assert values.dependencies["state:flag"].status is Epistemic.OBSERVED
    assert values.dependencies["state:missing"].status is Epistemic.OBSERVED_ABSENT
    return ()
