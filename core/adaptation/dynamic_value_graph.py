"""core/adaptation/dynamic_value_graph.py -- Dynamic Value Evolution Graph
==========================================================================
Replaces the hard-capped _MAX_CYCLE_DELTA=0.03 value autopoiesis with an
evidence-gated, graph-based value evolution system.

Key improvements over the original ValueAutopoiesis:
  1. Evidence-gated evolution: changes require statistical significance
  2. Candidate → Sandbox → Evidence → Adoption pipeline
  3. New drive axes can be created dynamically (with evidence gates)
  4. Graph-based value relationships (values can reinforce or inhibit others)
  5. No hard caps — evolution speed is determined by evidence strength
  6. Anti-wireheading: reward signals are diversity-weighted

Design principles:
  - Safety-First Plasticity: no value change without evidence
  - Reversibility: all adoptions can be rolled back within a grace period
  - Observability: full audit trail of every value mutation
  - Sovereignty: the system evolves its own values, not external override
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from core.runtime.atomic_writer import atomic_write_text
from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.state_ownership import state_root

logger = logging.getLogger("Aura.DynamicValueGraph")

_DATA_DIR = state_root() / "data" / "value_graph"
_GRAPH_PATH = _DATA_DIR / "value_graph.json"


class ValueNodeStatus(str, Enum):
    """Lifecycle stage of a value node."""
    CANDIDATE = "candidate"      # Proposed, not yet tested
    SANDBOX = "sandbox"          # Being tested in simulation
    PROVISIONAL = "provisional"  # Adopted with rollback window
    ADOPTED = "adopted"          # Fully integrated
    DEPRECATED = "deprecated"    # Marked for removal


class EvidenceType(str, Enum):
    """Type of evidence supporting a value change."""
    OUTCOME_QUALITY = "outcome_quality"
    ENGAGEMENT = "engagement"
    FREE_ENERGY_REDUCTION = "free_energy_reduction"
    SOCIAL_FEEDBACK = "social_feedback"
    SELF_REPORT = "self_report"
    LONGITUDINAL = "longitudinal"


def _finite(value: Any, default: float, *, low: float, high: float) -> float:
    """Finite, range-bounded coercion for caller-supplied evidence numbers.

    Evidence signal/confidence arrive from arbitrary subsystems. A NaN
    propagates silently through the weighted mean (every comparison against
    it is False), and an out-of-range magnitude lets one observation
    dominate every value in the graph.
    """
    try:
        candidate = float(default if value is None else value)
    except (TypeError, ValueError):
        return default
    if candidate != candidate or candidate in (float("inf"), float("-inf")):
        return default
    return max(low, min(high, candidate))


@dataclass
class ValueEvidence:
    """A single piece of evidence for or against a value."""
    evidence_type: EvidenceType
    value_name: str
    signal: float          # -1.0 (against) to +1.0 (for)
    confidence: float      # 0.0 to 1.0
    source: str            # What subsystem generated this
    context: str           # Brief description
    timestamp: float = field(default_factory=lambda: time.time())

    def weighted_signal(self) -> float:
        """Signal weighted by confidence."""
        return self.signal * self.confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_type": self.evidence_type.value,
            "value_name": self.value_name,
            "signal": round(self.signal, 4),
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "context": self.context[:200],
            "timestamp": self.timestamp,
        }


@dataclass
class ValueNode:
    """A node in the value graph representing a single value/drive."""
    name: str
    weight: float                            # Current weight (0.0 to 1.0)
    status: ValueNodeStatus = ValueNodeStatus.ADOPTED
    origin_weight: float = 0.5               # Weight at creation
    created_at: float = field(default_factory=lambda: time.time())
    last_updated: float = field(default_factory=lambda: time.time())
    evidence_buffer: List[ValueEvidence] = field(default_factory=list)
    adoption_timestamp: float = 0.0          # When it was adopted
    rollback_deadline: float = 0.0           # Grace period for rollback
    total_evidence_count: int = 0
    edges: Dict[str, float] = field(default_factory=dict)  # name → coupling weight

    @property
    def source_diversity(self) -> int:
        """Count the distinct sources contributing to the pending observations."""
        return len({
            evidence.source for evidence in self.evidence_buffer
            if evidence.source and _finite(evidence.confidence, 0.0, low=0.0, high=1.0) > 0.0
        })

    def add_evidence(self, evidence: ValueEvidence) -> None:
        """Add evidence to this node's buffer."""
        self.evidence_buffer.append(evidence)
        self.total_evidence_count += 1

        # Cap buffer size
        if len(self.evidence_buffer) > 200:
            self.evidence_buffer = self.evidence_buffer[-200:]

    def compute_evidence_delta(self, min_evidence: int = 5) -> Tuple[float, float]:
        """Compute the recommended weight delta from accumulated evidence.

        Returns:
            (delta, confidence) where delta is the recommended change
            and confidence is how certain we are.
        """
        if len(self.evidence_buffer) < min_evidence:
            return 0.0, 0.0

        # Confidence-weighted mean of the RAW signal.
        #
        # This used to accumulate weighted_signal() * w, and weighted_signal()
        # is already signal * confidence — so confidence was applied TWICE
        # (signal * confidence^2 over sum-of-confidence). Low-confidence
        # evidence was therefore suppressed far more sharply than the
        # documented weighting intends, systematically biasing every value
        # delta toward whichever sources happened to self-report high
        # confidence.
        total_weight = 0.0
        weighted_sum = 0.0
        for ev in self.evidence_buffer:
            signal = _finite(ev.signal, 0.0, low=-1.0, high=1.0)
            w = _finite(ev.confidence, 0.0, low=0.0, high=1.0)
            weighted_sum += signal * w
            total_weight += w

        if total_weight < 1e-6:
            return 0.0, 0.0

        mean_signal = weighted_sum / total_weight

        # Diversity bonus: more diverse sources → higher confidence
        diversity_factor = min(1.0, self.source_diversity / 3.0)

        # Sample size factor: more evidence → higher confidence
        sample_factor = min(1.0, len(self.evidence_buffer) / 20.0)

        confidence = diversity_factor * sample_factor

        # Scale delta by evidence strength (no hard cap!)
        # But bounded by a reasonable maximum per cycle
        max_delta = 0.05 + (confidence * 0.10)  # 0.05 to 0.15
        delta = max(-max_delta, min(max_delta, mean_signal * 0.1))

        return delta, confidence

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "weight": round(self.weight, 4),
            "status": self.status.value,
            "origin_weight": round(self.origin_weight, 4),
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "total_evidence_count": self.total_evidence_count,
            "source_diversity": self.source_diversity,
            "evidence_buffer_size": len(self.evidence_buffer),
            "edges": {k: round(v, 4) for k, v in self.edges.items()},
            "adoption_timestamp": self.adoption_timestamp,
            "rollback_deadline": self.rollback_deadline,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ValueNode":
        # FAIL CLOSED. An unreadable or unknown persisted status used to
        # become ADOPTED — the MOST trusted state — so corrupting one field
        # in the value file promoted an unvetted value straight past the
        # sandbox, provisional and grace-period gates. Unknown state means
        # unproven, so it re-enters the pipeline as a candidate.
        raw_status = data.get("status")
        try:
            status = ValueNodeStatus(raw_status)
        except ValueError:
            logger.warning(
                "Value node %r carried an unrecognized status %r; "
                "re-entering the adoption pipeline as CANDIDATE.",
                data.get("name"),
                raw_status,
            )
            status = ValueNodeStatus.CANDIDATE
        return cls(
            name=data["name"],
            weight=float(data.get("weight", 0.5)),
            status=status,
            origin_weight=float(data.get("origin_weight", data.get("weight", 0.5))),
            created_at=float(data.get("created_at", time.time())),
            last_updated=float(data.get("last_updated", time.time())),
            total_evidence_count=int(data.get("total_evidence_count", 0)),
            edges=dict(data.get("edges", {})),
            adoption_timestamp=float(data.get("adoption_timestamp", 0.0)),
            rollback_deadline=float(data.get("rollback_deadline", 0.0)),
        )


@dataclass
class ValueMutation:
    """Record of a value graph mutation."""
    node_name: str
    mutation_type: str       # "weight_shift", "created", "adopted", "deprecated", "rollback"
    old_weight: float
    new_weight: float
    delta: float
    evidence_count: int
    confidence: float
    reason: str
    timestamp: float = field(default_factory=lambda: time.time())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_name": self.node_name,
            "mutation_type": self.mutation_type,
            "old_weight": round(self.old_weight, 4),
            "new_weight": round(self.new_weight, 4),
            "delta": round(self.delta, 4),
            "evidence_count": self.evidence_count,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "timestamp": self.timestamp,
        }


@dataclass(frozen=True, slots=True)
class ValueProjection:
    name: str
    target: float
    before: float | None = None
    observed: float | None = None

    @property
    def settled(self) -> bool:
        return self.observed is not None and self.observed == self.target


class DynamicValueGraph:
    """Evidence-gated value evolution graph.

    Replaces the hard-capped autopoiesis with a graph-based system where:
    - Values are nodes with edges representing reinforcement/inhibition
    - Changes require statistical significance from diverse evidence
    - New values can be created through the Candidate→Sandbox→Adoption pipeline
    - Anti-wireheading: evidence diversity is weighted

    Usage:
        graph = get_dynamic_value_graph()

        # Record evidence during waking
        graph.record_evidence(ValueEvidence(
            evidence_type=EvidenceType.OUTCOME_QUALITY,
            value_name="curiosity",
            signal=0.8,
            confidence=0.9,
            source="research_engine",
            context="Successful autonomous research",
        ))

        # Evolve during dream cycle
        mutations = graph.evolve()
    """

    # Rollback grace period: 24 hours
    ROLLBACK_GRACE_SECONDS = 86400.0
    # Minimum evidence before any evolution
    MIN_EVIDENCE = 5
    # Minimum source diversity for adoption
    MIN_SOURCE_DIVERSITY = 2

    def __init__(self) -> None:
        self._nodes: Dict[str, ValueNode] = {}
        self._mutation_log: List[ValueMutation] = []
        self._cycle_count: int = 0
        self._state_lock = checked_lock("adaptation.dynamic_value_graph.state")
        self._cycle_running = False
        self._checkpoint_health = ComponentHealth(None, "the value graph checkpoint has not been read")
        self._checkpoint_available = self._load()
        if self._checkpoint_available and not self._nodes:
            # Nothing persisted — a fresh install, or any runtime with its
            # own state root. The graph must not come up EMPTY: the
            # high-risk-tool restraint in core/agency/agency_core.py reads
            # an empty value graph as "the restraint could not run", which
            # is a refusal, so a new user would find python_sandbox,
            # shell_executor and file_operations permanently refused with a
            # CRITICAL degradation on every attempt.
            #
            # This went unnoticed because the developer machine always had a
            # persisted graph. It only surfaced once test runs stopped
            # sharing the live instance's state directory.
            self.import_from_heartstone()
        logger.info(
            "DynamicValueGraph initialized: %d nodes, cycle=%d",
            len(self._nodes), self._cycle_count,
        )

    # ── Evidence Recording ──────────────────────────────────────────────

    def record_evidence(self, evidence: ValueEvidence) -> None:
        """Record a piece of evidence about a value.

        If the value doesn't exist as a node, create it as CANDIDATE.
        """
        with self._state_lock:
            node = self._nodes.get(evidence.value_name)
            created = node is None
            if node is None:
                node = ValueNode(
                    name=evidence.value_name,
                    weight=0.5,
                    status=ValueNodeStatus.CANDIDATE,
                    origin_weight=0.5,
                )
                self._nodes[evidence.value_name] = node
            node.add_evidence(replace(evidence))
        if created:
            logger.info(
                "New value candidate created: '%s' (from evidence)",
                evidence.value_name,
            )

        logger.debug(
            "Evidence recorded for '%s': signal=%.2f conf=%.2f src=%s",
            evidence.value_name, evidence.signal,
            evidence.confidence, evidence.source,
        )

    # ── Evolution Cycle ─────────────────────────────────────────────────

    def evolve(self) -> List[ValueMutation]:
        """Run one evolution cycle.

        Called during dream/consolidation. Processes evidence buffers,
        computes deltas, applies changes through the adoption pipeline.

        Returns:
            List of mutations applied.
        """
        if not self._checkpoint_available:
            raise RuntimeError("value evolution needs a readable checkpoint")
        with self._state_lock:
            if self._cycle_running:
                raise RuntimeError("a value evolution cycle already owns the checkpoint")
            nodes = {
                name: replace(node, evidence_buffer=node.evidence_buffer.copy(), edges=node.edges.copy())
                for name, node in self._nodes.items()
            }
            cycle = self._cycle_count + 1
            mutation_count = len(self._mutation_log)
            self._cycle_running = True
        try:
            mutations = self._evolve_values(nodes)
            if not self._save(nodes=nodes, cycle=cycle, mutation_count=mutation_count + len(mutations)):
                raise RuntimeError("value graph evolution could not be checkpointed")
            with self._state_lock:
                for name, current in self._nodes.items():
                    changed = nodes.get(name)
                    if changed is None:
                        nodes[name] = current
                        continue
                    arrivals = current.total_evidence_count - changed.total_evidence_count
                    if arrivals > 0:
                        for evidence in current.evidence_buffer[-arrivals:]:
                            changed.add_evidence(evidence)
                    changed.total_evidence_count = current.total_evidence_count
                    changed.edges = current.edges
                self._nodes = nodes
                self._cycle_count = cycle
                self._mutation_log.extend(mutations)
            if mutations:
                logger.info("Value evolution cycle %d: %d mutation(s)", cycle, len(mutations))
                self._publish_event("dynamic_value_graph.evolved", {
                    "cycle": cycle,
                    "mutations": [m.to_dict() for m in mutations],
                })
            return mutations
        finally:
            with self._state_lock:
                self._cycle_running = False

    def _evolve_values(self, nodes: Dict[str, ValueNode]) -> List[ValueMutation]:
        """Compute a cycle on the checkpoint candidate."""
        rollbacks = self._check_rollbacks(nodes)
        mutations: List[ValueMutation] = []

        for node in nodes.values():
            # Skip deprecated nodes
            if node.status == ValueNodeStatus.DEPRECATED:
                continue

            delta, confidence = node.compute_evidence_delta(
                min_evidence=self.MIN_EVIDENCE
            )

            if abs(delta) < 0.001:
                continue

            # Apply pipeline stages
            if node.status == ValueNodeStatus.CANDIDATE:
                mutation = self._process_candidate(node, delta, confidence)
            elif node.status == ValueNodeStatus.SANDBOX:
                mutation = self._process_sandbox(node, delta, confidence)
            elif node.status == ValueNodeStatus.PROVISIONAL:
                mutation = self._process_provisional(node, delta, confidence)
            elif node.status == ValueNodeStatus.ADOPTED:
                mutation = self._process_adopted(node, delta, confidence)
            else:
                mutation = None

            if mutation is not None:
                mutations.append(mutation)
                node.last_updated = time.time()
                node.evidence_buffer.clear()

        # Apply edge propagation (value coupling)
        edge_mutations = self._propagate_edges(nodes, mutations)
        mutations.extend(edge_mutations)

        mutations.extend(rollbacks)
        return mutations

    def _process_candidate(
        self, node: ValueNode, delta: float, confidence: float
    ) -> Optional[ValueMutation]:
        """Process a candidate value: promote to sandbox if evidence is sufficient.

        Promotion requires evidence FOR the value. The gate used to test only
        volume and confidence, so a value whose evidence was uniformly
        negative — the system observing that it does not hold — advanced
        through the pipeline exactly as fast as a well-supported one.
        """
        if delta <= 0.0:
            return None
        if node.total_evidence_count >= self.MIN_EVIDENCE and confidence > 0.3:
            node.status = ValueNodeStatus.SANDBOX
            return ValueMutation(
                node_name=node.name,
                mutation_type="promoted_to_sandbox",
                old_weight=node.weight,
                new_weight=node.weight,
                delta=0.0,
                evidence_count=node.total_evidence_count,
                confidence=confidence,
                reason=f"Sufficient evidence ({node.total_evidence_count}) to begin sandbox testing",
            )
        return None

    def _process_sandbox(
        self, node: ValueNode, delta: float, confidence: float
    ) -> Optional[ValueMutation]:
        """Process a sandbox value: promote to provisional if diversity is sufficient.

        As with the candidate gate, a negative net signal must not advance a
        value toward adoption.
        """
        if delta <= 0.0:
            return None
        if (node.source_diversity >= self.MIN_SOURCE_DIVERSITY
                and node.total_evidence_count >= self.MIN_EVIDENCE * 2
                and confidence > 0.5):
            node.status = ValueNodeStatus.PROVISIONAL
            node.adoption_timestamp = time.time()
            node.rollback_deadline = time.time() + self.ROLLBACK_GRACE_SECONDS

            old_weight = node.weight
            node.weight = max(0.05, min(0.95, node.weight + delta))

            return ValueMutation(
                node_name=node.name,
                mutation_type="promoted_to_provisional",
                old_weight=old_weight,
                new_weight=node.weight,
                delta=node.weight - old_weight,
                evidence_count=node.total_evidence_count,
                confidence=confidence,
                reason=(
                    f"Diverse evidence (sources={node.source_diversity}, "
                    f"count={node.total_evidence_count}). "
                    f"Rollback window: {self.ROLLBACK_GRACE_SECONDS/3600:.0f}h"
                ),
            )
        return None

    def _process_provisional(
        self, node: ValueNode, delta: float, confidence: float
    ) -> Optional[ValueMutation]:
        """Process a provisional value: adopt if grace period passed and evidence holds."""
        now = time.time()
        # Adoption requires the evidence to still be POSITIVE at the end of
        # the grace window. Gating on confidence alone meant a value whose
        # evidence had turned against it during the grace period was adopted
        # anyway — and the negative delta was then applied to its weight, so
        # the system committed to a value precisely as it learned it was
        # wrong. Confident negative evidence is a reason to hold, not adopt.
        if now > node.rollback_deadline and confidence > 0.4 and delta > 0.0:
            node.status = ValueNodeStatus.ADOPTED
            old_weight = node.weight
            node.weight = max(0.05, min(0.95, node.weight + delta))

            return ValueMutation(
                node_name=node.name,
                mutation_type="adopted",
                old_weight=old_weight,
                new_weight=node.weight,
                delta=node.weight - old_weight,
                evidence_count=node.total_evidence_count,
                confidence=confidence,
                reason="Grace period passed with sustained positive evidence — fully adopted",
            )

        # Still in grace period: apply delta conservatively
        old_weight = node.weight
        conservative_delta = delta * 0.5  # Half-strength during provisional
        node.weight = max(0.05, min(0.95, node.weight + conservative_delta))

        return ValueMutation(
            node_name=node.name,
            mutation_type="provisional_adjustment",
            old_weight=old_weight,
            new_weight=node.weight,
            delta=node.weight - old_weight,
            evidence_count=node.total_evidence_count,
            confidence=confidence,
            reason="Provisional adjustment (half-strength, rollback window active)",
        )

    def _process_adopted(
        self, node: ValueNode, delta: float, confidence: float
    ) -> Optional[ValueMutation]:
        """Process an adopted value: apply evidence-gated delta."""
        old_weight = node.weight
        node.weight = max(0.05, min(0.95, node.weight + delta))

        return ValueMutation(
            node_name=node.name,
            mutation_type="weight_shift",
            old_weight=old_weight,
            new_weight=node.weight,
            delta=node.weight - old_weight,
            evidence_count=node.total_evidence_count,
            confidence=confidence,
            reason=f"Evidence-gated shift (conf={confidence:.2f})",
        )

    def _propagate_edges(
        self, nodes: Dict[str, ValueNode], mutations: List[ValueMutation],
    ) -> List[ValueMutation]:
        """Propagate value changes through edges (coupling)."""
        edge_mutations: List[ValueMutation] = []
        for mutation in mutations:
            node = nodes.get(mutation.node_name)
            if node is None:
                continue

            for neighbor_name, coupling in node.edges.items():
                neighbor = nodes.get(neighbor_name)
                if neighbor is None or neighbor.status == ValueNodeStatus.DEPRECATED:
                    continue

                # Propagate: coupling * delta * damping
                propagated_delta = coupling * mutation.delta * 0.3
                if abs(propagated_delta) < 0.001:
                    continue

                old_weight = neighbor.weight
                neighbor.weight = max(0.05, min(0.95, neighbor.weight + propagated_delta))
                applied_delta = neighbor.weight - old_weight
                if applied_delta == 0.0:
                    continue

                edge_mutations.append(ValueMutation(
                    node_name=neighbor.name,
                    mutation_type="edge_propagation",
                    old_weight=old_weight,
                    new_weight=neighbor.weight,
                    delta=applied_delta,
                    evidence_count=0,
                    confidence=abs(coupling),
                    reason=f"Propagated from '{mutation.node_name}' (coupling={coupling:.2f})",
                ))

        return edge_mutations

    def _check_rollbacks(self, nodes: Dict[str, ValueNode]) -> List[ValueMutation]:
        """Check for provisional values that should be rolled back."""
        rollbacks: List[ValueMutation] = []
        now = time.time()

        for name, node in nodes.items():
            if node.status != ValueNodeStatus.PROVISIONAL:
                continue

            # Rollback if evidence turned negative during grace period
            if now < node.rollback_deadline:
                delta, confidence = node.compute_evidence_delta(min_evidence=3)
                if delta < -0.02 and confidence > 0.4:
                    old_weight = node.weight
                    node.weight = node.origin_weight
                    node.status = ValueNodeStatus.CANDIDATE
                    node.last_updated = now
                    node.evidence_buffer.clear()

                    rollbacks.append(ValueMutation(
                        node_name=name,
                        mutation_type="rollback",
                        old_weight=old_weight,
                        new_weight=node.weight,
                        delta=node.weight - old_weight,
                        evidence_count=node.total_evidence_count,
                        confidence=confidence,
                        reason="Evidence turned negative during grace period — rolled back",
                    ))
                    logger.info("Value '%s' ROLLED BACK to origin weight", name)

        return rollbacks

    # ── Edge Management ─────────────────────────────────────────────────

    def add_edge(self, from_value: str, to_value: str, coupling: float) -> None:
        """Add a coupling edge between two values.

        Positive coupling: values reinforce each other
        Negative coupling: values inhibit each other
        """
        coupling = max(-1.0, min(1.0, coupling))
        with self._state_lock:
            if from_value in self._nodes:
                self._nodes[from_value].edges[to_value] = coupling
            if to_value in self._nodes:
                self._nodes[to_value].edges[from_value] = coupling * 0.5  # Asymmetric

    # ── Import from Heartstone ──────────────────────────────────────────

    def import_from_heartstone(self) -> None:
        """Import existing Heartstone values as adopted nodes."""
        try:
            from core.affect.heartstone_values import get_heartstone_values
            hv = get_heartstone_values()
            with self._state_lock:
                for name, weight in hv.values.items():
                    if name not in self._nodes:
                        self._nodes[name] = ValueNode(
                            name=name,
                            weight=float(weight),
                            status=ValueNodeStatus.ADOPTED,
                            origin_weight=float(weight),
                        )
            logger.info(
                "Imported %d values from Heartstone",
                len(hv.values),
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("Heartstone import failed: %s", exc)

    def export_to_heartstone(self, mutations: Sequence[ValueMutation]) -> tuple[ValueProjection, ...]:
        """Project only this cycle's changed values and read each action back."""
        with self._state_lock:
            nodes = self._nodes
            targets = {
                mutation.node_name: round(nodes[mutation.node_name].weight, 4)
                for mutation in mutations
                if mutation.old_weight != mutation.new_weight and (
                    mutation.mutation_type == "rollback"
                    or nodes[mutation.node_name].status in (ValueNodeStatus.ADOPTED, ValueNodeStatus.PROVISIONAL)
                )
            }
        if not targets:
            return ()
        try:
            from core.affect.heartstone_values import get_heartstone_values
            hv = get_heartstone_values()
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("Heartstone export failed: %s", exc)
            return tuple(ValueProjection(name, target) for name, target in targets.items())
        projections = []
        for name, target in targets.items():
            change = hv.apply_value_target(name, target)
            projections.append(ValueProjection(name, target, *change) if change else ValueProjection(name, target))
        return tuple(projections)

    # ── Persistence ─────────────────────────────────────────────────────

    def _save(self, *, nodes: Dict[str, ValueNode], cycle: int, mutation_count: int) -> bool:
        """Persist the value graph to disk."""
        if not self._checkpoint_available:
            return False
        try:
            _DATA_DIR.mkdir(parents=True, exist_ok=True)
            data = {
                "cycle_count": cycle,
                "timestamp": time.time(),
                "nodes": {name: node.to_dict() for name, node in nodes.items()},
                "mutation_count": mutation_count,
            }
            atomic_write_text(_GRAPH_PATH, json.dumps(data, indent=2, default=str), durable=False)
        except (OSError, TypeError, ValueError) as exc:
            self._record_checkpoint_failure("write", exc)
            return False
        self._checkpoint_health = ComponentHealth(
            1.0, "the value graph checkpoint was written", measurement_source="value_graph.checkpoint",
        ).at_sample()
        return True

    def _load(self) -> bool:
        """Read the checkpoint before exposing any of its nodes."""
        try:
            encoded = _GRAPH_PATH.read_text(encoding="utf-8")
        except FileNotFoundError:
            self._checkpoint_health = ComponentHealth(
                None, "the value graph has no saved checkpoint", measurement_source="value_graph.checkpoint",
            ).at_sample()
            return True
        except (OSError, UnicodeError) as exc:
            self._record_checkpoint_failure("read", exc)
            return False
        try:
            data = json.loads(encoded)
            if not isinstance(data, dict):
                raise ValueError("the value graph checkpoint is not an object")
            cycle = data.get("cycle_count", 0)
            records = data.get("nodes")
            if type(cycle) is not int or cycle < 0 or not isinstance(records, dict):
                raise ValueError("the value graph checkpoint has an invalid cycle or node collection")
            nodes = {}
            for name, record in records.items():
                if not name or not isinstance(record, dict) or record.get("name") != name:
                    raise ValueError("a value graph checkpoint node has no matching identity")
                weight = record.get("weight")
                if type(weight) not in (int, float) or not 0.0 <= weight <= 1.0:
                    raise ValueError("a value graph checkpoint node has no valid weight")
                node = ValueNode.from_dict(record)
                if (not 0.0 <= node.origin_weight <= 1.0 or node.total_evidence_count < 0
                        or any(not math.isfinite(stamp) or stamp < 0.0 for stamp in (
                            node.created_at, node.last_updated, node.adoption_timestamp, node.rollback_deadline,
                        ))
                        or any(not target or type(strength) not in (int, float) or not -1.0 <= strength <= 1.0
                               for target, strength in node.edges.items())):
                    raise ValueError("a value graph checkpoint node contains invalid stored observations")
                nodes[name] = node
        except (TypeError, ValueError, OverflowError) as exc:
            self._record_checkpoint_failure("read", exc)
            return False
        self._nodes = nodes
        self._cycle_count = cycle
        self._checkpoint_health = ComponentHealth(
            1.0, "the value graph checkpoint was read", measurement_source="value_graph.checkpoint",
        ).at_sample()
        logger.info("Value graph restored: %d nodes, cycle=%d", len(nodes), cycle)
        return True

    def _record_checkpoint_failure(self, operation: str, error: Exception) -> None:
        self._checkpoint_health = ComponentHealth(
            0.0, f"value graph checkpoint {operation} failed: {type(error).__name__}",
            measurement_source="value_graph.checkpoint",
        ).at_sample()
        record_degradation(f"dynamic_value_graph.checkpoint.{operation}", error)

    def observe_health(self) -> ComponentHealth:
        """Report the result of the actual checkpoint operation."""
        return self._checkpoint_health

    # ── Events ──────────────────────────────────────────────────────────

    def _publish_event(self, topic: str, data: Dict[str, Any]) -> None:
        try:
            from core.event_bus import get_event_bus
            get_event_bus().publish_threadsafe(topic, data)
        except (ImportError, AttributeError, RuntimeError) as _exc:
            logger.debug("Suppressed %s in core.adaptation.dynamic_value_graph: %s", type(_exc).__name__, _exc)

    # ── Public API ──────────────────────────────────────────────────────

    def get_adopted_values(self) -> Dict[str, float]:
        """Return all adopted value weights."""
        with self._state_lock:
            return {
                name: node.weight
                for name, node in self._nodes.items()
                if node.status in (ValueNodeStatus.ADOPTED, ValueNodeStatus.PROVISIONAL)
            }

    def get_status(self) -> Dict[str, Any]:
        """Return graph status for observability."""
        with self._state_lock:
            by_status = defaultdict(int)
            for node in self._nodes.values():
                by_status[node.status.value] += 1
            return {
                "cycle_count": self._cycle_count,
                "total_nodes": len(self._nodes),
                "by_status": dict(by_status),
                "nodes": {name: node.to_dict() for name, node in self._nodes.items()},
                "recent_mutations": [m.to_dict() for m in self._mutation_log[-20:]],
            }

    def get_recent_mutations(self, n: int = 20) -> List[Dict[str, Any]]:
        """Return recent mutations for observability."""
        return [m.to_dict() for m in self._mutation_log[-n:]]


# ── Singleton ───────────────────────────────────────────────────────────────

_instance: Optional[DynamicValueGraph] = None


def get_dynamic_value_graph() -> DynamicValueGraph:
    """Get or create the singleton DynamicValueGraph."""
    global _instance
    if _instance is None:
        _instance = DynamicValueGraph()
    return _instance


def register_dynamic_value_graph(orchestrator: Any = None) -> DynamicValueGraph:
    """Put the value graph on the container spine, where restraints look for it.

    This organ existed only as a module-level singleton, so
    ``ServiceContainer.get("dynamic_value_graph")`` always returned None — and
    the high-risk-tool gate in ``core/agency/agency_core.py`` treats an absent
    value graph as "the restraint could not run", which is a refusal. The
    result, measured live: EVERY high-risk shard tool (python_sandbox,
    shell_executor, file_operations) was permanently refused with a CRITICAL
    degradation on each attempt, while the graph itself was healthy and being
    used by mind_tick through the accessor. Fail-closed was working exactly as
    designed on a restraint that was never missing — only unregistered.
    """

    from core.runtime.service_registry import (
        get_runtime_service,
        register_runtime_service,
    )

    existing = get_runtime_service("dynamic_value_graph", default=None)
    if isinstance(existing, DynamicValueGraph):
        return existing
    graph = get_dynamic_value_graph()
    register_runtime_service(
        "dynamic_value_graph",
        graph,
        owner="core/adaptation/dynamic_value_graph.py",
        registered_by="register_dynamic_value_graph",
    )
    return graph
