"""
core/consciousness/agency_comparator.py
========================================
EFFERENCE COPY + COMPARATOR MODEL FOR GENUINE SENSE OF AGENCY

Implements the forward-model comparator from motor control theory
(Wolpert, Ghahramani & Jordan 1995; Frith 2005) adapted for cognitive agency.

At each autonomous action:
  1. The system emits an EFFERENCE COPY — a prediction of what the world
     will look like after the action completes.
  2. When the action completes, the ACTUAL outcome is compared to the
     prediction.
  3. The delta is decomposed into:
       - SELF-CAUSED: the portion explained by the system's own action
         (small delta = high agency, the action did what was predicted)
       - WORLD-CAUSED: the unexplained residual (environment changed
         independently, or the action had unintended effects)
  4. An AUTHORSHIP TRACE records the attribution and its confidence.

The running agency score (0-1) reflects how much recent action was
self-authored. High agency = system's forward model is accurate,
its actions produce predicted outcomes.  Low agency = environment
is unpredictable or the system's models are poorly calibrated.

Integration points:
  - ExecutiveAuthority.promote_next_initiative() -> emit_efference()
  - ExecutiveAuthority.complete_current_objective() -> compare_and_attribute()
  - ConversationalDynamicsPhase -> context injection
  - ContextAssembler -> personhood_context block
"""

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.AgencyComparator")


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class EfferenceCopy:
    """
    The system's prediction of what the world state will look like
    after an action is taken.  This is the efference copy — the
    "motor command" projected forward through the forward model.
    """
    layer: str                              # Which subsystem generated this (e.g. "executive_authority")
    predicted_state: Dict[str, Any]         # Key-value predictions about the expected outcome
    emitted_at: float = field(default_factory=lambda: time.time())
    action_goal: str = ""                   # The goal that triggered this prediction
    action_source: str = ""                 # Source subsystem of the action

    action_id: str = ""

    @property
    def age_s(self) -> float:
        return time.time() - self.emitted_at


@dataclass
class AuthorshipTrace:
    """
    The result of comparing an efference copy to the actual outcome.
    Decomposes the prediction error into self-caused vs world-caused.
    """
    layer: str                              # Which subsystem
    predicted_state: Dict[str, Any]         # What was expected
    actual_state: Dict[str, Any]            # What actually happened
    delta: Dict[str, float]                 # Per-key absolute error
    total_error: float                      # Sum of all deltas
    self_caused_fraction: float             # 0-1: how much was self-authored
    world_caused_fraction: float            # 0-1: how much was world-caused
    agency_confidence: float                # 0-1: confidence in the attribution
    action_goal: str = ""
    action_source: str = ""
    timestamp: float = field(default_factory=lambda: time.time())

    @property
    def is_high_agency(self) -> bool:
        """The system authored most of the outcome."""
        return self.self_caused_fraction > 0.6

    @property
    def attribution_label(self) -> str:
        if self.agency_confidence == 0:
            return "no comparable prediction"
        if self.self_caused_fraction > 0.8:
            return "strongly self-authored"
        elif self.self_caused_fraction > 0.6:
            return "mostly self-authored"
        elif self.self_caused_fraction > 0.4:
            return "mixed attribution"
        elif self.self_caused_fraction > 0.2:
            return "mostly world-caused"
        else:
            return "strongly world-caused"


# ── Agency Comparator ─────────────────────────────────────────────────────────

class AgencyComparator:
    """
    Forward-model comparator for sense of agency.

    Maintains a ring buffer of AuthorshipTraces and computes a running
    agency score reflecting how accurately the system's predictions
    match outcomes.
    """

    def __init__(self, max_traces: int = 100):
        self._traces: deque[AuthorshipTrace] = deque(maxlen=max_traces)
        self._pending_efferences: dict[tuple[str, str, str], EfferenceCopy] = {}
        self._pending_lock = checked_lock("agency_comparator.predictions")
        self._total_emissions: int = 0
        self._total_comparisons: int = 0
        logger.info("AgencyComparator initialized (buffer=%d)", max_traces)

    # ── Efference Emission ────────────────────────────────────────────────────

    def emit_efference(
        self,
        layer: str,
        predicted_state: dict,
        *,
        action_goal: str = "",
        action_source: str = "",
        action_id: str = "",
    ) -> EfferenceCopy:
        """
        Emit an efference copy — the system's prediction of the expected
        outcome of an action about to be taken.

        Call this when an initiative is PROMOTED (before execution).

        Args:
            layer: Subsystem generating the action (e.g. "executive_authority")
            predicted_state: Key-value predictions about expected outcome.
                             Keys should be measurable quantities:
                               - "valence_delta": expected mood change
                               - "goal_completed": expected to succeed (0/1)
                               - "hedonic_gain": expected hedonic reward
                               - "user_engagement": expected user response
                               - "closure_change": expected closure delta
            action_goal: The goal text driving this action
            action_source: The source subsystem

        Returns:
            The EfferenceCopy (also stored internally for later comparison)
        """
        copy = EfferenceCopy(
            layer=layer,
            predicted_state=dict(predicted_state),
            action_goal=action_goal,
            action_source=action_source,
            action_id=action_id,
        )

        key = (layer, self._goal_key(action_goal), action_id)
        with self._pending_lock:
            self._pending_efferences[key] = copy
            self._total_emissions += 1
            self._prune_stale_efferences()

        logger.debug(
            "AgencyComparator: efference emitted for '%s' (layer=%s, %d predictions)",
            action_goal[:60], layer, len(predicted_state),
        )
        return copy

    # ── Compare and Attribute ─────────────────────────────────────────────────

    def retire_prediction(self, *, action_goal: str, layer: str, action_id: str = "") -> None:
        """Release a prediction when its owner stops without a measured outcome."""
        with self._pending_lock:
            self._pending_efferences.pop((layer, self._goal_key(action_goal), action_id), None)

    def compare_and_attribute(
        self,
        efference: Optional[EfferenceCopy],
        actual_state: dict,
        *,
        action_goal: str = "",
        layer: str | None = None,
        action_id: str = "",
    ) -> AuthorshipTrace:
        """
        Compare an efference copy to the actual outcome and attribute
        the delta as self-caused vs world-caused.

        If no efference is provided, attempts to look up a pending one
        by action_goal.

        The attribution logic:
          - Small prediction error -> high self-caused fraction
            (the system's forward model was accurate, meaning the outcome
             was caused by the system's action as predicted)
          - Large prediction error -> high world-caused fraction
            (unexpected things happened, suggesting external forces)
          - Confidence is higher when more prediction keys were available

        Args:
            efference: The efference copy to compare against (or None to auto-lookup)
            actual_state: The actual outcome state (same keys as predicted_state)
            action_goal: The goal text (used for lookup if efference is None)

        Returns:
            AuthorshipTrace with the attribution result
        """
        with self._pending_lock:
            if efference is None:
                goal = self._goal_key(action_goal)
                if layer is not None:
                    efference = self._pending_efferences.pop((layer, goal, action_id), None)
                else:
                    matches = [key for key in self._pending_efferences if key[1] == goal and (not action_id or key[2] == action_id)]
                    if len(matches) == 1:
                        efference = self._pending_efferences.pop(matches[0])
            else:
                key = (efference.layer, self._goal_key(efference.action_goal), efference.action_id)
                if self._pending_efferences.get(key) is efference:
                    del self._pending_efferences[key]

        if efference is None:
            # No prediction was made — we can't attribute agency
            # Record a low-confidence mixed trace
            trace = AuthorshipTrace(
                layer="unknown",
                predicted_state={},
                actual_state=dict(actual_state),
                delta={},
                total_error=0.0,
                self_caused_fraction=0.5,
                world_caused_fraction=0.5,
                agency_confidence=0.0,
                action_goal=action_goal[:300],
                action_source="",
            )
            self._traces.append(trace)
            self._total_comparisons += 1
            return trace

        predicted = efference.predicted_state
        delta: dict[str, float] = {}
        for key in predicted.keys() & actual_state.keys():
            try:
                error = abs(float(predicted[key]) - float(actual_state[key]))
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(error):
                delta[key] = error

        total_error = sum(delta.values())
        self_caused = 0.5
        if delta:
            agreement = math.exp(-5.0 * (total_error / len(delta)))
            self_caused = agreement / (math.exp(-1.5) + agreement)
        world_caused = 1.0 - self_caused
        key_coverage = len(delta) / max(len(predicted.keys() | actual_state.keys()), 1)
        age_penalty = max(0.0, min(1.0, efference.age_s / 300.0))
        agency_confidence = key_coverage * (1.0 - 0.5 * age_penalty)

        trace = AuthorshipTrace(
            layer=efference.layer,
            predicted_state=dict(predicted),
            actual_state=dict(actual_state),
            delta=delta,
            total_error=round(total_error, 6),
            self_caused_fraction=round(self_caused, 4),
            world_caused_fraction=round(world_caused, 4),
            agency_confidence=round(agency_confidence, 4),
            action_goal=efference.action_goal[:300],
            action_source=efference.action_source,
        )

        self._traces.append(trace)
        self._total_comparisons += 1

        logger.debug(
            "AgencyComparator: trace for '%s': self=%.2f world=%.2f conf=%.2f err=%.4f (%s)",
            efference.action_goal[:50],
            self_caused, world_caused, agency_confidence,
            total_error, trace.attribution_label,
        )
        return trace

    # ── Query Interface ───────────────────────────────────────────────────────

    def get_recent_traces(self, limit: int = 10) -> List[AuthorshipTrace]:
        """Return the most recent authorship traces."""
        traces = list(self._traces)
        return traces[-limit:]

    def agency_reading(self, *, max_age_s: float | None = None) -> float | None:
        """The agency score when there is something to read, else None: no trace yet, or every trace decayed.

        ``get_agency_score`` answers 0.5 in both cases, which a reader cannot tell from a measured even split.
        """
        return self._weighted_agency(max_age_s)

    def get_agency_score(self) -> float:
        """
        Compute a running agency score (0-1) from recent traces.

        This is a confidence-weighted average of self_caused_fraction
        across recent traces. Higher = more self-authored action.
        Returns 0.5 (neutral) if no traces exist.
        """
        measured = self._weighted_agency(None)
        return 0.5 if measured is None else measured

    def _weighted_agency(self, max_age_s: float | None) -> float | None:
        # Use the last 20 traces, weighted by confidence and recency
        recent = list(self._traces)[-20:]
        now = time.time()
        weighted_sum = 0.0
        weight_total = 0.0

        for trace in recent:
            # Recency weight: exponential decay over 5 minutes
            age = now - trace.timestamp
            if (not math.isfinite(age) or age < 0 or (max_age_s is not None and age > max_age_s)
                    or not 0 < trace.agency_confidence <= 1 or not 0 <= trace.self_caused_fraction <= 1):
                continue
            recency_weight = math.exp(-age / 300.0)
            w = trace.agency_confidence * recency_weight
            weighted_sum += trace.self_caused_fraction * w
            weight_total += w

        if weight_total < 1e-10:
            return None

        return round(min(1.0, max(0.0, weighted_sum / weight_total)), 4)

    def get_pending_count(self) -> int:
        """Number of efference copies awaiting comparison."""
        return len(self._pending_efferences)

    def get_status(self) -> Dict[str, Any]:
        """Full status for diagnostics."""
        return {
            "agency_score": self.get_agency_score(),
            "total_traces": len(self._traces),
            "pending_efferences": len(self._pending_efferences),
            "total_emissions": self._total_emissions,
            "total_comparisons": self._total_comparisons,
            "recent_attribution": (
                self._traces[-1].attribution_label if self._traces else "no data"
            ),
        }

    def get_context_block(self) -> str:
        """
        Generate a context block for LLM injection.
        Describes the system's current sense of agency.
        """
        score = self.agency_reading()
        n_traces = len(self._traces)

        if score is None:
            return ""

        # Characterize the agency state
        if score > 0.75:
            agency_feel = "strong sense of agency — actions produce predicted outcomes"
        elif score > 0.55:
            agency_feel = "moderate agency — actions mostly land as intended"
        elif score > 0.4:
            agency_feel = "mixed agency — outcomes partially surprising"
        elif score > 0.25:
            agency_feel = "low agreement between predicted and observed outcomes"
        else:
            agency_feel = "minimal agency — outcomes are largely unpredicted"

        # Last trace detail
        last = self._traces[-1]
        last_detail = (
            f"Last action: {len(last.delta)} comparable observations; "
            f"prediction error {last.total_error:.3g}."
            if last.delta else "Last action: no comparable prediction."
        )

        return (
            f"## SENSE OF AGENCY\n"
            f"Agency score: {score:.2f} — {agency_feel}\n"
            f"{last_detail}\n"
            f"Traces: {n_traces} | Pending predictions: {self.get_pending_count()}"
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _goal_key(self, goal: str) -> str:
        """Normalize a goal string into a lookup key."""
        return " ".join(str(goal or "").strip().lower().split())

    def _prune_stale_efferences(self, max_age_s: float = 600.0) -> None:
        """Remove efference copies older than max_age_s."""
        now = time.time()
        stale_keys = [
            k for k, v in self._pending_efferences.items()
            if (now - v.emitted_at) > max_age_s
        ]
        for k in stale_keys:
            self._pending_efferences.pop(k, None)
        if stale_keys:
            logger.debug("AgencyComparator: pruned %d stale efferences", len(stale_keys))


# ── Singleton ─────────────────────────────────────────────────────────────────

_instance: Optional[AgencyComparator] = None


def peek_agency_comparator() -> AgencyComparator | None:
    """The comparator if one exists; never builds one."""
    return _instance


def get_agency_comparator() -> AgencyComparator:
    """Get or create the singleton AgencyComparator."""
    global _instance
    if _instance is None:
        _instance = AgencyComparator()
    return _instance
