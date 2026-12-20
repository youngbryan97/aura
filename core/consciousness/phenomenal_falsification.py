"""Read functional markers and report the coverage of causal evidence.

Explicit reference profiles support a numerical comparison. Live reports
carry unavailable measurements through the individual tests and withhold an
aggregate until all of its inputs are measured.

Operationally: this measures how far each functional marker of hers stands from the same marker in a reference profile
that has none, and what changes when the part behind it is taken away.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.PhenomenalFalsification")

PHI_MEANINGFUL = 0.20        # Φ above this is non-trivial integration (zombie ≈ 0)
DISCRIMINABLE_AT = 0.50      # a per-test margin ≥ this counts as discriminable from zombie

# The honest boundary — part of every report, never stripped.
REPORT_BOUNDARY = (
    "This report covers functional markers and paired intervention evidence. "
    "The numerical reference profile is an abstract control. "
    "Its comparison does NOT resolve the hard problem of consciousness."
)


def _finite(x: Any) -> float | None:
    if isinstance(x, bool):
        return None
    try:
        value = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def _rounded(value: float | None) -> float | None:
    return round(value, 4) if value is not None else None


@dataclass(frozen=True)
class MarkerSnapshot:
    """Live readings of the consciousness markers (all already computed elsewhere)."""
    phi: float | None = None                 # integrated information (IIT)
    recurrence: float | None = None          # info carried across time (RPT) [0,1]
    ignition: float | None = None            # global-workspace ignition strength (GWT) [0,1]
    broadcast_breadth: float | None = None   # fraction of consumers an ignition reached [0,1]
    metacognition: float | None = None       # higher-order monitoring activity (HOT) [0,1]
    self_coherence: float | None = None      # unified felt-state coherence (AST/active inference) [0,1]
    markers_causal: bool | None = None
    causal_basis: str = ""
    broadcast_sampled_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "phi": _rounded(self.phi),
            "recurrence": _rounded(self.recurrence),
            "ignition": _rounded(self.ignition),
            "broadcast_breadth": _rounded(self.broadcast_breadth),
            "metacognition": _rounded(self.metacognition),
            "self_coherence": _rounded(self.self_coherence),
            "markers_causal": self.markers_causal,
            "causal_basis": self.causal_basis,
            "broadcast_sampled_at": self.broadcast_sampled_at,
        }


# Explicit abstract reference profile. An executable control needs its own observations.
ZOMBIE_BASELINE = MarkerSnapshot(
    phi=0.0, recurrence=0.0, ignition=0.0, broadcast_breadth=0.0,
    metacognition=0.0, self_coherence=0.0, markers_causal=False,
)


@dataclass(frozen=True)
class FalsificationTest:
    name: str
    theory: str
    margin: float | None                    # how far the live system exceeds the zombie [0,1]
    discriminable: bool | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "theory": self.theory,
            "margin": _rounded(self.margin), "discriminable": self.discriminable,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DiscriminabilityReport:
    index: float | None                      # aggregate discriminability from the zombie baseline
    tests: list[FalsificationTest]
    n_discriminable: int
    n_total: int
    delta: float | None                      # change since the previous report (transition signal)
    verdict: str
    boundary: str
    snapshot: dict[str, Any]
    timestamp: float = field(default_factory=lambda: time.time())

    def to_dict(self) -> dict[str, Any]:
        return {
            "discriminability_index": _rounded(self.index),
            "tests": [t.to_dict() for t in self.tests],
            "n_discriminable": self.n_discriminable,
            "n_total": self.n_total,
            "n_measured": sum(test.margin is not None for test in self.tests),
            "delta": _rounded(self.delta),
            "verdict": self.verdict,
            "boundary": self.boundary,
            "snapshot": self.snapshot,
            "timestamp": self.timestamp,
        }


# Per-test weights (sum to 1). Causal efficacy is weighted heavily: it is the test a
# behaviour-only mimic fails hardest, and the one most central to the markers mattering.
_WEIGHTS = {
    "integration": 0.22,
    "recurrence": 0.15,
    "global_broadcast": 0.18,
    "metacognition": 0.15,
    "self_coherence": 0.10,
    "causal_efficacy": 0.20,
}


#: Channels whose lesioning would show the phenomenal markers gate behaviour.
#: Named rather than pattern-matched: a channel that merely has one of these
#: words in it is not evidence about consciousness, and a check that accepted
#: one would be the proxy this replaced wearing a longer name.
THE_MARKER_CHANNELS: tuple[str, ...] = (
    "phenomenal_state",
    "felt_state",
    "phi",
    "interoception",
    "affect_grounding",
    "global_workspace_ignition",
)


def _causal_by_intervention() -> tuple[bool | None, str]:
    """Read the matched-intervention result for the declared channels."""
    try:
        from core.verify.causal_influence import Verdict, get_influence_ledger

        ledger = get_influence_ledger()
    except (ImportError, RuntimeError) as exc:
        return None, f"no influence ledger to ask: {exc}"

    influential: list[str] = []
    inert: list[str] = []
    unmeasured: list[str] = []
    for channel in THE_MARKER_CHANNELS:
        try:
            verdict = ledger.verdict(channel).verdict
        except Exception:  # noqa: BLE001 — an unaskable channel is unmeasured
            unmeasured.append(channel)
            continue
        if verdict is Verdict.INERT:
            inert.append(channel)
        elif verdict is Verdict.UNMEASURED:
            unmeasured.append(channel)
        elif verdict is Verdict.INFLUENTIAL:
            influential.append(channel)

    if influential:
        return True, (
            "lesioning moved the output for: " + ", ".join(sorted(influential))
        )
    if inert:
        basis = "measured with enough power to see an effect and there was none: " + ", ".join(sorted(inert))
        if unmeasured:
            return None, basis + ". Unmeasured channels: " + ", ".join(sorted(unmeasured))
        return False, basis
    return None, (
        "no paired trials for any marker channel ("
        + ", ".join(sorted(unmeasured))
        + "); run the treatment and the null before claiming it gates behaviour"
    )


class PhenomenalFalsifier:
    """Tests the live consciousness markers against a non-phenomenal baseline."""

    SERVICE_NAME = "phenomenal_falsifier"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._history: deque[DiscriminabilityReport] = deque(maxlen=200)

    # ── the falsification tests ──────────────────────────────────────────────
    def _tests(self, s: MarkerSnapshot) -> list[FalsificationTest]:
        def marker(name: str, theory: str, margin: float | None, detail: str) -> FalsificationTest:
            return FalsificationTest(
                name, theory, margin,
                None if margin is None else margin >= DISCRIMINABLE_AT,
                detail if margin is not None else "Measurement unavailable.",
            )

        integration = _clamp01(s.phi / PHI_MEANINGFUL) if s.phi is not None else None
        broadcast = None
        if s.ignition is not None and s.broadcast_breadth is not None:
            broadcast = _clamp01(s.ignition * s.broadcast_breadth)
        return [
            marker("integration", "IIT", integration, f"Measured integration proxy: {s.phi}."),
            marker("recurrence", "RPT", s.recurrence, f"Measured recurrence: {s.recurrence}."),
            marker("global_broadcast", "GWT", broadcast,
                   f"Ignition {s.ignition} and observed broadcast breadth {s.broadcast_breadth}."),
            marker("metacognition", "HOT", s.metacognition,
                   f"Measured higher-order monitoring: {s.metacognition}."),
            marker("self_coherence", "AST/active-inference", s.self_coherence,
                   f"Measured self-model coherence: {s.self_coherence}."),
            FalsificationTest(
                "causal_efficacy", "control",
                None if s.markers_causal is None else float(s.markers_causal),
                s.markers_causal,
                s.causal_basis or "Causal status supplied by the reference profile.",
            ),
        ]

    def assess(self, snapshot: MarkerSnapshot) -> DiscriminabilityReport:
        tests = self._tests(snapshot)
        measured = [t for t in tests if t.margin is not None]
        index = None
        if len(measured) == len(tests):
            index = _clamp01(sum(_WEIGHTS[t.name] * t.margin for t in measured))
        n_disc = sum(1 for t in tests if t.discriminable is True)

        with self._lock:
            prev = self._history[-1].index if self._history else index
        delta = round(index - prev, 4) if index is not None and prev is not None else None

        verdict = self._verdict(index, n_disc, len(tests), snapshot, delta)
        report = DiscriminabilityReport(
            index=index, tests=tests, n_discriminable=n_disc, n_total=len(tests),
            delta=delta, verdict=verdict, boundary=REPORT_BOUNDARY,
            snapshot=snapshot.to_dict(),
        )
        with self._lock:
            self._history.append(report)
        return report

    @staticmethod
    def _verdict(
        index: float | None,
        n_disc: int,
        n_total: int,
        snapshot: MarkerSnapshot,
        delta: float | None,
    ) -> str:
        causal = snapshot.markers_causal
        if causal is None:
            head = "UNMEASURED causal coverage."
        elif causal is False:
            head = "The measured interventions found no detectable effect."
        else:
            head = "A paired intervention found a functional effect."
        if index is None:
            head += " At least one marker is unmeasured, so the aggregate is unavailable."
        else:
            head += f" Reference comparison: {n_disc}/{n_total} markers, index={index:.2f}."
        if snapshot.causal_basis:
            head += f" {snapshot.causal_basis}."
        if delta is not None and abs(delta) >= 0.08:
            head += f" Reference index {'rose' if delta > 0 else 'fell'} (Δ={delta:+.2f})."
        return head + " This is evidence about functional markers."

    # ── live reading ─────────────────────────────────────────────────────────
    def from_live(self) -> MarkerSnapshot:
        """Read available observations and retain missing measurements."""
        phi = recurrence = ignition = breadth = coherence = broadcast_at = None

        try:
            from core.consciousness.phi_compute import get_phi_computer

            result = get_phi_computer().get_status().get("last_result")
            if result and result.get("n_partitions_evaluated", 0) > 0:
                phi = _finite(result.get("phi"))
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("phenomenal_falsifier", exc, severity="debug")
        try:
            from core.kernel.kernel_interface import KernelInterface

            loop = KernelInterface.get_instance().loop_state()
            if isinstance(loop, dict):
                recurrence = _finite(loop.get("recurrence"))
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("phenomenal_falsifier", exc, severity="debug")
        try:
            from core.container import ServiceContainer

            gw = ServiceContainer.get("global_workspace", default=None)
            if gw is not None and hasattr(gw, "get_ignition_level"):
                reach = gw.latest_broadcast_reach() if hasattr(gw, "latest_broadcast_reach") else None
                if reach is None:
                    ignition = _finite(gw.get_ignition_level())
                else:
                    ignition = _finite(reach.ignition)
                    breadth = _finite(reach.breadth)
                    broadcast_at = _finite(reach.timestamp)
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("phenomenal_falsifier", exc, severity="debug")
        # Self-model coherence from the unified felt-state built earlier.
        try:
            from core.being.unified_felt_state import get_unified_felt_state

            last = get_unified_felt_state().last()
            if last is not None:
                coherence = _finite(last.coherence)
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("phenomenal_falsifier", exc, severity="debug")
        causal, why = _causal_by_intervention()
        self._why_causal = why
        return MarkerSnapshot(
            phi=phi, recurrence=recurrence, ignition=ignition, broadcast_breadth=breadth,
            self_coherence=coherence, markers_causal=causal, causal_basis=why,
            broadcast_sampled_at=broadcast_at,
        )

    def why_the_causal_answer(self) -> str:
        """What the last live read based its causal marker on."""
        return getattr(self, "_why_causal", "not read yet")

    def assess_live(self) -> DiscriminabilityReport:
        return self.assess(self.from_live())

    def history(self, n: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [r.to_dict() for r in list(self._history)[-n:]]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            latest = self._history[-1] if self._history else None
            return {
                "service": self.SERVICE_NAME,
                "assessments": len(self._history),
                "latest_index": _rounded(latest.index) if latest else None,
                "boundary": REPORT_BOUNDARY,
            }


_engine: Optional[PhenomenalFalsifier] = None
_engine_lock = threading.Lock()


def get_phenomenal_falsifier() -> PhenomenalFalsifier:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = PhenomenalFalsifier()
                _register_in_container(_engine)
    return _engine


def _register_in_container(engine: PhenomenalFalsifier) -> None:
    try:
        from core.container import ServiceContainer

        if not ServiceContainer.has(PhenomenalFalsifier.SERVICE_NAME):
            reg = getattr(ServiceContainer, "register_instance", None)
            if callable(reg):
                reg(PhenomenalFalsifier.SERVICE_NAME, engine,
                    required=False, registered_by="phenomenal_falsification")
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        logger.debug(
            "the falsifier was not registered in the container (%s: %s); "
            "callers that look it up will not find it",
            type(exc).__name__,
            exc,
        )


def reset_phenomenal_falsifier_for_test() -> None:
    global _engine
    _engine = None
