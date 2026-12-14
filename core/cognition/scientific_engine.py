"""Scientific engine — hypothesis → experiment → belief update, as a real causal loop.

The critique asked for a scientific engine that forms hypotheses, runs experiments, and
updates beliefs from the result — not a prompt that *talks about* doing science. The way to
make it causal rather than an island is to reuse machinery that already exists: an
experiment here is literally an Outcome-Ledger receipt. Forming a hypothesis commits an
*expected* observable; running the experiment opens a receipt with that expectation;
observing the result resolves the receipt (so the ledger computes expected-vs-observed and
assigns credit), and the same observation drives a Bayesian-flavored confidence update on
the belief.

    h = engine.form_hypothesis("retrying flaky tool fixes it", predicted="success_rate",
                               expected=0.8, prior_confidence=0.5)
    receipt = engine.run_experiment(h)
    engine.observe(h, observed=0.9, experiment_id=receipt, require_experiment=True)

Hypotheses persist in SQLite, so an experiment opened in one session can be observed and
fold into beliefs in another — a genuinely long-horizon inquiry loop. Confidence updates
are best-effort pushed to whatever belief sink the runtime exposes, so the conclusions are
visible to the rest of cognition, not trapped here.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from core.config import config
from core.runtime.errors import record_degradation
from core.runtime.sqlite_support import connecting

if TYPE_CHECKING:
    from core.cognition.outcome_ledger import OutcomeReceipt

logger = logging.getLogger("Cognition.ScientificEngine")

_HYPOTHESES = (
    "SELECT hypothesis_id, claim, predicted_observable, expected, confidence, status, "
    "trials, supports, created_at, updated_at, receipt_id, evidence_json FROM hypotheses"
)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass
class Hypothesis:
    hypothesis_id: str
    claim: str
    predicted_observable: str
    expected: float
    confidence: float
    status: str = "open"            # open | supported | refuted | inconclusive
    trials: int = 0
    supports: int = 0
    created_at: float = field(default_factory=lambda: time.time())
    updated_at: float = field(default_factory=lambda: time.time())
    receipt_id: Optional[str] = None
    evidence: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "claim": self.claim,
            "predicted_observable": self.predicted_observable,
            "expected": self.expected,
            "confidence": self.confidence,
            "status": self.status,
            "trials": self.trials,
            "supports": self.supports,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "receipt_id": self.receipt_id,
            "evidence": self.evidence,
        }


class ScientificEngine:
    """Forms hypotheses, runs experiments (as ledger receipts), and revises beliefs."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        *,
        learning_rate: float = 0.4,
        support_threshold: float = 0.15,
    ) -> None:
        self._db_path = db_path or str(config.paths.home_dir / "data/scientific_engine.db")
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._lr = learning_rate
        self._support_threshold = support_threshold  # |error| below this counts as support
        self._cache: Dict[str, Hypothesis] = {}
        self._init_schema()
        self._load()

    # ── persistence ──────────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        try:
            with connecting(self._connect()) as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS hypotheses (
                        hypothesis_id TEXT PRIMARY KEY,
                        claim TEXT NOT NULL,
                        predicted_observable TEXT NOT NULL,
                        expected REAL NOT NULL,
                        confidence REAL NOT NULL,
                        status TEXT NOT NULL,
                        trials INTEGER NOT NULL,
                        supports INTEGER NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        receipt_id TEXT,
                        evidence_json TEXT
                    )"""
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS applied_experiments (receipt_id TEXT PRIMARY KEY)"
                )
                conn.commit()
        except (sqlite3.Error, OSError) as e:
            record_degradation("scientific_engine", e)

    def _persist(self, h: Hypothesis, *, schema_checked: bool = False) -> None:
        try:
            with connecting(self._connect()) as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO hypotheses
                       (hypothesis_id, claim, predicted_observable, expected, confidence, status,
                        trials, supports, created_at, updated_at, receipt_id, evidence_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        h.hypothesis_id, h.claim, h.predicted_observable, h.expected, h.confidence,
                        h.status, h.trials, h.supports, h.created_at, h.updated_at, h.receipt_id,
                        json.dumps(h.evidence[-50:]),
                    ),
                )
                conn.commit()
        except sqlite3.OperationalError as e:
            # The table was made when this engine was built, and the file can go
            # while the engine lives: a restore that rewinds the run's state
            # removes a database an arm created. Made again once, then written.
            if not schema_checked and "no such table" in str(e):
                self._init_schema()
                self._persist(h, schema_checked=True)
                return
            record_degradation("scientific_engine", e)
        except (sqlite3.Error, OSError) as e:
            record_degradation("scientific_engine", e)

    @staticmethod
    def _hypothesis(row: tuple) -> Hypothesis:
        return Hypothesis(
            hypothesis_id=row[0], claim=row[1], predicted_observable=row[2], expected=row[3],
            confidence=row[4], status=row[5], trials=row[6], supports=row[7], created_at=row[8],
            updated_at=row[9], receipt_id=row[10], evidence=json.loads(row[11] or "[]"),
        )

    def _load(self) -> None:
        try:
            with connecting(self._connect()) as conn:
                for row in conn.execute(_HYPOTHESES):
                    h = self._hypothesis(row)
                    self._cache[h.hypothesis_id] = h
        except (sqlite3.Error, OSError, ValueError) as e:
            record_degradation("scientific_engine", e)

    # ── the inquiry loop ──────────────────────────────────────────────────

    def form_hypothesis(
        self,
        claim: str,
        *,
        predicted_observable: str,
        expected: float,
        prior_confidence: float = 0.5,
    ) -> str:
        """State a falsifiable claim: an observable and its expected value."""
        h = Hypothesis(
            hypothesis_id=f"hyp-{uuid.uuid4().hex[:10]}",
            claim=claim,
            predicted_observable=predicted_observable,
            expected=_clamp(float(expected)),
            confidence=_clamp(float(prior_confidence)),
        )
        with self._lock:
            self._cache[h.hypothesis_id] = h
            self._persist(h)
        return h.hypothesis_id

    def run_experiment(self, hypothesis_id: str, *, horizon_s: float = 3600.0) -> Optional[str]:
        """Open and retain one independently measurable prediction."""
        h = self.get(hypothesis_id)
        if h is None:
            return None
        try:
            from core.cognition.outcome_ledger import CreditSource, get_outcome_ledger

            receipt_id = get_outcome_ledger().open(
                action=f"experiment:{h.claim}", expected=h.expected,
                sources=[CreditSource("hypothesis", h.hypothesis_id, 1.0)],
                category="experiment", horizon_s=horizon_s, collapse_window_s=0,
                context={"predicted_observable": h.predicted_observable, "hypothesis_id": h.hypothesis_id},
            )
            with self._lock, connecting(self._connect()) as conn, conn:
                conn.execute(
                    "UPDATE hypotheses SET receipt_id=?, updated_at=? WHERE hypothesis_id=?",
                    (receipt_id, time.time(), hypothesis_id),
                )
                row = conn.execute(_HYPOTHESES + " WHERE hypothesis_id=?", (hypothesis_id,)).fetchone()
                conn.commit()
                if row is not None:
                    self._cache[hypothesis_id] = self._hypothesis(row)
            return receipt_id if row is not None else None
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError, sqlite3.Error) as exc:
            record_degradation("scientific_engine", exc, action="left the hypothesis without a new experiment")
            return None

    @staticmethod
    def _measure_experiment(
        h: Hypothesis, receipt_id: str, observed: float, note: str,
    ) -> OutcomeReceipt | None:
        from core.cognition.outcome_ledger import get_outcome_ledger

        ledger = get_outcome_ledger()
        subject = ("experiment", f"experiment:{h.claim}")
        source = ("hypothesis", h.hypothesis_id)
        measurement = ledger.resolve(
            receipt_id, observed, note=note or "scientific observation",
            expected_subject=subject, expected_source=source,
        )
        if measurement is not None:
            return measurement
        # The process may have stopped after settlement but before updating
        # the belief. Recover only measurements tagged with the new custody
        # scheme. Older settlements may already have updated the belief.
        retained = ledger.measured_observation(receipt_id, expected_subject=subject, expected_source=source)
        if (retained is not None and retained.context.get("hypothesis_id") == h.hypothesis_id
                and retained.observed == observed):
            return retained
        return None

    def record_verified_observation(self, claim: str, *, prior_confidence: float, note: str) -> str | None:
        """Project one exact verifier observation, including after an interrupted projection."""
        from core.cognition.outcome_ledger import get_outcome_ledger

        with self._lock:
            with connecting(self._connect()) as conn:
                row = conn.execute(
                    _HYPOTHESES + " WHERE claim=? AND predicted_observable=? AND expected=? "
                    "ORDER BY updated_at DESC LIMIT 1",
                    (claim, "verifier_holds", 1.0),
                ).fetchone()
            if row is None:
                hypothesis_id = self.form_hypothesis(
                    claim, predicted_observable="verifier_holds", expected=1.0, prior_confidence=prior_confidence,
                )
                experiment = None
            else:
                hypothesis = self._hypothesis(row)
                hypothesis_id, experiment = hypothesis.hypothesis_id, hypothesis.receipt_id
                self._cache[hypothesis_id] = hypothesis
            if experiment:
                if self.observe(hypothesis_id, 1.0, note=note, experiment_id=experiment) is not None:
                    return experiment
                if row is not None and hypothesis.trials:
                    return self._link_legacy_verifier_observation(hypothesis, experiment, note)
                if get_outcome_ledger().receipt_status(experiment) == "pending":
                    return None
            experiment = self.run_experiment(hypothesis_id)
            if experiment and self.observe(hypothesis_id, 1.0, note=note, experiment_id=experiment) is not None:
                return experiment
        return None

    def _link_legacy_verifier_observation(self, h: Hypothesis, experiment: str, note: str) -> str | None:
        """Attach a matching historical receipt to its existing observation without applying it again."""
        from core.cognition.outcome_ledger import get_outcome_ledger

        if h.trials != 1 or h.supports != 1 or len(h.evidence) != 1:
            return None
        saved, = h.evidence
        if (saved.get("receipt_id") not in (None, experiment) or saved.get("observed") != 1.0
                or saved.get("note") != note):
            return None
        receipt = get_outcome_ledger().measured_observation(
            experiment, expected_subject=("experiment", f"experiment:{h.claim}"),
            expected_source=("hypothesis", h.hypothesis_id),
        )
        if (receipt is None or receipt.observed != 1.0 or receipt.expected != h.expected
                or receipt.context.get("predicted_observable") != h.predicted_observable
                or receipt.context.get("notes") != [note]):
            return None
        if saved.get("receipt_id") == experiment:
            return experiment
        evidence = [{**saved, "receipt_id": experiment}]
        with connecting(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT evidence_json FROM hypotheses WHERE hypothesis_id=? AND receipt_id=? AND trials=1",
                (h.hypothesis_id, experiment),
            ).fetchone()
            if row is None or json.loads(row[0] or "[]") != h.evidence:
                return None
            conn.execute("UPDATE hypotheses SET evidence_json=? WHERE hypothesis_id=?",
                         (json.dumps(evidence), h.hypothesis_id))
            conn.execute("INSERT OR IGNORE INTO applied_experiments VALUES (?)", (experiment,))
        h.evidence = evidence
        return experiment

    def observe(
        self, hypothesis_id: str, observed: float, *, note: str = "",
        experiment_id: str | None = None, require_experiment: bool = False,
    ) -> Optional[Hypothesis]:
        """Apply a measured observation once per experiment, including after restart."""
        if isinstance(observed, bool) or not isinstance(observed, Real) or not 0 <= observed <= 1:
            raise ValueError("scientific observation must be a number in [0, 1]")
        observed = float(observed)
        try:
            with connecting(self._connect()) as conn:
                row = conn.execute(_HYPOTHESES + " WHERE hypothesis_id=?", (hypothesis_id,)).fetchone()
            if row is None:
                return None
            h = self._hypothesis(row)
            receipt_id = experiment_id if experiment_id is not None else h.receipt_id
            measurement = None
            if receipt_id:
                measurement = self._measure_experiment(h, receipt_id, observed, note)
                if measurement is None:
                    return None
            elif require_experiment or experiment_id is not None:
                return None
            current, applied = self._apply_observation(hypothesis_id, observed, note, measurement)
        except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError, sqlite3.Error) as exc:
            record_degradation("scientific_engine", exc, action="left the evidence available for another observation")
            return None
        if applied and current is not None:
            self._publish_belief(current)
        return current

    def _apply_observation(
        self, hypothesis_id: str, observed: float, note: str, measurement: OutcomeReceipt | None,
    ) -> tuple[Hypothesis | None, bool]:
        with self._lock, connecting(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(_HYPOTHESES + " WHERE hypothesis_id=?", (hypothesis_id,)).fetchone()
            if row is None:
                return None, False
            h = self._hypothesis(row)
            if measurement is not None:
                applied = conn.execute(
                    "INSERT OR IGNORE INTO applied_experiments VALUES (?)", (measurement.receipt_id,),
                )
                if applied.rowcount == 0:
                    self._cache[hypothesis_id] = h
                    return h, False
            elif h.receipt_id is not None:
                return None, False  # An experiment opened while this observation was being admitted.
            self._update_belief(h, observed, note, measurement)
            conn.execute(
                "UPDATE hypotheses SET confidence=?, status=?, trials=?, supports=?, updated_at=?, evidence_json=? "
                "WHERE hypothesis_id=?",
                (h.confidence, h.status, h.trials, h.supports, h.updated_at,
                 json.dumps(h.evidence[-50:]), hypothesis_id),
            )
            conn.commit()
            self._cache[hypothesis_id] = h
            return h, True

    def _update_belief(
        self, h: Hypothesis, observed: float, note: str, measurement: OutcomeReceipt | None,
    ) -> None:
        error = abs(observed - h.expected)
        is_support = error <= self._support_threshold
        signal = 1.0 - 2.0 * error
        old_conf = h.confidence
        h.confidence = _clamp(h.confidence + self._lr * signal * (1.0 - h.confidence if signal > 0 else h.confidence))
        h.trials += 1
        if is_support:
            h.supports += 1
        h.evidence.append({
            "observed": observed, "expected": h.expected, "error": round(error, 4),
            "signal": round(signal, 4), "conf_before": round(old_conf, 4),
            "conf_after": round(h.confidence, 4), "at": measurement.resolved_at if measurement else time.time(),
            "note": note, **({"receipt_id": measurement.receipt_id} if measurement else {}),
        })
        if h.trials >= 3:
            rate = h.supports / h.trials
            if rate >= 0.66 and h.confidence >= 0.6:
                h.status = "supported"
            elif rate <= 0.34 and h.confidence <= 0.4:
                h.status = "refuted"
            else:
                h.status = "inconclusive"
        h.updated_at = time.time()

    def _publish_belief(self, h: Hypothesis) -> None:
        """Best-effort push of the revised belief to whatever belief sink the runtime exposes."""
        try:
            from core.runtime.service_registry import get_runtime_service

            ws = get_runtime_service("world_state", default=None)
            if ws is not None and hasattr(ws, "set_belief"):
                ws.set_belief(
                    f"hypothesis:{h.claim}",
                    {"status": h.status, "expected": h.expected},
                    confidence=h.confidence,
                    source="scientific_engine",
                )
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError) as e:
            record_degradation("scientific_engine", e, severity="debug")

    # ── readout ──────────────────────────────────────────────────────────

    def get(self, hypothesis_id: str) -> Optional[Hypothesis]:
        with self._lock:
            return self._cache.get(hypothesis_id)

    def belief(self, hypothesis_id: str) -> Optional[float]:
        h = self.get(hypothesis_id)
        return None if h is None else h.confidence

    def supported(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [h.as_dict() for h in self._cache.values() if h.status == "supported"]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            by_status: Dict[str, int] = {}
            for h in self._cache.values():
                by_status[h.status] = by_status.get(h.status, 0) + 1
            return {
                "total": len(self._cache),
                "by_status": by_status,
                "db_path": self._db_path,
            }


_engine: Optional[ScientificEngine] = None
_engine_lock = threading.Lock()


def get_scientific_engine() -> ScientificEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = ScientificEngine()
    return _engine
