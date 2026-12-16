"""core/discovery/frontier_discovery_engine.py — the Frontier Discovery Engine (FDE).

The hard, honest truth this module is built around: a 32B/72B local model's *raw*
per-token reasoning has a fixed ceiling no wrapper can raise. What CAN exceed
frontier is **system-level** reasoning — inference-time search plus *sound
verification* — and the only kind of "new information" that is non-hallucinated is
information a verifier or a real feedback loop can prove or kill. So the engine that
actually invents (rather than confabulates) is a falsification immune system:

    propose a falsifiable conjecture → formalize it into a checkable object →
    falsify it HARD (exact computation / exhaustive residue check / verifier) →
    keep only survivors → check they are genuinely novel → commit the survivors
    into the causal belief substrate; and when no verifier can engage, file the
    claim as labeled CONJECTURE and NEVER assert it as fact.

That last clause is the whole game. Every output carries an :class:`EpistemicStatus`:

* ``PROVEN``     — a verifier checked it *exhaustively/deductively* and it holds.
* ``SUPPORTED``  — it survived N exact falsification trials; empirically supported,
                   explicitly **not** a proof (one counterexample would refute it).
* ``CONJECTURE`` — coherent and falsifiable, but unverified / no verifier engaged.
                   Surfaced with the experiment that would refute it; never asserted.
* ``REFUTED``    — a counterexample was found.

The sound backbone needs no LLM and therefore cannot hallucinate: it searches a space
of candidate integer laws (modular identities via exhaustive residue checking — a real
proof; integer-sequence closed forms via the bounded GA in
:mod:`core.discovery.evolver`) and keeps only what survives exact verification. An LLM,
when wired, only *proposes* candidates into the same gate — it never gets to assert.

Causal integration (not an island): survivors are committed to
:func:`core.cognition.scientific_engine.get_scientific_engine` — which opens an
Outcome-Ledger receipt and writes a confidence-weighted belief into ``world_state`` —
and emit a discovery receipt. The engine is reachable two ways at runtime: the
autonomous loop ticks :meth:`run_discovery_cycle` during idle windows (live, bounded,
sleep-aware), and the response lane calls :meth:`assess_claim` so a user's "is it true
that for all n …" is answered by exact falsification, status-labeled, not guessed.

Everything is bounded (wall-clock + candidate caps), governed (an optional Will/
constitution veto and a safety allowlist), and fail-open: a degraded organ downgrades
the result's status, it never fabricates one.
"""
from __future__ import annotations

import itertools
import logging
import random
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

from core.runtime.errors import record_degradation
from core.runtime.sqlite_support import connecting

if TYPE_CHECKING:
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.floor_polynomial_congruence import FixedPolynomialDivisor

logger = logging.getLogger("Aura.FrontierDiscovery")

# A predicate over a single integer case; True == the law holds for that case.
Predicate = Callable[[int], bool]
PropositionIdentity = tuple[str, str]
_RESIDUE_CHECK_REVISION = 1
_DISCOVERY_SCHEMA_REVISION = 2


class EpistemicStatus(str, Enum):
    PROVEN = "proven"          # exhaustively / deductively verified
    SUPPORTED = "supported"    # survived N exact trials; NOT a proof
    CONJECTURE = "conjecture"  # falsifiable but unverified / no verifier engaged
    REFUTED = "refuted"        # a counterexample was found

    @property
    def is_assertable(self) -> bool:
        """Only PROVEN may be stated as fact. SUPPORTED is hedged, the rest never asserted."""
        return self is EpistemicStatus.PROVEN


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass
class FalsificationOutcome:
    status: EpistemicStatus
    trials: int
    exhaustive: bool
    counterexample: int | dict[str, int] | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ResidueCandidate:
    statement: str
    formal: str
    predicate: Predicate
    cases: Sequence[int]
    plan: str
    proof: FalsificationOutcome | None = None


CandidateFamily = tuple[str, Iterable[ResidueCandidate]]


@lru_cache(maxsize=16)
def _integer_polynomial(expression: str) -> tuple[OpenFloorProgram | None, FixedPolynomialDivisor | None]:
    from core.cognition.floor_polynomial_congruence import fixed_polynomial_divisor
    from core.cognition.the_floor_she_stands_on import _Meter
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    program = compile_open_integer_expression(expression.replace("^", "**"), scope=("n",))
    fixed = fixed_polynomial_divisor(program, meter=_Meter(50_000, integer_bits=12_000)) if program is not None else None
    return program, fixed


def _polynomial_candidate(
    statement: str, formal: str, modulus: int, program: OpenFloorProgram, fixed: FixedPolynomialDivisor | None,
) -> ResidueCandidate:
    from core.cognition.the_floor_she_stands_on import run

    def predicate(n: int) -> bool:
        return run(program.code, (n,)) % modulus == 0

    if fixed is None:
        return ResidueCandidate(statement, formal, predicate, range(modulus), f"checking all residues mod {modulus}")
    witness = fixed.counterexample(modulus)
    outcome = (
        FalsificationOutcome(EpistemicStatus.PROVEN, fixed.checked, True)
        if witness is None else FalsificationOutcome(EpistemicStatus.REFUTED, fixed.checked, True, witness[0])
    )
    plan = f"the exact fixed divisor {fixed.divisor} on the integer lattice"
    return ResidueCandidate(statement, formal, predicate, range(modulus), plan, outcome)


@dataclass
class Conjecture:
    statement: str
    domain: str
    formal_form: str
    status: EpistemicStatus
    confidence: float
    trials: int = 0
    exhaustive: bool = False
    counterexample: int | dict[str, int] | None = None
    novelty: float = 1.0
    provenance: str = "structured"
    falsification_plan: str = ""
    committed: bool = False
    receipt_id: Optional[str] = None
    created_at: float = field(default_factory=lambda: time.time())

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement": self.statement,
            "domain": self.domain,
            "formal_form": self.formal_form,
            "status": self.status.value,
            "confidence": round(self.confidence, 4),
            "trials": self.trials,
            "exhaustive": self.exhaustive,
            "counterexample": self.counterexample,
            "novelty": round(self.novelty, 4),
            "provenance": self.provenance,
            "falsification_plan": self.falsification_plan,
            "committed": self.committed,
            "receipt_id": self.receipt_id,
        }


@dataclass
class DiscoveryReport:
    started_at: float
    finished_at: float
    candidates_examined: int
    proven: list[Conjecture] = field(default_factory=list)
    supported: list[Conjecture] = field(default_factory=list)
    refuted: int = 0
    not_novel: int = 0
    committed: int = 0
    budget_s: float = 0.0
    notes: list[str] = field(default_factory=list)
    known_refutations: int = 0
    unresolved: int = 0
    commitments_recovered: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.finished_at - self.started_at, 3),
            "candidates_examined": self.candidates_examined,
            "proven": [c.to_dict() for c in self.proven],
            "supported": [c.to_dict() for c in self.supported],
            "refuted": self.refuted,
            "not_novel": self.not_novel,
            "known_refutations": self.known_refutations,
            "unresolved": self.unresolved,
            "commitments_recovered": self.commitments_recovered,
            "committed": self.committed,
            "budget_s": self.budget_s,
            "notes": self.notes[:12],
        }


# ---------------------------------------------------------------------------
# Exact falsifier — the hard gate.
# ---------------------------------------------------------------------------
class ExactFalsifier:
    """Falsify a conjecture by exact computation. Never approximates a verdict."""

    def __init__(self, *, default_trials: int = 200) -> None:
        self._default_trials = int(default_trials)

    def test(
        self,
        predicate: Predicate,
        cases: Sequence[int],
        *,
        exhaustive: bool,
    ) -> FalsificationOutcome:
        """Run ``predicate`` over ``cases``; the first failure refutes the conjecture.

        ``exhaustive=True`` means ``cases`` is the *entire* domain that determines the
        claim (e.g. a full residue system mod m for a polynomial congruence). Surviving
        an exhaustive sweep is a genuine proof → PROVEN. Surviving a finite sample of an
        infinite domain is only SUPPORTED.
        """
        trials = 0
        for case in cases:
            trials += 1
            try:
                holds = predicate(int(case))
            except (ArithmeticError, ValueError, TypeError) as exc:
                record_degradation("frontier_falsifier_predicate", exc, severity="debug")
                return FalsificationOutcome(EpistemicStatus.CONJECTURE, trials - 1, exhaustive,
                                            detail="predicate evaluation did not establish a verdict")
            if type(holds) is not bool:
                return FalsificationOutcome(EpistemicStatus.CONJECTURE, trials - 1, exhaustive,
                                            detail="predicate evaluation did not return a truth value")
            if holds is False:
                return FalsificationOutcome(
                    status=EpistemicStatus.REFUTED,
                    trials=trials,
                    exhaustive=exhaustive,
                    counterexample=int(case),
                    detail=f"counterexample at n={int(case)}",
                )
        if trials == 0:
            return FalsificationOutcome(EpistemicStatus.CONJECTURE, 0, exhaustive, detail="no cases tested")
        status = EpistemicStatus.PROVEN if exhaustive else EpistemicStatus.SUPPORTED
        return FalsificationOutcome(status=status, trials=trials, exhaustive=exhaustive)


# ---------------------------------------------------------------------------
# The engine.
# ---------------------------------------------------------------------------
class FrontierDiscoveryEngine:
    """Closed generate→falsify→novelty→commit loop over verifiable conjecture domains."""

    SERVICE_NAME = "frontier_discovery_engine"

    # Domains the engine is allowed to assert/commit about — a safety allowlist.
    _ALLOWED_DOMAINS = frozenset(
        {"modular_identity", "polynomial_divisibility", "integer_sequence", "user_claim"}
    )

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        generate_fn: Optional[Callable[[str, float], Any]] = None,
        will_decide_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
        scientific_engine: Any = None,
        novelty: Any = None,
        seed: int = 0xF20D,
        max_candidates: int = 400,
        default_max_time_s: float = 8.0,
        sample_trials: int = 200,
        commit_enabled: bool = True,
    ) -> None:
        self._generate_fn = generate_fn
        self._will_decide_fn = will_decide_fn
        self._sci = scientific_engine  # injectable for tests; else lazy global
        self._rng = random.Random(seed)
        self._max_candidates = int(max_candidates)
        self._default_max_time_s = float(default_max_time_s)
        self._falsifier = ExactFalsifier(default_trials=sample_trials)
        self._sample_trials = int(sample_trials)
        self._commit_enabled = bool(commit_enabled)
        self._lock = threading.RLock()
        self._last_recovery: PropositionIdentity | None = None

        # Novelty: an embedding archive so a rediscovery of a known law is not
        # re-announced as new. In-memory by default (mirrors the rest of Aura).
        if novelty is None:
            try:
                from core.unknowns.novelty_archive import NoveltyArchive

                novelty = NoveltyArchive(novelty_threshold=0.20)
            except (ImportError, RuntimeError, ValueError) as exc:
                record_degradation("frontier_novelty_init", exc, severity="debug")
                novelty = None
        self._novelty = novelty

        # Bounded GA over SafeExpression for integer-sequence closed forms.
        try:
            from core.discovery.evolver import ExpressionEvolver

            self._evolver = ExpressionEvolver(
                seed=seed ^ 0x5EED, population_size=48, elite_size=8, emit_receipts=False
            )
        except (ImportError, RuntimeError, ValueError) as exc:
            record_degradation("frontier_evolver_init", exc, severity="debug")
            self._evolver = None

        # Knowledge base of accumulated discoveries (dedup + recall across sessions).
        if db_path is None:
            try:
                from core.config import config

                db_path = str(config.paths.home_dir / "data/frontier_discoveries.db")
            except (ImportError, AttributeError, RuntimeError) as exc:
                record_degradation("frontier_db_path", exc, severity="debug")
                db_path = "./aura_frontier_discoveries.db"
        self._db_path = db_path
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ── knowledge-base persistence ────────────────────────────────────────
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        try:
            with connecting(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if version < _DISCOVERY_SCHEMA_REVISION:
                    self._upgrade_discoveries(conn)
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS frontier_refutations (
                        domain TEXT NOT NULL,
                        formal_form TEXT NOT NULL,
                        verifier_revision INTEGER NOT NULL,
                        counterexample INTEGER NOT NULL,
                        trials INTEGER NOT NULL,
                        PRIMARY KEY (domain, formal_form, verifier_revision)
                    )"""
                )
                conn.commit()
        except (sqlite3.Error, OSError) as exc:
            record_degradation("frontier_schema", exc)

    @staticmethod
    def _upgrade_discoveries(conn: sqlite3.Connection) -> None:
        # A display sentence is not an identity. The owner may ask about
        # the same formula that an autonomous pass later proves, and the
        # scope that authorized each observation must survive independently.
        legacy = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='discoveries'",
        ).fetchone()
        if legacy:
            conn.execute("ALTER TABLE discoveries RENAME TO discoveries_v1")
        conn.execute(
            """CREATE TABLE discoveries (
                id TEXT PRIMARY KEY,
                statement TEXT NOT NULL,
                domain TEXT NOT NULL,
                formal_form TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence REAL NOT NULL,
                trials INTEGER NOT NULL,
                exhaustive INTEGER NOT NULL,
                provenance TEXT NOT NULL,
                receipt_id TEXT,
                created_at REAL NOT NULL,
                UNIQUE(domain, formal_form, statement)
            )"""
        )
        if legacy:
            columns = ("id, statement, domain, formal_form, status, confidence, trials, "
                       "exhaustive, provenance, receipt_id, created_at")
            conn.execute(f"INSERT INTO discoveries ({columns}) SELECT {columns} FROM discoveries_v1")
            conn.execute("DROP TABLE discoveries_v1")
        conn.execute(f"PRAGMA user_version={_DISCOVERY_SCHEMA_REVISION}")

    def _persist(self, c: Conjecture) -> bool:
        try:
            with connecting(self._connect()) as conn:
                conn.execute(
                    """INSERT INTO discoveries
                       (id, statement, domain, formal_form, status, confidence, trials,
                        exhaustive, provenance, receipt_id, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(domain, formal_form, statement) DO UPDATE SET
                           status=excluded.status, confidence=excluded.confidence, trials=excluded.trials,
                           exhaustive=excluded.exhaustive, provenance=excluded.provenance
                       WHERE excluded.status='proven' AND excluded.exhaustive=1
                           AND (discoveries.status<>'proven' OR discoveries.exhaustive=0)
                           AND discoveries.receipt_id IS NULL""",
                    (
                        f"disc-{uuid.uuid4().hex[:10]}", c.statement, c.domain, c.formal_form,
                        c.status.value, c.confidence, c.trials, int(c.exhaustive),
                        c.provenance, c.receipt_id, c.created_at,
                    ),
                )
                if c.receipt_id is not None:
                    conn.execute(
                        "UPDATE discoveries SET receipt_id=? WHERE statement=? AND domain=? AND formal_form=? "
                        "AND status=? AND receipt_id IS NULL",
                        (c.receipt_id, c.statement, c.domain, c.formal_form, c.status.value),
                    )
                row = conn.execute(
                    "SELECT receipt_id FROM discoveries "
                    "WHERE statement=? AND domain=? AND formal_form=? AND status=?",
                    (c.statement, c.domain, c.formal_form, c.status.value),
                ).fetchone()
                conn.commit()
                if row is None:
                    return False
                c.receipt_id = row[0]
                return True
        except (sqlite3.Error, OSError) as exc:
            record_degradation("frontier_persist", exc)
            return False

    def _discovery_history(self) -> tuple[dict[PropositionIdentity, bool], set[PropositionIdentity]] | None:
        """Read the completed frontier once, including results of earlier processes."""
        try:
            with connecting(self._connect()) as conn:
                retained = {
                    (domain, formal): committed for domain, formal, committed in conn.execute(
                        "SELECT domain, formal_form, MAX(receipt_id IS NOT NULL) "
                        "FROM discoveries WHERE status = 'proven' GROUP BY domain, formal_form"
                    )
                }
                refuted = set(conn.execute(
                    "SELECT domain, formal_form FROM frontier_refutations WHERE verifier_revision=?",
                    (_RESIDUE_CHECK_REVISION,),
                ))
        except (sqlite3.Error, OSError) as exc:
            record_degradation("frontier_discovery_history", exc, severity="warning")
            return None
        return retained, refuted

    def _keep_refutations(self, checked: list[tuple[str, str, int, int, int]]) -> None:
        if not checked:
            return
        try:
            with connecting(self._connect()) as conn:
                conn.executemany(
                    """INSERT OR IGNORE INTO frontier_refutations
                       (domain, formal_form, verifier_revision, counterexample, trials) VALUES (?, ?, ?, ?, ?)""",
                    checked,
                )
                conn.commit()
        except (sqlite3.Error, OSError) as exc:
            record_degradation("frontier_refutations", exc, severity="warning")

    def knowledge(self, *, limit: int = 50) -> list[dict[str, Any]]:
        try:
            with connecting(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT statement, domain, status, confidence, trials, exhaustive, provenance "
                    "FROM discoveries ORDER BY created_at DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [
                {
                    "statement": r[0], "domain": r[1], "status": r[2], "confidence": r[3],
                    "trials": r[4], "exhaustive": bool(r[5]), "provenance": r[6],
                }
                for r in rows
            ]
        except (sqlite3.Error, OSError) as exc:
            record_degradation("frontier_knowledge", exc, severity="debug")
            return []

    # ── candidate generators (sound, LLM-free) ────────────────────────────
    def _modular_identity_candidates(self) -> Iterable[ResidueCandidate]:
        """Yield candidate congruences n**k ≡ n (mod m).

        Every modulus shares the same fixed divisor and measured points for a given power.
        """
        for k in range(2, 10):
            program, fixed = _integer_polynomial(f"n^{k} - n")
            if program is None:
                continue
            for m in range(2, 61):
                statement = f"For every integer n, n^{k} ≡ n (mod {m})."
                formal = f"(n**{k} - n) % {m} == 0  ∀ n"
                yield _polynomial_candidate(statement, formal, m, program, fixed)

    def _polynomial_divisibility_candidates(self) -> Iterable[ResidueCandidate]:
        """Share one lattice computation across the moduli for each polynomial."""
        for label in ("n^3 - n", "n^2 - n", "n^5 - n", "n^2 + n"):
            program, fixed = _integer_polynomial(label)
            if program is None:
                continue
            for m in range(2, 31):
                statement = f"For every integer n, {m} divides {label}."
                formal = f"({label}) % {m} == 0  ∀ n"
                yield _polynomial_candidate(statement, formal, m, program, fixed)

    def _check_candidate(self, domain: str, candidate: ResidueCandidate) -> Conjecture:
        outcome = candidate.proof
        if outcome is None:
            outcome = self._falsifier.test(candidate.predicate, candidate.cases, exhaustive=True)
        return self._from_falsification(
            outcome, statement=candidate.statement, formal_form=candidate.formal, domain=domain,
            provenance="structured", falsification_plan=candidate.plan,
        )

    # ── the closed loop ────────────────────────────────────────────────────
    def _evaluate_candidate(
        self,
        *,
        statement: str,
        formal_form: str,
        predicate: Predicate,
        cases: Sequence[int],
        exhaustive: bool,
        domain: str,
        provenance: str,
        falsification_plan: str,
    ) -> Conjecture:
        outcome = self._falsifier.test(predicate, cases, exhaustive=exhaustive)
        return self._from_falsification(
            outcome, statement=statement, formal_form=formal_form, domain=domain,
            provenance=provenance, falsification_plan=falsification_plan,
        )

    def _from_falsification(
        self, outcome: FalsificationOutcome, *, statement: str, formal_form: str,
        domain: str, provenance: str, falsification_plan: str,
    ) -> Conjecture:
        novelty = 1.0
        if self._novelty is not None and outcome.status in (EpistemicStatus.PROVEN, EpistemicStatus.SUPPORTED):
            try:
                novelty = float(self._novelty.novelty(statement))
            except (RuntimeError, AttributeError, TypeError, ValueError):
                novelty = 1.0
        # Confidence is bounded by epistemic status: PROVEN may be high, SUPPORTED is
        # capped (it is not a proof), REFUTED/CONJECTURE are low.
        if outcome.status is EpistemicStatus.PROVEN:
            confidence = 0.97
        elif outcome.status is EpistemicStatus.SUPPORTED:
            confidence = min(0.85, 0.5 + 0.02 * outcome.trials)
        elif outcome.status is EpistemicStatus.REFUTED:
            confidence = 0.99  # we are confident it is FALSE
        else:
            confidence = 0.2
        return Conjecture(
            statement=statement,
            domain=domain,
            formal_form=formal_form,
            status=outcome.status,
            confidence=confidence,
            trials=outcome.trials,
            exhaustive=outcome.exhaustive,
            counterexample=outcome.counterexample,
            novelty=novelty,
            provenance=provenance,
            falsification_plan=falsification_plan,
        )

    def run_discovery_cycle(self, *, max_time_s: Optional[float] = None) -> DiscoveryReport:
        """One bounded discovery pass over the sound generators. Idle-loop entrypoint.

        Wall-clock and candidate-count bounded (no unbounded runs). Survivors that are
        PROVEN/SUPPORTED and novel are committed into the causal belief substrate.
        """
        with self._lock:
            return self._run_discovery_cycle(max_time_s)

    def _run_discovery_cycle(self, max_time_s: float | None) -> DiscoveryReport:
        start = time.monotonic()
        budget = max(1.0, float(max_time_s if max_time_s is not None else self._default_max_time_s))
        deadline = start + budget
        report = DiscoveryReport(started_at=time.time(), finished_at=0.0, candidates_examined=0, budget_s=budget)

        generators = [
            ("modular_identity", self._modular_identity_candidates()),
            ("polynomial_divisibility", self._polynomial_divisibility_candidates()),
        ]
        history = self._discovery_history()
        if history is None:
            report.notes.append("history_unavailable")
        else:
            self._advance_frontier(generators, history, deadline, report)
        report.finished_at = time.time()
        self._emit_metric("frontier_discovery_cycle_total")
        logger.info(
            "[FrontierDiscovery] cycle examined=%d proven=%d supported=%d refuted=%d committed=%d "
            "recovered=%d known=%d known_refutations=%d unresolved=%d in %.2fs (%s)",
            report.candidates_examined, len(report.proven), len(report.supported), report.refuted, report.committed,
            report.commitments_recovered, report.not_novel, report.known_refutations, report.unresolved,
            report.finished_at - report.started_at, ", ".join(report.notes) or "frontier exhausted",
        )
        return report

    def _advance_frontier(
        self, generators: Sequence[CandidateFamily],
        history: tuple[dict[PropositionIdentity, bool], set[PropositionIdentity]],
        deadline: float, report: DiscoveryReport,
    ) -> None:
        retained, refuted = history
        newly_refuted = []
        pending = {}
        rounds = itertools.zip_longest(*(generator for _, generator in generators))
        frontier = (
            (domain, item) for batch in rounds
            for (domain, _), item in zip(generators, batch, strict=True) if item is not None
        )
        for domain, candidate in frontier:
            if time.monotonic() >= deadline:
                report.notes.append("budget_reached")
                break
            key = domain, candidate.formal
            if key in retained:
                report.not_novel += 1
                if self._commit_enabled and not retained[key]:
                    pending[key] = candidate
                continue
            if key in refuted:
                report.known_refutations += 1
                continue
            if report.candidates_examined >= self._max_candidates:
                report.notes.append("budget_reached")
                break
            report.candidates_examined += 1
            c = self._check_candidate(domain, candidate)
            if c.status is EpistemicStatus.REFUTED and c.counterexample is not None:
                report.refuted += 1
                refuted.add(key)
                if type(c.counterexample) is int:
                    newly_refuted.append((*key, _RESIDUE_CHECK_REVISION, c.counterexample, c.trials))
            elif c.status in (EpistemicStatus.PROVEN, EpistemicStatus.SUPPORTED):
                self._record_discovery(c, report)
                retained[key] = c.committed
            else:
                report.unresolved += 1
        self._keep_refutations(newly_refuted)
        if pending and time.monotonic() < deadline:
            key = min(pending, key=lambda item: (self._last_recovery is not None and item <= self._last_recovery, item))
            self._last_recovery = key
            checked = self._check_candidate(key[0], pending[key])
            if self._governance_ok(checked) and self._commit_to_mind(checked):
                report.commitments_recovered += 1

    def _is_novel_and_record(self, c: Conjecture) -> bool:
        try:
            return bool(self._novelty.add_if_novel(c.statement, metadata={"domain": c.domain}))
        except (RuntimeError, AttributeError, TypeError, ValueError):
            return True

    def _record_discovery(self, c: Conjecture, report: DiscoveryReport) -> None:
        if c.status is EpistemicStatus.PROVEN:
            report.proven.append(c)
            self._emit_metric("frontier_discovery_proven_total")
        else:
            report.supported.append(c)
            self._emit_metric("frontier_discovery_supported_total")
        if not self._persist(c):
            if "proof_storage_unavailable" not in report.notes:
                report.notes.append("proof_storage_unavailable")
            return
        if self._commit_enabled and self._governance_ok(c) and self._commit_to_mind(c):
            report.committed += 1

    # ── governance ─────────────────────────────────────────────────────────
    def _governance_ok(self, c: Conjecture) -> bool:
        """Only assertable knowledge in an allowed domain may be committed as belief.

        A declared Will/constitution gate must explicitly approve the proven claim.
        """
        if c.domain not in self._ALLOWED_DOMAINS:
            return False
        if c.status is not EpistemicStatus.PROVEN or not c.exhaustive:
            return False
        if self._will_decide_fn is None:
            return True
        try:
            decision = self._will_decide_fn(c.to_dict())
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("frontier_will_decide", exc, severity="warning")
            return False
        approved = decision.get("approved") is True if isinstance(decision, dict) else decision is True
        if not approved:
            logger.info("[FrontierDiscovery] governance vetoed commit of: %s", c.statement[:80])
        return approved

    # ── causal commit into the mind ─────────────────────────────────────────
    def _scientific_engine(self) -> Any:
        if self._sci is None:
            try:
                from core.cognition.scientific_engine import get_scientific_engine

                self._sci = get_scientific_engine()
            except (ImportError, RuntimeError, AttributeError) as exc:
                record_degradation("frontier_sci_engine", exc, severity="debug")
                self._sci = None
        return self._sci

    def _commit_to_mind(self, c: Conjecture) -> bool:
        """Fold a survivor into Aura's beliefs via the ScientificEngine + a receipt.

        The scientific engine settles the verifier's observation. A structural
        proof establishes the proposition for the full declared domain.
        Samples remain in the discovery record with their tested coverage.
        """
        if c.status is not EpistemicStatus.PROVEN or not c.exhaustive:
            return False
        sci = self._scientific_engine()
        if sci is None:
            return False
        try:
            experiment = sci.record_verified_observation(
                c.statement, prior_confidence=c.confidence, note=f"frontier_discovery:{c.domain}",
            )
            if not experiment:
                return False
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError, sqlite3.Error) as exc:
            record_degradation("frontier_commit_sci", exc, severity="warning")
            return False
        c.receipt_id = self._emit_discovery_receipt(c, experiment) or experiment
        c.committed = self._persist(c) and c.receipt_id is not None
        return c.committed

    def _emit_discovery_receipt(self, c: Conjecture, experiment: str) -> Optional[str]:
        try:
            from core.runtime.receipts import StateMutationReceipt, get_receipt_store

            receipt = get_receipt_store().emit(
                StateMutationReceipt(
                    cause="frontier_discovery.commit",
                    domain=c.domain,
                    key=c.statement[:120],
                    metadata={
                        "status": c.status.value,
                        "formal_form": c.formal_form,
                        "confidence": round(c.confidence, 4),
                        "trials": c.trials,
                        "exhaustive": c.exhaustive,
                        "provenance": c.provenance,
                        "experiment_receipt_id": experiment,
                    },
                )
            )
            return getattr(receipt, "receipt_id", None)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("frontier_receipt", exc, severity="debug")
            return None

    def _emit_metric(self, counter: str) -> None:
        try:
            from core.observability.metrics import get_metrics

            get_metrics().increment_counter(counter)
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); the reading is missing from the record",
                "get_metrics",
                type(exc).__name__,
                exc,
            )

    # ── integer-sequence law discovery (GA, SUPPORTED-only) ─────────────────
    def discover_sequence_law(self, sequence: Sequence[int]) -> Optional[Conjecture]:
        """Search for a closed form a_n = f(n) reproducing every given term.

        Uses the bounded GA over :class:`SafeExpression`, framing examples as
        ``(n, 0, a_n)``. A closed form matching all given terms is genuine evidence, but
        finite data can never prove a formula for *all* n — so the strongest honest label
        is SUPPORTED (matches all known terms), never PROVEN.
        """
        seq = [int(x) for x in sequence]
        if self._evolver is None or len(seq) < 5:
            return None
        examples = [(i, 0, seq[i]) for i in range(len(seq))]
        try:
            result = self._evolver.evolve(examples, generations=24, target_label="sequence_law")
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("frontier_sequence_law", exc, severity="debug")
            return None
        if not result.perfect:
            return None  # did not reproduce every term — no honest law to report
        # SafeExpression frames the search over (a, b); here a==n (the index) and b==0.
        # Relabel for an honest, readable closed form in terms of n.
        formula = re.sub(r"\bb\b", "0", re.sub(r"\ba\b", "n", result.best_str))
        statement = f"The sequence {seq[:8]}{'…' if len(seq) > 8 else ''} matches a_n = {formula} for all {len(seq)} given terms."
        c = Conjecture(
            statement=statement,
            domain="integer_sequence",
            formal_form=f"a_n = {formula}",
            status=EpistemicStatus.SUPPORTED,
            confidence=min(0.85, 0.45 + 0.04 * len(seq)),
            trials=len(seq),
            exhaustive=False,
            novelty=1.0,
            provenance="evolver",
            falsification_plan="provide a further term that breaks the formula",
        )
        if self._novelty is not None:
            self._is_novel_and_record(c)
        self._persist(c)
        return c

    # ── response-lane: sound check of a user's claim ────────────────────────
    def assess_claim(self, claim: str) -> dict[str, Any]:
        """Sound-check a natural-language claim; return a status-labeled verdict.

        A complete integer divisibility claim is passed to the metered Floor.
        Its polynomial proof checks only points that determine the congruence.
        """
        text = str(claim or "").strip()
        from core.reasoning.integer_divisibility import integer_divisibility_question, parse_integer_divisibility

        legacy = parse_integer_divisibility(text)
        declared = None if legacy is not None else integer_divisibility_question(text)
        if legacy is None and declared is None:
            c = Conjecture(
                statement=text or "(empty claim)",
                domain="user_claim",
                formal_form="",
                status=EpistemicStatus.CONJECTURE,
                confidence=0.15,
                provenance="user",
                falsification_plan="I could not reduce this to an exact check. State it as an integer "
                                   "divisibility/congruence (e.g. 'n^5 - n is divisible by 30') and I can prove or refute it.",
            )
            return {"verdict": c.to_dict(), "rendered": self.render(c)}

        from core.cognition.floor_polynomial_congruence import (
            PolynomialCongruence,
            prove_polynomial_divisibility,
        )
        from core.cognition.the_floor_she_stands_on import _Meter
        from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

        if legacy is not None:
            expr, m, formal, statement = legacy
            scope = ("n",)
        else:
            expr, m, scope = declared
            names = ", ".join(scope)
            formal = f"({expr}) % {m} == 0  ∀ {names}"
            statement = f"For every integer assignment to {names}, {m} divides {expr}."
        program = compile_open_integer_expression(expr.replace("^", "**"), scope=scope)
        check = (prove_polynomial_divisibility(program, m, meter=_Meter(50_000, integer_bits=12_000))
                 if program is not None else PolynomialCongruence("unresolved", 0))
        status = {"proved": EpistemicStatus.PROVEN, "refuted": EpistemicStatus.REFUTED,
                  "unresolved": EpistemicStatus.CONJECTURE}[check.status]
        assignment = dict(check.counterexample)
        witness = assignment.get("n") if scope == ("n",) else assignment or None
        outcome = FalsificationOutcome(status, check.checked, check.status == "proved", witness)
        method = "a complete polynomial divisibility proof"
        if check.status == "proved":
            method = ("the exact divisors of the independent factors" if check.proof_method == "independent_product"
                      else "the Floor's exact Newton basis for integer polynomial divisibility")
        c = self._from_falsification(
            outcome, statement=statement, formal_form=formal, domain="user_claim", provenance="user",
            falsification_plan=method,
        )
        if c.status is EpistemicStatus.PROVEN and self._commit_enabled:
            with self._lock:
                if self._persist(c):
                    c.committed = c.receipt_id is not None
                    if not c.committed and self._governance_ok(c):
                        self._commit_to_mind(c)
        return {"verdict": c.to_dict(), "rendered": self.render(c)}

    # ── the assertion gate (anti-hallucination) ─────────────────────────────
    @staticmethod
    def render(c: Conjecture) -> str:
        """Phrase a conjecture honestly for its epistemic status. CONJECTURE is never asserted."""
        if c.status is EpistemicStatus.PROVEN:
            return f"✓ Proven: {c.statement} Verified exhaustively ({c.falsification_plan or f'{c.trials} cases'})."
        if c.status is EpistemicStatus.SUPPORTED:
            return (
                f"Empirically supported (NOT a proof): {c.statement} It held for all "
                f"{c.trials} tested cases; a single counterexample would refute it."
            )
        if c.status is EpistemicStatus.REFUTED:
            witness = c.counterexample
            position = ", ".join(f"{axis}={value}" for axis, value in witness.items()) if isinstance(witness, dict) else f"n={witness}"
            return f"✗ Refuted: {c.statement} Counterexample at {position}."
        return (
            f"Conjecture — unverified, I am not asserting this: {c.statement} "
            f"It would be settled by {c.falsification_plan or 'an exact check I could not construct here'}."
        )

    # ── introspection ───────────────────────────────────────────────────────
    def stats(self) -> dict[str, Any]:
        try:
            with connecting(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT status, COUNT(*) FROM discoveries GROUP BY status"
                ).fetchall()
            by_status = {r[0]: r[1] for r in rows}
        except (sqlite3.Error, OSError):
            by_status = {}
        return {
            "service": self.SERVICE_NAME,
            "db_path": self._db_path,
            "by_status": by_status,
            "novelty_archive_size": len(self._novelty) if self._novelty is not None else 0,
            "commit_enabled": self._commit_enabled,
            "evolver_available": self._evolver is not None,
        }


# ---------------------------------------------------------------------------
# Module singleton + best-effort container registration (matches the other engines).
# ---------------------------------------------------------------------------
_engine: Optional[FrontierDiscoveryEngine] = None
_engine_lock = threading.Lock()


def get_frontier_discovery_engine(**kwargs: Any) -> FrontierDiscoveryEngine:
    """Process-wide singleton. First caller may pass construction kwargs."""
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = FrontierDiscoveryEngine(**kwargs)
    # Every call, not only the first. Registration used to happen beside
    # construction, so a container that was cleared afterwards lost the
    # service name for the rest of the process while the engine itself went
    # on existing — every lookup failing on an object that was right there.
    # The register is a no-op when the name is already held.
    _register_in_container(_engine)
    return _engine


def _register_in_container(engine: FrontierDiscoveryEngine) -> None:
    """Make the engine discoverable as a live service, if the container is open."""
    try:
        from core.container import ServiceContainer

        if ServiceContainer.has(FrontierDiscoveryEngine.SERVICE_NAME):
            return
        register_instance = getattr(ServiceContainer, "register_instance", None)
        if callable(register_instance):
            register_instance(
                FrontierDiscoveryEngine.SERVICE_NAME, engine,
                required=False, registered_by="frontier_discovery_engine",
            )
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        record_degradation("frontier_container_register", exc, severity="debug")
