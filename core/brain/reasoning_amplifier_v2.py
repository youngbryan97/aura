"""Reasoning Amplifier v2 — the mandatory hard-task cognition layer.

For hard tasks Aura should almost never do ``prompt → one generation → answer``. She
should do ``prompt → problem model → N attempts → verification → search/repair →
calibrated answer → receipt``. That is how a local cortex is made to feel
dramatically smarter: not more parameters, but more *time, search and verification*,
and a system that refuses to accept first drafts, unverifiable claims, untested code
or ungrounded plans.

This module is the orchestrator that ties together the organs built around it:

* :mod:`core.brain.verifiers`        — domain truth engines (the hard gate)
* :mod:`core.brain.symbolic_sandbox` — run-and-self-correct code/math
* :mod:`core.brain.calibration_gate` — only assert what survived a check
* :mod:`core.brain.reasoning_memory` — pull failure modes from past episodes

The pipeline is budgeted, cancellable and foreground-aware (a wall-clock deadline and
a sample cap), and every answer carries a :class:`ReasoningReceipt`. It is wired into
the live response path via :mod:`core.brain.reasoning_strategies` so it is causal, not
a shelf ornament.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import wraps
from typing import Any

from core.brain.generation_provenance import attributed_text, generation_metadata_of
from core.brain.live_mind_contract import append_text_mutation
from core.brain.verifiers.base import verifies_answer
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.ReasoningAmplifierV2")

GenerateFn = Callable[[str, float], Awaitable[Any]]


def _enforce_request_wall_clock_budget(method: Callable[..., Awaitable[Any]]):
    """Make ``time_budget_s`` an outer deadline, including cleanup and policy."""

    @wraps(method)
    async def _bounded(self: Any, request: Any) -> Any:
        timeout = max(2.0, float(request.time_budget_s))
        return await asyncio.wait_for(method(self, request), timeout=timeout)

    return _bounded


class ReasoningMode(StrEnum):
    FAST = "fast"        # 1 candidate + calibration (casual / low-stakes)
    NORMAL = "normal"    # 3 candidates + independent verification
    DEEP = "deep"        # up to 9 candidates and executable attempts
    EXTREME = "extreme"  # deeper search with additional time where available
    PROOF = "proof"      # refuse to answer unless verifier-clean


_MODE_BUDGET = {
    ReasoningMode.FAST: 1,
    ReasoningMode.NORMAL: 3,
    ReasoningMode.DEEP: 9,
    ReasoningMode.EXTREME: 9,
    ReasoningMode.PROOF: 9,
}
_TEMPS = [0.2, 0.5, 0.7, 0.9, 1.0, 0.4, 0.6, 0.8, 1.1]
_MAX_SAMPLES = len(_TEMPS)
_MAX_SEED_CANDIDATE_CHARS = 32_768
#: How a receipt says that no second answer was written, because no check of hers could have said it was right.
NO_CHECK_REACHES = "no_check_reaches_this_answer"

# Φ thresholds mirror core.phases.phi_consciousness. Between them, capacity
# scales how much extra depth demand can buy; neither one caps a task's mode.
PHI_DORMANT = 0.05      # at or below: the least capacity for extra depth
PHI_DELIBERATE = 0.55   # at/above: full capacity for extra depth


def _flag_on(name: str, default: str = "1") -> bool:
    return str(os.getenv(name, default)).strip().lower() not in {"0", "false", "off", "no"}


def _clamp01(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# Problem representation — reason from a normalized task model, not raw text.
# ---------------------------------------------------------------------------
@dataclass
class ProblemRepresentation:
    objective: str
    task_type: str
    knowns: list[str] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    required_evidence: list[str] = field(default_factory=list)
    verification_plan: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective[:200],
            "task_type": self.task_type,
            "constraints": self.constraints[:6],
            "verification_plan": self.verification_plan[:6],
        }


from core.brain.reasoning_task_kinds import (  # noqa: E402,F401  (moved; read here by callers and tests)
    _looks_like_a_quantitative_puzzle,
    asks_a_reference_question,
    classify_task_type,
)

_VERIFICATION_PLANS = {
    "code": ["py_compile + AST safety", "ruff static check", "run in symbolic sandbox if assertions present"],
    "math": ["re-check arithmetic exactly", "evaluate with sympy", "run computation in sandbox"],
    "repo_audit": ["confirm every cited path exists", "confirm cited symbols are defined"],
    "architecture": ["require source-span evidence", "confirm cited paths/symbols exist"],
    "factual": ["ground confident claims in supplied evidence", "hedge what cannot be grounded"],
    "planning": ["steps must be actionable", "plan must end with a verification step"],
    "logic": ["make premises explicit", "search for a counterexample", "cross-check the conclusion"],
    "generic": ["check for non-sequiturs", "calibrate confidence to evidence"],
}


def normalize_problem(objective: str, *, task_type: str | None = None, required_evidence: list[str] | None = None) -> ProblemRepresentation:
    """Convert a raw prompt into a structured task model (start from a higher level)."""
    tt = (task_type or classify_task_type(objective)).lower()
    constraints: list[str] = []
    low = objective.lower()
    if "without" in low:
        constraints.append("honor stated 'without' constraint")
    if any(w in low for w in ("must", "only", "exactly", "no ")):
        constraints.append("honor hard constraints in the prompt")
    return ProblemRepresentation(
        objective=str(objective or "").strip(),
        task_type=tt,
        required_evidence=list(required_evidence or []),
        verification_plan=_VERIFICATION_PLANS.get(tt, _VERIFICATION_PLANS["generic"]),
        constraints=constraints,
    )


# ---------------------------------------------------------------------------
# Budget policy — spend compute where it pays.
# ---------------------------------------------------------------------------
class ReasoningBudgetPolicy:
    @staticmethod
    def choose_mode(task_type: str, *, risk_level: str = "normal", explicit: ReasoningMode | None = None) -> ReasoningMode:
        if explicit is not None:
            return explicit
        risk = (risk_level or "normal").lower()
        if risk == "high":
            return ReasoningMode.EXTREME if task_type in {"architecture", "factual", "self_claim", "repo_audit"} else ReasoningMode.DEEP
        if task_type in {"code", "math"}:
            return ReasoningMode.DEEP        # verifier-search until pass or budget
        if task_type in {"repo_audit", "architecture"}:
            return ReasoningMode.DEEP        # evidence-first cross-check
        if task_type in {"planning", "factual"}:
            return ReasoningMode.NORMAL
        return ReasoningMode.NORMAL


# ---------------------------------------------------------------------------
# Request / receipt / answer.
# ---------------------------------------------------------------------------
@dataclass
class AmplificationRequest:
    objective: str
    task_type: str = ""
    risk_level: str = "normal"
    mode: ReasoningMode | None = None
    time_budget_s: float = 30.0
    sample_budget: int | None = None
    # NOTE: clamped via _admit_sample_budget before use — see CP126 bbb356e0.
    required_evidence: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReasoningReceipt:
    mode: str
    strategy_used: str
    task_type: str
    num_candidates: int
    verifiers_run: list[str]
    valid_candidates: int
    winning_candidate_id: int | None
    confidence: float
    agreement: float
    epistemic_status: str
    promotion_authority: str = "none"
    #: verified, contradicted, unsupported, not_applicable, verifier_failed or
    #: timed_out. Only the first is correctness; the receipt names which one
    #: this answer got rather than leaving a reader to infer it from a bool.
    verification_outcome: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    known_failures: list[str] = field(default_factory=list)
    budget_used: dict[str, Any] = field(default_factory=dict)
    fallbacks_used: list[str] = field(default_factory=list)
    guards_applied: list[str] = field(default_factory=list)
    cognitive_operations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "strategy_used": self.strategy_used,
            "task_type": self.task_type,
            "num_candidates": self.num_candidates,
            "verifiers_run": self.verifiers_run,
            "valid_candidates": self.valid_candidates,
            "winning_candidate_id": self.winning_candidate_id,
            "confidence": round(self.confidence, 3),
            "agreement": round(self.agreement, 3),
            "epistemic_status": self.epistemic_status,
            "verification_outcome": self.verification_outcome,
            "promotion_authority": self.promotion_authority,
            "evidence_refs": self.evidence_refs[:6],
            "known_failures": self.known_failures[:6],
            "budget_used": self.budget_used,
            "fallbacks_used": self.fallbacks_used,
            "guards_applied": self.guards_applied[:6],
            # Operations are budget-bounded and form part of scientific resource
            # accounting. Truncating them made receipts unable to reconstruct
            # real sandbox use after the sixth operation.
            "cognitive_operations": [dict(item) for item in self.cognitive_operations],
        }


@dataclass
class AmplifiedAnswer:
    answer: str
    confidence: float
    verified: bool
    calibrated: bool
    receipt: ReasoningReceipt
    generation_metadata: dict[str, Any] = field(default_factory=dict)
    source_answer: str = ""
    text_mutations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "confidence": round(self.confidence, 3),
            "verified": self.verified,
            "calibrated": self.calibrated,
            "receipt": self.receipt.to_dict(),
            "generation_metadata": dict(self.generation_metadata),
            "text_mutations": [dict(item) for item in self.text_mutations],
        }


async def _note_checked_executable_answer(objective: str, answer: Any, context: Any, verdict: Any) -> None:
    """Keep a one-line executable answer only when a verifier reached it."""
    if not ReasoningAmplifierV2._executable_verdict_is_authoritative(verdict):
        return
    text = str(answer or "").strip()
    if not text or "\n" in text or str((context or {}).get("response_contract") or "").strip():
        return
    try:
        from core.learning.examples_she_meets import CHECKED_EXECUTABLE, note_met_async

        await note_met_async(str(objective or ""), text, CHECKED_EXECUTABLE)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("amplifier_v2_examples_she_meets", exc, severity="warning",
                           action="the solved example was not noted for learning in use")


def answer_from_kept_procedures(objective: str, book: Any = None, *, own_book: bool = True) -> AmplifiedAnswer | None:
    """A kept procedure's answer to this request, when one applies; None otherwise.

    A kept procedure is a ``solve`` her model wrote for a kind of problem that
    agreed with every known answer of that kind
    (core/learning/procedures_from_solved_examples.py). It answers only a
    request nearest its kind and as typical of it as the kind's known problems
    are. When none applies, or one raises, or two disagree, the draft goes on
    to the amplifier as before. ``book`` is a caller's book; without one, her
    own is read when ``own_book``. The procedure runs in an OS sandbox child,
    so async callers run this in a thread.
    """
    from core.learning.procedures_from_solved_examples import kept_procedure_book

    started = time.monotonic()
    if book is None and own_book:
        book = kept_procedure_book()
    if book is None:
        return None
    try:
        kept = book.answer(objective)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        record_degradation("amplifier_v2_kept_procedure", exc)
        return None
    return amplified_from_kept_receipt(kept, started=started)


def amplified_from_kept_receipt(kept: dict[str, Any], *, started: float | None = None) -> AmplifiedAnswer | None:
    """The answer a kept-procedure receipt carries, as the amplifier's own answers are carried; None when none."""
    if not kept.get("answer"):
        return None
    started = time.monotonic() if started is None else started
    confidence = float(kept.get("confidence") or 0.0)
    receipt = ReasoningReceipt(
        mode="kept_procedure",
        strategy_used="kept_procedure",
        task_type="kept_procedure",
        num_candidates=0,
        verifiers_run=[],
        valid_candidates=0,
        winning_candidate_id=None,
        confidence=confidence,
        agreement=0.0,
        epistemic_status="kept_procedure",
        promotion_authority="kept_procedure",
        # Checked against the kind's known answers, not against this request.
        verification_outcome="not_applicable",
        budget_used={"samples": 0, "time_s": round(time.monotonic() - started, 3)},
        fallbacks_used=["kept_procedure"],
        cognitive_operations=[kept],
    )
    return AmplifiedAnswer(
        answer=str(kept["answer"]).strip(),
        confidence=confidence,
        verified=False,
        calibrated=False,
        receipt=receipt,
        generation_metadata={
            "response_path": "kept_procedure",
            "surface_control_receipt": {
                "generation_required": False,
                "application_status": "not_applicable_kept_procedure",
                "source": "kept_procedure",
            },
        },
    )


async def _answer_from_native_worker(
    request: AmplificationRequest, *, started: float, deadline: float,
) -> AmplifiedAnswer | None:
    """Use a checked specialist when its input accounts for the whole request."""
    from core.brain.tool_augmented_reasoning import read_equation_request
    from core.cognition.native_problem import work_out_directed_equation, work_out_native_problem
    from core.epistemics.checked_answer import answer_from_calculation, answer_from_specialist

    if request.context.get("response_contract"):
        return None
    source = request.objective
    equation = read_equation_request(source)
    if equation is None and not source.lstrip().startswith("{"):
        # The chat preflight handles direct arithmetic. Recheck the exact
        # question here when this caller has already supplied a draft.
        if not request.context.get("seed_candidates"):
            return None
        evidence = answer_from_calculation(source)
        if evidence is None:
            return None
        backend = "rational arithmetic"
        reading, = evidence.readings
        operation = reading.artifact
    else:
        budget = min(6.0, deadline - time.monotonic())
        if budget <= 0:
            return None
        if equation is None:
            result = await work_out_native_problem(source, within_s=budget)
        else:
            result = await work_out_directed_equation(source, equation, within_s=budget, activity_task="")
        if result is None or not result.complete:
            return None
        evidence = answer_from_specialist(source, result.receipt)
        if evidence is None:
            return None
        backend, operation = result.backend, result.receipt
    return AmplifiedAnswer(
        evidence.answer, confidence=1.0, verified=True, calibrated=False,
        receipt=ReasoningReceipt(
            mode="native", strategy_used="registered_specialist", task_type=request.task_type,
            num_candidates=0, verifiers_run=[backend], valid_candidates=1, winning_candidate_id=None,
            confidence=1.0, agreement=0.0, epistemic_status="verified",
            promotion_authority="checked_verifier", verification_outcome="verified",
            evidence_refs=[reading.digest for reading in evidence.readings],
            budget_used={"samples": 0, "time_s": round(time.monotonic() - started, 3)},
            cognitive_operations=[operation] if operation is not None else [],
        ),
        generation_metadata={
            "response_path": "registered_specialist",
            "model_native_output": False,
            "surface_control_receipt": {
                "generation_required": False,
                "application_status": "not_applicable_checked_specialist",
                "source": "registered_specialist",
            },
        },
    )


def _admit_sample_budget(requested: Any, mode: ReasoningMode) -> int:
    """Resolve a sample budget that is always inside the documented cap.

    CP126 bbb356e0. Only Phi-resolved counts were clamped to _MAX_SAMPLES;
    an explicit ``sample_budget`` was accepted unchanged and handed to the
    batch lane or expanded into that many concurrent serial tasks. Zero fell
    back to the mode default while negatives were coerced to one in some
    paths, so a malformed or
    hostile request could open an unbounded candidate batch.

    One admission point, one rule: a usable positive request is honoured up
    to the cap; anything else takes the mode default.
    """
    default = _MODE_BUDGET[mode]
    if requested is None or isinstance(requested, bool):
        return max(1, min(_MAX_SAMPLES, default))
    try:
        value = int(requested)
    except (TypeError, ValueError):
        return max(1, min(_MAX_SAMPLES, default))
    if value <= 0:
        return max(1, min(_MAX_SAMPLES, default))
    return max(1, min(_MAX_SAMPLES, value))


def _admit_seed_candidates(value: Any, *, limit: int) -> list[str]:
    """Admit prior cognitive results as candidates, never as instructions.

    The canonical RLC may have already spent substantial compute on this exact
    objective. Re-running a disconnected candidate search and discarding that
    result is both wasteful and scientifically the wrong treatment. Seeds are
    bounded answer artifacts: they receive no control authority and must pass
    the same verifier as newly generated candidates.
    """

    if not isinstance(value, (list, tuple)) or type(limit) is not int or limit < 1:
        return []
    admitted: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            continue
        candidate = raw.strip()
        if not candidate or len(candidate) > _MAX_SEED_CANDIDATE_CHARS:
            continue
        identity = re.sub(r"\s+", " ", candidate).casefold()
        if identity in seen:
            continue
        seen.add(identity)
        admitted.append(candidate)
        if len(admitted) >= min(limit, _MAX_SAMPLES):
            break
    return admitted


def _cache_hit_is_insufficient(
    cached: Any, *, request: Any, problem: Any
) -> str:
    """Why this cached answer may NOT serve this request, or "" if it may.

    A cache is sound only when the question it answered is at least as
    strong as the one being asked. These are the ways that can fail.
    """
    # 1. Strength. A cached derivation produced under a weaker mode cannot
    #    satisfy a stronger one — PROOF above all, which is defined by
    #    refusing to answer unless a verifier actually cleared it.
    requested_mode = ReasoningMode(request.mode) if request.mode else None
    if requested_mode is ReasoningMode.PROOF:
        if str(cached.mode or "").lower() != ReasoningMode.PROOF.value:
            return "proof_requires_proof_grade_derivation"
    if requested_mode is not None:
        want = _MODE_BUDGET.get(requested_mode, 0)
        try:
            have = _MODE_BUDGET.get(ReasoningMode(str(cached.mode or "")), 0)
        # not a failure: a cached mode this version does not know ranks at nothing.
        except ValueError as exc:
            logger.debug(
                "%s unavailable (%s: %s); no substrate, so the amplifier reads no body signals",
                "it",
                type(exc).__name__,
                exc,
            )
            have = 0
        if have < want:
            return "cached_mode_weaker_than_requested"

    # 2. Risk. A high-stakes request is precisely the one that must not be
    #    answered from a derivation made when nothing was at stake.
    if str(getattr(request, "risk_level", "") or "").lower() == "high":
        if str(cached.mode or "").lower() not in {
            ReasoningMode.DEEP.value,
            ReasoningMode.EXTREME.value,
            ReasoningMode.PROOF.value,
        }:
            return "high_risk_requires_deep_derivation"

    # 3. Evidence. Required evidence the cached run never saw means the
    #    cached answer is not an answer to THIS question.
    required = {
        str(item).strip().lower()
        for item in (getattr(request, "required_evidence", None) or [])
        if str(item).strip()
    }
    if required:
        satisfied = {
            str(item).strip().lower()
            for item in (getattr(cached, "required_evidence", None) or [])
            if str(item).strip()
        }
        missing = required - satisfied
        if missing:
            return "required_evidence_not_covered:" + ",".join(sorted(missing))

    # NOT a rule: "empty verifiers_run means unverified". That was tried and
    # is wrong. ReasoningSolvedCache.put refuses to store anything with
    # verified=False, so presence in the cache already guarantees a verifier
    # cleared the answer; verifiers_run is provenance, not proof-of-
    # existence. Treating a missing label as a missing verification disabled
    # the cache for legitimate entries — a live regression caught by
    # test_amplify_cache_hit_bypasses_generation. The store gate is the
    # verification guarantee; the three checks above are what a cache hit
    # can actually get wrong.
    return ""


class ReasoningAmplifierV2:
    """The orchestrator. Construct with a ``generate(prompt, temperature)`` callable."""

    def __init__(
        self,
        generate: GenerateFn,
        *,
        verifier: Any | None = None,
        sandbox: Any | None = None,
        calibration: Any | None = None,
        memory: Any | None = None,
        evidence_provider: Any | None = None,
        substrate: Any | None = None,
        escalate_generate: GenerateFn | None = None,
    ) -> None:
        self._generate = generate
        self._verifier = verifier
        self._sandbox = sandbox
        self._calibration = calibration
        self._memory = memory
        self._evidence_provider = evidence_provider
        self._substrate = substrate
        # Optional stronger-tier generator (72B / api_deep). When set, a turn that
        # finishes verifier-dirty with time left gets one escalation pass. Off by
        # default (None) so the local/bench lane stays honest and surprise cloud
        # calls never happen implicitly.
        self._escalate_generate = escalate_generate

    # --- lazy default wiring (so callers can pass just a generate fn) -------
    def _ensure_verifier(self) -> Any:
        if self._verifier is None:
            from core.brain.verifiers import get_verifier_registry

            self._verifier = get_verifier_registry()
        return self._verifier

    def _ensure_calibration(self) -> Any:
        if self._calibration is None:
            from core.brain.calibration_gate import get_calibration_gate

            self._calibration = get_calibration_gate()
        return self._calibration

    def _ensure_memory(self) -> Any:
        if self._memory is None:
            from core.brain.reasoning_memory import get_reasoning_memory

            self._memory = get_reasoning_memory()
        return self._memory

    def _ensure_sandbox(self) -> Any:
        if self._sandbox is None:
            from core.brain.symbolic_sandbox import get_symbolic_sandbox

            self._sandbox = get_symbolic_sandbox()
        return self._sandbox

    def _ensure_evidence(self) -> Any:
        if self._evidence_provider is None:
            from core.brain.evidence_provider import get_evidence_provider

            self._evidence_provider = get_evidence_provider()
        return self._evidence_provider

    def _read_substrate(self) -> dict[str, float]:
        """Best-effort live read of valence/arousal/uncertainty from the substrate.

        Negative valence (repeated failure) or high uncertainty are the substrate
        telling the reasoner "you're stuck — think harder". We honour that by
        deepening the mode. Read-only and fail-open to neutral.
        """
        sub = self._substrate
        if sub is None:
            try:
                from core.container import ServiceContainer

                sub = (
                    ServiceContainer.get("soma", default=None)
                    or ServiceContainer.get("affect_engine", default=None)
                )
                self._substrate = sub
            except (ImportError, RuntimeError, AttributeError) as exc:
                logger.debug(
                    "no substrate to read (%s: %s); the amplifier decides "
                    "without body signals",
                    type(exc).__name__,
                    exc,
                )
                sub = None
        signals: dict[str, float] = {}
        if sub is not None:
            for attr in ("get_substrate_affect", "get_affect", "affect_snapshot"):
                fn = getattr(sub, attr, None)
                if callable(fn):
                    try:
                        data = fn()
                        if isinstance(data, dict):
                            signals = {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
                            break
                    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                        logger.debug(
                            "substrate affect via %s raised (%s: %s); trying "
                            "the next reader",
                            attr,
                            type(exc).__name__,
                            exc,
                        )
                        continue
        # Augment with the kernel's live Φ (integration) and free-energy (prediction
        # error) so compute is allocated by how integrated AND how surprised the mind
        # is right now — not just by task type. Read-only, fail-open to whatever the
        # affect snapshot already gave us.
        try:
            from core.kernel.kernel_interface import KernelInterface

            loop = KernelInterface.get_instance().loop_state()
            if isinstance(loop, dict):
                if "phi" in loop and "phi" not in signals and loop.get("phi") is not None:
                    signals["phi"] = float(loop["phi"])
                if "arousal" in loop and "arousal" not in signals:
                    signals["arousal"] = float(loop.get("arousal") or 0.0)
                if "valence" in loop and "valence" not in signals:
                    signals["valence"] = float(loop.get("valence") or 0.0)
        except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.debug(
                "kernel loop state unavailable (%s: %s); phi, arousal and "
                "valence are missing from this amplification",
                type(exc).__name__,
                exc,
            )
        if "free_energy" not in signals and "fe" not in signals:
            try:
                from core.container import ServiceContainer

                fe_engine = ServiceContainer.get("free_energy_engine", default=None)
                fe_state = fe_engine.get_current_state() if fe_engine is not None and hasattr(fe_engine, "get_current_state") else None
                if fe_state is not None and hasattr(fe_state, "free_energy"):
                    signals["free_energy"] = float(fe_state.free_energy)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                logger.debug(
                    "free energy unavailable (%s: %s); it is missing from "
                    "this amplification",
                    type(exc).__name__,
                    exc,
                )
        return signals

    @staticmethod
    def _should_deepen(affect: dict[str, float]) -> bool:
        if not affect:
            return False
        uncertainty = affect.get("uncertainty", affect.get("entropy", 0.0))
        valence = affect.get("valence", 0.0)
        frustration = affect.get("frustration", 0.0)
        return uncertainty >= 0.75 or valence <= -0.4 or frustration >= 0.6

    @staticmethod
    def _deepen(mode: ReasoningMode, rungs: int = 1) -> ReasoningMode:
        ladder = {
            ReasoningMode.FAST: ReasoningMode.NORMAL,
            ReasoningMode.NORMAL: ReasoningMode.DEEP,
            ReasoningMode.DEEP: ReasoningMode.EXTREME,
        }
        for _ in range(max(0, int(rungs))):
            nxt = ladder.get(mode)
            if nxt is None:
                break
            mode = nxt
        return mode

    @classmethod
    def _cognitive_demand(cls, signals: dict[str, float]) -> float:
        """How hard is *this* thought, from the live mind state → [0, 1].

        High prediction-error (free energy), uncertainty, negative valence (stuck),
        or frustration all say "you are not converging — think harder". Weights sum
        > 1 on purpose so a single strong signal can drive demand high; the result
        is clamped.
        """
        if not signals:
            return 0.0
        fe = _clamp01(signals.get("free_energy", signals.get("fe", 0.0)))
        uncertainty = _clamp01(signals.get("uncertainty", signals.get("entropy", 0.0)))
        neg_valence = _clamp01(-float(signals.get("valence", 0.0) or 0.0))
        frustration = _clamp01(signals.get("frustration", 0.0))
        return _clamp01(0.45 * fe + 0.30 * uncertainty + 0.25 * neg_valence + 0.20 * frustration)

    @staticmethod
    def _phi_capacity(phi: float) -> float:
        """Fraction of deep-compute the current integration level can support → [0,1]."""
        if phi <= PHI_DORMANT:
            return 0.2
        if phi >= PHI_DELIBERATE:
            return 1.0
        # Linear ramp from 0.2 at DORMANT to 1.0 at DELIBERATE.
        span = PHI_DELIBERATE - PHI_DORMANT
        return _clamp01(0.2 + 0.8 * ((phi - PHI_DORMANT) / span))

    @classmethod
    def _resolve_compute_budget(
        cls, base_mode: ReasoningMode, signals: dict[str, float]
    ) -> tuple[ReasoningMode, int, float]:
        """Φ-gated test-time compute allocation.

        Returns ``(mode, sample_budget, time_multiplier)``. Demand (how hard the
        thought is) buys depth; Φ-capacity (how integrated the mind is) gates how
        much of that depth it is allowed to spend. This is the controller that turns
        a fixed local model into a variable-effort reasoner.
        """
        phi = _clamp01(signals.get("phi", PHI_DELIBERATE))  # absent Φ ⇒ full capacity
        demand = cls._cognitive_demand(signals)
        capacity = cls._phi_capacity(phi)
        push = demand * capacity

        rungs = 0
        if push >= 0.66:
            rungs = 2
        elif push >= 0.33:
            rungs = 1
        # Preserve the legacy hard trigger: a clearly stuck mind always deepens once.
        if rungs == 0 and cls._should_deepen(signals):
            rungs = 1

        # Phi buys depth through capacity and never takes away the depth the
        # task's own type asks for. It used to cap the mode: below phi 0.05 at
        # FAST, below 0.20 at NORMAL. A phi that was absent arrived as 0.0, so
        # every live amplification from 26 September to 17 October (about
        # twenty, math and repository audits that start at DEEP) ran one
        # candidate, and nothing had shown that this phi predicts whether a
        # deeper search helps.
        mode = cls._deepen(base_mode, rungs) if rungs else base_mode

        base_samples = _MODE_BUDGET[mode]
        sample_budget = int(round(base_samples * (1.0 + 0.5 * push)))
        sample_budget = max(1, min(_MAX_SAMPLES, sample_budget))

        time_multiplier = round(max(0.6, min(2.5, 1.0 + 1.2 * push)), 3)
        return mode, sample_budget, time_multiplier

    def _amplify_mode(self, fallbacks, problem, request, sealed_evaluation):
        mode = ReasoningBudgetPolicy.choose_mode(
            problem.task_type, risk_level=request.risk_level, explicit=request.mode
        )
        # Couple to the live mind: Φ-gated test-time compute. Demand (free energy,
        # uncertainty, stuck-valence) buys depth; Φ-capacity gates how much depth the
        # current integration level can spend. Explicit caller mode is never overridden.
        # A sealed evaluation must be independent of the resident mind's
        # momentary affect, Phi, free-energy, and service-container state. Apart
        # from contaminating the comparison, those reads can initialize live
        # services and persistence from inside an otherwise read-only checkout.
        affect = {} if sealed_evaluation else self._read_substrate()
        sample_budget = _admit_sample_budget(request.sample_budget, mode)
        if request.mode is None:
            if _flag_on("AURA_PHI_GATED_COMPUTE"):
                resolved_mode, resolved_samples, time_mult = self._resolve_compute_budget(mode, affect)
                if resolved_mode is not mode:
                    fallbacks.append(f"phi_gated:{mode.value}->{resolved_mode.value}")
                mode = resolved_mode
                if request.sample_budget is None:
                    sample_budget = resolved_samples
                if time_mult != 1.0:
                    # The caller owns the wall-clock deadline. Affective state
                    # may spend the admitted samples differently, but it may not
                    # extend a foreground turn beyond its enclosing contract.
                    fallbacks.append(f"phi_time_requested_x{time_mult}_caller_capped")
            elif self._should_deepen(affect):
                mode = self._deepen(mode)
                sample_budget = _admit_sample_budget(request.sample_budget, mode)
                fallbacks.append("substrate_deepened")
        return mode, sample_budget

    async def _amplify_part_2(self, fallbacks, mode, problem, request, seed_candidates):
        if seed_candidates:
            fallbacks.append(f"seed_candidates_admitted:{len(seed_candidates)}")
        request.context["seed_candidates"] = seed_candidates
        # Internal operation receipts travel with this request only.  They are
        # serialized into the final reasoning receipt, never into a model prompt.
        request.context["_cognitive_operation_receipts"] = []
        request.context["_resolved_reasoning_mode"] = mode.value

        # Verify the existing cognitive result before spending another model
        # call.  The incumbent is not an instruction and does not inherit trust:
        # it faces the same mechanical engines as every generated candidate.
        # A conclusive pass preserves it; a conclusive failure supplies typed
        # evidence to the repair/search path; an unchecked result changes
        # nothing.  This makes amplification sparse rather than reflexive.
        incumbent_verdict = None
        if seed_candidates:
            incumbent_verdict = await self._verify(
                seed_candidates[0], problem, request.context
            )
            request.context["_incumbent_verdict"] = incumbent_verdict
            if bool(getattr(incumbent_verdict, "checked", False)):
                if not bool(getattr(incumbent_verdict, "ok", False)):
                    fallbacks.append("incumbent_refuted")
                elif self._executable_verdict_is_authoritative(incumbent_verdict):
                    fallbacks.append("incumbent_verified")
                else:
                    fallbacks.append("incumbent_proxy_pass_not_authoritative")

        incumbent_is_clean = bool(
            incumbent_verdict is not None
            and getattr(incumbent_verdict, "checked", False)
            and getattr(incumbent_verdict, "ok", False)
            and self._executable_verdict_is_authoritative(incumbent_verdict)
        )
        return incumbent_is_clean, incumbent_verdict

    async def _amplify_retrieve_failure_mode(self, deadline, fallbacks, incumbent_is_clean, problem, read_only_evaluation, request, sealed_evaluation, start):
        # 2. retrieve failure-mode guards from prior reasoning.  A mechanically
        # clean incumbent needs no additional search context.
        guard_text = ""
        guards: list[str] = []
        if not sealed_evaluation and not incumbent_is_clean:
            try:
                guard_text = self._ensure_memory().as_guard_text(
                    problem.objective, task_type=problem.task_type
                )
                if guard_text:
                    guards = [ln[2:] for ln in guard_text.splitlines() if ln.startswith("- ")]
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_recall", exc)

        # 2a. procedural memory: condition on PROVEN approaches from similar
        # solved problems (frontier-general P2 — inference-time compounding).
        if not sealed_evaluation and not incumbent_is_clean:
            try:
                from core.brain.procedural_memory import get_procedural_memory

                playbook_text = get_procedural_memory().as_playbook_text(
                    problem.objective,
                    task_type=problem.task_type,
                    problem_key=problem.objective[:80],
                    record_usage=not read_only_evaluation,
                )
                if playbook_text:
                    guard_text = f"{playbook_text}\n{guard_text}" if guard_text else playbook_text
                    fallbacks.append("playbooks_injected")
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_playbooks", exc)

        # 2b. ReAct grounding — gather REAL evidence (read repo source spans / recall
        # memory) so generation is conditioned on fact and the verifier has something
        # concrete to check. Merged with any caller-supplied evidence.
        if not incumbent_is_clean and not request.context.get("skip_evidence"):
            try:
                gathered = await self._with_deadline(
                    self._ensure_evidence().render_pack(
                        problem.objective, task_type=problem.task_type, limit=6
                    ),
                    min(deadline, start + 10.0),
                )
                for span in gathered or []:
                    if span and span not in problem.required_evidence:
                        problem.required_evidence.append(span)
            except (RuntimeError, AttributeError, TypeError, ValueError, TimeoutError) as exc:
                record_degradation("amplifier_v2_evidence", exc)
        return guard_text, guards

    @staticmethod
    def _amplify_cp126_d45893c2_verification(answer, calibrated_answer, confidence, mode, problem, request, strategy, verified_pass, verifiers_run):
        # CP126 d45893c2. Verification ran against `answer`; the
        # calibration gate may then rewrite it into `calibrated_answer`.
        # Storing the REWRITE under the original verifier's pass lets an
        # unverified mutation become durable truth and training data.
        #
        # The verified text is the artifact that actually earned the
        # pass, so that is what is persisted. The calibrated text is a
        # presentation-layer hedge and is still what the caller sees; it
        # simply does not get to inherit a verdict it never faced.
        _durable_answer = answer
        _calibration_diverged = calibrated_answer != answer
        if verified_pass:
            # Memoize verifier-clean source-independent derivations for instant re-use.
            if _flag_on("AURA_REASONING_CACHE") and not request.context.get("skip_cache"):
                try:
                    from core.brain.reasoning_solved_cache import get_reasoning_solved_cache

                    get_reasoning_solved_cache().put(
                        problem.objective,
                        problem.task_type,
                        answer=_durable_answer,
                        confidence=confidence,
                        mode=mode.value,
                        verifiers_run=[v for v in verifiers_run if v],
                        required_evidence=list(request.required_evidence or []),
                        verified=verified_pass,
                    )
                    if _calibration_diverged:
                        logger.info(
                            "[AmplifyV2] cached the VERIFIED text; the "
                            "calibrated rewrite was not re-verified and is "
                            "not persisted as truth."
                        )
                except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                    record_degradation("amplifier_v2_cache_put", exc)
            # Capture as a STaR self-improvement training trace (internal bootstrap).
            try:
                from core.brain.reasoning_self_improvement import get_reasoning_self_improvement

                get_reasoning_self_improvement().record_win(
                    problem.objective,
                    problem.task_type,
                    answer=_durable_answer,
                    confidence=confidence,
                    mode=mode.value,
                    verified=verified_pass,
                )
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_self_improve", exc)
            # Distill the WIN into a reusable playbook (P2): strategy shape,
            # not answer content — and credit any playbooks this problem
            # was conditioned on (demonstrated transfer earns distillation).
            try:
                from core.brain.procedural_memory import get_procedural_memory

                get_procedural_memory().record_win(
                    objective=problem.objective,
                    task_type=problem.task_type,
                    # The third durable sink named by CP126 d45893c2,
                    # alongside the solved cache and the self-improvement
                    # trace. All three take the text that was actually
                    # verified, never the post-hoc calibration rewrite.
                    answer=_durable_answer,
                    strategy=f"{mode.value}/{strategy}",
                    verifiers=[v for v in verifiers_run if v],
                    confidence=confidence,
                    problem_key=problem.objective[:80],
                )
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_playbook_capture", exc)
        elif not verified_pass and not request.context.get("skip_precompute_enqueue"):
            # Verifier-dirty under the foreground budget — queue an idle deep retry
            # (off the critical path; the win lands in the cache for next time).
            try:
                from core.brain.reasoning_precompute import get_precompute_queue

                get_precompute_queue().enqueue(problem.objective, problem.task_type)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_precompute_enqueue", exc)

    @_enforce_request_wall_clock_budget
    async def amplify(self, request: AmplificationRequest) -> AmplifiedAnswer:
        start = time.monotonic()
        deadline = start + max(2.0, float(request.time_budget_s))
        fallbacks: list[str] = []
        sealed_evaluation = bool(request.context.get("sealed_evaluation"))
        read_only_evaluation = sealed_evaluation or bool(request.context.get("read_only_evaluation"))
        context = {**request.context, "read_only_evaluation": read_only_evaluation}
        if sealed_evaluation:
            context["disable_batched_candidates"] = True
        request = replace(request, context=context)

        if not context.get("seed_candidates"):
            if (native := await _answer_from_native_worker(request, started=start, deadline=deadline)) is not None:
                return native

        # 1. normalize the problem into a structured task model.
        problem = normalize_problem(
            request.objective,
            task_type=request.task_type or None,
            required_evidence=request.required_evidence,
        )

        # A retained candidate can save the search. The current verifier
        # still has to establish it under this request's inputs.
        if (
            _flag_on("AURA_REASONING_CACHE")
            and not request.context.get("skip_cache")
            and not read_only_evaluation
        ):
            try:
                from core.brain.reasoning_solved_cache import get_reasoning_solved_cache

                def recall():
                    return get_reasoning_solved_cache().get(problem.objective, problem.task_type)

                cached = await asyncio.to_thread(recall)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_cache_get", exc)
                cached = None
            cached_verdict = None
            if cached is not None and cached.answer:
                _cache_refusal = _cache_hit_is_insufficient(
                    cached, request=request, problem=problem,
                )
                if _cache_refusal:
                    logger.info(
                        "[AmplifyV2] solved-cache hit REFUSED task=%s: %s",
                        problem.task_type, _cache_refusal,
                    )
                    fallbacks.append(f"solved_cache_refused:{_cache_refusal}")
                    cached = None
                else:
                    cached_verdict = await self._verify(cached.answer, problem, request.context)
                    if not self._executable_verdict_is_authoritative(cached_verdict):
                        fallbacks.append("solved_cache_refused:current_check_did_not_establish_answer")
                        cached = None
            if cached is not None and cached.answer:
                logger.info(
                    "[AmplifyV2] solved-cache HIT task=%s conf=%.2f (hits=%d)",
                    problem.task_type, cached.confidence, cached.hits,
                )
                receipt = ReasoningReceipt(
                    mode=cached.mode or "cached",
                    strategy_used="solved_cache",
                    task_type=problem.task_type,
                    num_candidates=0,
                    verifiers_run=[name for name in (getattr(cached_verdict, "engine", "") or "").split("+") if name],
                    valid_candidates=1,
                    winning_candidate_id=None,
                    confidence=cached.confidence,
                    # Agreement is a measure ACROSS candidates. A cache hit
                    # ran none, so there is nothing to agree; reporting 1.0
                    # manufactured unanimity out of a single stored string.
                    agreement=0.0,
                    epistemic_status="verified_cached",
                    promotion_authority="checked_verifier",
                    verification_outcome="verified",
                    budget_used={"samples": 0, "time_s": round(time.monotonic() - start, 3), "cache": True},
                    fallbacks_used=["solved_cache_hit"],
                )
                return AmplifiedAnswer(
                    answer=cached.answer,
                    confidence=cached.confidence,
                    verified=True,
                    calibrated=False,
                    receipt=receipt,
                    generation_metadata={
                        "response_path": "reasoning_solved_cache",
                        "surface_control_receipt": {
                            "generation_required": False,
                            "application_status": "not_applicable_verified_cache",
                            "source": "reasoning_solved_cache",
                        },
                    },
                )

        mode, sample_budget = self._amplify_mode(fallbacks, problem, request, sealed_evaluation)

        seed_candidates = _admit_seed_candidates(
            request.context.get("seed_candidates"),
            limit=sample_budget,
        )
        incumbent_is_clean, incumbent_verdict = await self._amplify_part_2(fallbacks, mode, problem, request, seed_candidates)

        if seed_candidates and not incumbent_is_clean:
            if (native := await _answer_from_native_worker(request, started=start, deadline=deadline)) is not None:
                return native

        # LIVE 21 December 2026: her plan for a stacking puzzle was written at 188 s, and a second one was written until 392 s.
        # Nothing of hers can say that a plan is right, so the second could never have been served.
        nothing_would_be_served = bool(
            seed_candidates and not incumbent_is_clean and request.context.get("live_response_phase")
            and not await asyncio.to_thread(self._a_check_could_reach_it, problem, request.context)
        )
        if nothing_would_be_served:
            fallbacks.append(NO_CHECK_REACHES)
            guard_text, guards = "", []
        else:
            guard_text, guards = await self._amplify_retrieve_failure_mode(deadline, fallbacks, incumbent_is_clean, problem, read_only_evaluation, request, sealed_evaluation, start)

        # 3-8. produce a synthesized, verified answer per mode.
        if nothing_would_be_served:
            answer, agreement, verdict, n_cand, strategy = (
                seed_candidates[0], 0.0, incumbent_verdict, 1, "draft_no_check_could_replace"
            )
        elif incumbent_is_clean:
            answer = seed_candidates[0]
            agreement = 0.0
            verdict = incumbent_verdict
            n_cand = 1
            strategy = "verified_incumbent"
        elif mode in (ReasoningMode.DEEP, ReasoningMode.EXTREME, ReasoningMode.PROOF):
            answer, agreement, verdict, n_cand, strategy = await self._deep_path(
                problem, guard_text, sample_budget, deadline, mode, request.context, fallbacks
            )
        else:
            answer, agreement, verdict, n_cand, strategy = await self._shallow_path(
                problem, guard_text, sample_budget, deadline, mode, request.context, fallbacks
            )

        # Keep any diagnostic from the check. Promotion also requires a
        # completed check that established the answer itself.
        verifier_checked = bool(getattr(verdict, "checked", False))
        verifier_issues = list(getattr(verdict, "issues", []) or []) if verdict is not None else []
        if verdict is None:
            verifier_issues.append("verifier_unavailable")
        verifiers_run = (getattr(verdict, "engine", "") or "").split("+") if verdict is not None else []

        # 8b. Tier escalation — verifier-of-last-resort. If the local pipeline finished
        # verifier-dirty, a stronger generator (72B / api_deep) is wired, and budget
        # remains, spend one bounded pass on the strong tier and adopt a clean candidate.
        # "Go get the answer where it lives" — Wall-2/Wall-3 loophole, never implicit.
        # CP126 8b2be13e. Gated on `not verifier_ok`, so a VACUOUS pass —
        # ok=True with checked=False, the verifier having evaluated nothing —
        # suppressed escalation entirely. That stops the search at precisely
        # the moment it has learned the least: an unevaluated answer is not
        # evidence that a stronger tier is unnecessary. Escalation now turns
        # on the same conjunction the final verdict uses.
        if (
            not nothing_would_be_served
            and not self._executable_verdict_is_authoritative(verdict)
            and self._escalate_generate is not None
            and mode in (ReasoningMode.DEEP, ReasoningMode.EXTREME, ReasoningMode.PROOF)
            and time.monotonic() < deadline
        ):
            esc_prompt = self._build_prompt(problem, guard_text)

            async def _escalate_one(temp: float) -> str:
                try:
                    generated = await self._escalate_generate(esc_prompt, temp)
                    return attributed_text(
                        str(generated or "").strip(),
                        generation_metadata_of(generated),
                    )
                except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                    record_degradation("amplifier_v2_escalate_generate", exc)
                    return ""

            try:
                esc_candidates = await self._with_deadline(
                    asyncio.gather(_escalate_one(0.2), _escalate_one(0.5)), deadline
                )
            except (RuntimeError, AttributeError, TypeError, ValueError, TimeoutError) as exc:
                record_degradation("amplifier_v2_escalate", exc)
                esc_candidates = []
            for cand in [c for c in (esc_candidates or []) if c]:
                esc_verdict = await self._verify(cand, problem, request.context)
                # "Did not object" includes a verifier that crashed or ran out of
                # time, and adopting a candidate is treating it as the better
                # answer. A check that could not run cannot make that case.
                if self._executable_verdict_is_authoritative(esc_verdict):
                    answer = cand
                    verdict = esc_verdict
                    # verifier_checked MUST be re-read from the escalated verdict.
                    # Leaving it stale carried the *previous* candidate's "yes, I
                    # evaluated something" onto a brand-new answer this verdict may
                    # never have checked — so a vacuous escalated pass inherited
                    # checked=True and PROOF mode presented it as verified.
                    verifier_checked = bool(getattr(esc_verdict, "checked", False))
                    verifier_issues = list(getattr(esc_verdict, "issues", []) or [])
                    verifiers_run = (getattr(esc_verdict, "engine", "") or "").split("+")
                    fallbacks.append("tier_escalated")
                    logger.info(
                        "[AmplifyV2] tier escalation produced a verifier-clean "
                        "answer (checked=%s).",
                        verifier_checked,
                    )
                    break

        winning_generation_metadata = generation_metadata_of(answer)
        winning_candidate_id: int | None = None
        for candidate_id_key in ("reasoning_candidate_index", "batch_candidate_index"):
            try:
                parsed_candidate_id = int(
                    winning_generation_metadata.get(candidate_id_key)
                )
            except (TypeError, ValueError, OverflowError):
                continue
            if parsed_candidate_id >= 0:
                winning_candidate_id = parsed_candidate_id
                break

        # 9. final critique — calibrate confidence to epistemic status. Uses the
        # full evidence pack (caller-supplied + ReAct-gathered source spans/memories).
        evidence = list(problem.required_evidence) + list(request.context.get("evidence", []) or [])
        source_answer = str(answer or "")
        mutation_receipt: dict[str, Any] = {}
        calibrated_answer, calibration = self._calibrate(
            answer, verdict, evidence, include_live_felt=not sealed_evaluation,
        )
        append_text_mutation(
            mutation_receipt,
            stage="reasoning_amplifier.calibration",
            method="deterministic_epistemic_calibration",
            reasons=["calibration_gate_rewrite"],
            before=source_answer,
            after=calibrated_answer,
            deterministic=True,
            authorship_effect="augmented_by_runtime",
        )

        # PROOF mode refuses to answer unless something ACTUALLY survived
        # verification: a crashed verifier or a vacuous pass (nothing
        # checkable) is not proof. Refusal-on-unverifiable is the feature.
        if mode is ReasoningMode.PROOF and not self._executable_verdict_is_authoritative(verdict):
            if verdict is None:
                reason = "the verifier was unavailable"
            elif not verifier_checked:
                reason = "nothing in the answer was mechanically checkable"
            else:
                reason = "; ".join(verifier_issues[:2]) or "the check did not establish the answer"
            pre_refusal_answer = calibrated_answer
            calibrated_answer = (
                f"I can't assert an answer here: it did not survive verification ({reason})."
            )
            append_text_mutation(
                mutation_receipt,
                stage="reasoning_amplifier.proof_refusal",
                method="deterministic_unverified_claim_refusal",
                reasons=["proof_candidate_not_verified"],
                before=pre_refusal_answer,
                after=calibrated_answer,
                deterministic=True,
                authorship_effect="replaced_by_runtime",
            )
            fallbacks.append("proof_refused_unverified")

        # Only the "verified" outcome is correctness. A pass beside an engine
        # that crashed or timed out is a pass from fewer checks than were asked
        # for, and the receipt already names it verifier_failed or timed_out;
        # the flag has to agree with the name.
        verified_pass = self._executable_verdict_is_authoritative(verdict)
        confidence = round(
            min(calibration.confidence, 0.98 if verified_pass else 0.55), 4
        )
        # A calibration rewrite can replace a checked answer only if the
        # verifier reaches the rewritten answer itself.
        delivered_verdict = verdict
        if verified_pass and calibrated_answer != answer:
            rewrite_verdict = await self._verify(calibrated_answer, problem, request.context)
            if self._executable_verdict_is_authoritative(rewrite_verdict):
                delivered_verdict = rewrite_verdict
            else:
                calibrated_answer = answer
                mutation_receipt.clear()
                fallbacks.append("retained_verified_answer_after_rewrite")
        delivered_reached = self._executable_verdict_is_authoritative(delivered_verdict)
        delivered_confidence = (
            confidence if delivered_reached else round(min(confidence, 0.55), 4)
        )
        text_mutations = list(mutation_receipt.get("text_mutations") or [])
        if text_mutations:
            winning_generation_metadata = {
                **winning_generation_metadata,
                "model_native_output": False,
                "post_generation_repair_applied": True,
                "deterministic_repair_applied": True,
                "reasoning_text_mutations": text_mutations,
            }

        # 9b. learn from the outcome — memoize wins, queue losses for idle retry.
        # CRITICAL soundness gate: only cache/learn when the verifier ACTUALLY checked
        # (verdict.checked). A vacuous pass (ok=True, checked=False — e.g. prose with no
        # arithmetic to evaluate) must never be cached, or a wrong answer gets served as
        # truth forever. The hard bench caught exactly this poisoning.
        if "solved_cache_hit" not in fallbacks and not read_only_evaluation:
            await asyncio.to_thread(self._amplify_cp126_d45893c2_verification, answer, calibrated_answer, confidence, mode, problem, request, strategy, verified_pass, verifiers_run)

        # 10. record the episode so the next one is wiser.
        if not read_only_evaluation and (verified_pass or getattr(verdict, "outcome", "") == "contradicted"):
            try:
                self._ensure_memory().record(
                    task_type=problem.task_type,
                    objective=problem.objective,
                    passed=verified_pass,
                    verifier_issues=verifier_issues,
                )
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_record", exc)

        promotion_authority = (
            "none" if not delivered_reached
            else "preserve_incumbent" if strategy == "verified_incumbent"
            else "checked_verifier"
        )
        delivered_outcome = str(getattr(delivered_verdict, "outcome", "") or "unsupported")
        if delivered_outcome == "verified" and not delivered_reached:
            delivered_outcome = "unsupported"
        receipt = ReasoningReceipt(
            mode=mode.value,
            strategy_used=strategy,
            task_type=problem.task_type,
            num_candidates=n_cand,
            verifiers_run=[v for v in verifiers_run if v],
            valid_candidates=1 if verified_pass else 0,
            winning_candidate_id=winning_candidate_id,
            confidence=confidence,
            agreement=agreement,
            epistemic_status=calibration.overall.value,
            promotion_authority=promotion_authority,
            # Of the text the person receives, not of a draft before it.
            verification_outcome=delivered_outcome if delivered_verdict is not None else "verifier_failed",
            evidence_refs=evidence[:6],
            known_failures=verifier_issues[:6],
            budget_used={
                "samples": n_cand,
                "sample_budget": sample_budget,
                "seed_candidates": len(seed_candidates),
                "time_s": round(time.monotonic() - start, 3),
                "time_budget_s": request.time_budget_s,
            },
            fallbacks_used=fallbacks,
            guards_applied=guards,
            cognitive_operations=list(
                request.context.get("_cognitive_operation_receipts") or []
            ),
        )
        if strategy == "executable_reasoning" and delivered_reached and not read_only_evaluation:
            await _note_checked_executable_answer(problem.objective, calibrated_answer, request.context, delivered_verdict)
        logger.info(
            "[AmplifyV2] mode=%s task=%s cands=%d verifier=%s conf=%.2f status=%s",
            mode.value,
            problem.task_type,
            n_cand,
            "PASS" if verified_pass else "UNVERIFIED_OR_FAILED",
            confidence, calibration.overall.value,
        )
        return AmplifiedAnswer(
            answer=calibrated_answer,
            confidence=delivered_confidence,
            # "verified" is a claim to the user about the text they receive:
            # only ok AND actually-checked, on that text, earns it.
            verified=delivered_reached,
            calibrated=(calibration.downgraded > 0 or calibration.flagged_impossible > 0),
            receipt=receipt,
            generation_metadata=winning_generation_metadata,
            source_answer=source_answer,
            text_mutations=text_mutations,
        )

    # ------------------------------------------------------------------ paths
    async def _shallow_path(self, problem, guard_text, sample_budget, deadline, mode, context, fallbacks):
        """Evaluate executable attempts and compare drafts with independent verifiers."""
        from core.brain.executable_reasoning import select_executable_strategies

        executable_strategies = select_executable_strategies(
            problem.objective,
            task_type=problem.task_type,
        ) if context.get("read_only_evaluation") else ()
        excluded_programs: list[str] = []
        excluded_candidates: list[str] = []
        executable_candidates: dict[str, list[tuple[str, str]]] = {}
        executable_was_attempted = False
        executable_attempts = min(len(executable_strategies), max(1, sample_budget))
        for operation_index in range(executable_attempts):
            executable = await self._derive_executable_candidate(
                problem,
                deadline=deadline,
                context=context,
                strategy=executable_strategies[operation_index],
                excluded_program_sha256s=tuple(excluded_programs),
                excluded_candidate_sha256s=tuple(excluded_candidates),
                prior_failure_class=(
                    "public_verifier_refuted" if excluded_candidates else ""
                ),
            )
            if executable is None:
                break
            operation_receipts = context.setdefault("_cognitive_operation_receipts", [])
            operation_receipts.append(executable.receipt)
            if executable.receipt.get("status") == "not_applicable":
                break
            executable_was_attempted = True
            program_sha256 = str(executable.receipt.get("program_sha256") or "")
            candidate_sha256 = str(executable.receipt.get("candidate_sha256") or "")
            # Every program is withheld from the next strategy, so each writes its own. Only an answer the
            # verifier refuted is withheld and called refuted: one it passed is what an independent program
            # must be free to reach again for the two to agree.
            if program_sha256:
                excluded_programs.append(program_sha256)
            if not executable.succeeded or not executable.candidate:
                if candidate_sha256:
                    excluded_candidates.append(candidate_sha256)
                continue
            executable_verdict = await self._verify(
                executable.candidate,
                problem,
                context,
            )
            checked = bool(getattr(executable_verdict, "checked", False))
            passed = checked and bool(getattr(executable_verdict, "ok", False))
            if executable_verdict is not None and not checked and bool(getattr(executable_verdict, "ok", False)):
                # Nothing could check it, which is not having refuted it. An answer is taken from programs that agree only
                # where each was checked, and what can check one bare answer to a question can check another, so more
                # programs could settle nothing. LIVE 29 November 2026 three were written for a question nothing can
                # check, two asks each. Each was called refuted, and the next was told that a verifier had rejected
                # what came before and not to reach it again. What came before was right.
                fallbacks.append("executable_reasoning_unchecked")
                break
            if getattr(executable_verdict, "outcome", "") == "contradicted" and candidate_sha256:
                excluded_candidates.append(candidate_sha256)
            if passed:
                executable_candidates.setdefault(str(executable.candidate), []).append(
                    (
                        str(executable.receipt.get("executed_structure_sha256") or ""),
                        str(executable.receipt.get("strategy") or ""),
                    )
                )
            if self._executable_verdict_is_authoritative(executable_verdict):
                fallbacks.append("executable_reasoning_verified")
                return (
                    executable.candidate,
                    1.0,
                    executable_verdict,
                    operation_index + 1,
                    "executable_reasoning",
                )
            fallbacks.append("executable_reasoning_not_authoritative" if passed else "executable_reasoning_refuted")
        if any(
            len({structure for structure, _ in readings if structure}) >= 2
            and len({strategy for _, strategy in readings if strategy}) >= 2
            for readings in executable_candidates.values()
        ):
            fallbacks.append("executable_agreement_without_answer_proof")
        seed_candidates = list(context.get("seed_candidates") or [])
        if (
            executable_was_attempted
            and seed_candidates
            and not context.get("allow_textual_fallback_after_executable")
        ):
            incumbent = str(seed_candidates[0] or "").strip()
            if incumbent:
                fallbacks.append("executable_budget_exhausted_retained_incumbent")
                verdict = await self._verify(incumbent, problem, context)
                return (
                    incumbent,
                    0.0,
                    verdict,
                    executable_attempts,
                    "executable_reasoning_retained_incumbent",
                )
        candidates = await self._generate_candidates(
            problem,
            guard_text,
            sample_budget,
            deadline,
            context=context,
        )
        if not candidates:
            fallbacks.append("no_candidates")
            return "", 0.0, None, 0, "none"
        if mode is ReasoningMode.FAST or len(candidates) == 1:
            answer = candidates[0]
            verdict = await self._verify(answer, problem, context)
            return answer, 0.0, verdict, len(candidates), "direct"
        distinct = tuple(dict.fromkeys(candidates))
        verdicts = await asyncio.gather(*(self._verify(candidate, problem, context) for candidate in distinct))
        checked = tuple(zip(distinct, verdicts, strict=True))
        # Harvest the NEGATIVE signal the SFT-only path discards: verified-correct vs
        # verified-wrong candidates for the SAME problem become sound DPO preference pairs
        # (RLVR data, the verifier is the reward). Best-effort; never affects this turn's answer.
        if not context.get("read_only_evaluation"):
            try:
                from core.learning.verifiable_preference_harness import (
                    Attempt,
                    get_verifiable_preference_harness,
                )

                get_verifiable_preference_harness().ingest(
                    problem.objective,
                    [
                        Attempt(
                            candidate=c,
                            # Training data. A candidate whose check partly
                            # crashed or ran out of time taught the harness
                            # it was verified.
                            verified=self._executable_verdict_is_authoritative(v),
                            checked=(
                                self._executable_verdict_is_authoritative(v)
                                or getattr(v, "outcome", "") == "contradicted"
                            ),
                            confidence=float(getattr(v, "score", 0.0) or 0.0),
                        )
                        for c, v in checked
                    ],
                    domain=problem.task_type,
                )
            except (RuntimeError, AttributeError, TypeError, ValueError, ImportError) as exc:
                record_degradation(
                    "amplifier_v2_preference_harvest",
                    exc,
                    severity="debug",
                )
        for candidate, verdict in checked:
            if self._executable_verdict_is_authoritative(verdict):
                return candidate, 0.0, verdict, len(candidates), "verified_candidate"
        # Preserve a draft for expression when the verifiers leave the task
        # open. Duplicate generations share the same evidence.
        draft, verdict = next(((candidate, verdict) for candidate, verdict in checked
                               if getattr(verdict, "outcome", "") != "contradicted"), checked[0])
        fallbacks.append("no_independently_verified_candidate")
        return draft, 0.0, verdict, len(candidates), "provisional_candidate"

    async def _derive_executable_candidate(
        self,
        problem: ProblemRepresentation,
        *,
        deadline: float,
        context: dict[str, Any],
        strategy: str,
        excluded_program_sha256s: tuple[str, ...],
        excluded_candidate_sha256s: tuple[str, ...],
        prior_failure_class: str,
    ) -> Any | None:
        """Attempt one deliberate program-of-thought operation.

        This is capability work, not a verifier shortcut: the resident model
        authors the program from the public objective, Aura executes it under
        the same kernel sandbox used by her code organ, and the resulting text
        still has to pass the ordinary task verifier before it can win.
        """

        if not context.get("read_only_evaluation") or not _flag_on("AURA_EXECUTABLE_REASONING"):
            return None
        resolved_mode = str(context.get("_resolved_reasoning_mode") or "")
        explicitly_enabled = bool(context.get("enable_executable_reasoning"))
        if not explicitly_enabled and (
            problem.task_type not in {"code", "math"}
            or resolved_mode not in {ReasoningMode.DEEP.value, ReasoningMode.EXTREME.value, ReasoningMode.PROOF.value}
        ):
            return None
        kept_steps = None
        if not context.get("sealed_evaluation"):
            try:
                from core.learning.procedures_from_solved_examples import her_kept_steps

                kept_steps = her_kept_steps()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                record_degradation("amplifier_v2_kept_steps", exc, severity="warning",
                                   action="programs run without her kept kinds as steps")
        try:
            from core.brain.executable_reasoning import derive_executable_candidate

            return await derive_executable_candidate(
                objective=problem.objective,
                task_type=problem.task_type,
                generate=self._generate,
                sandbox=self._ensure_sandbox(),
                deadline=deadline,
                response_contract=str(context.get("response_contract") or ""),
                explicitly_enabled=explicitly_enabled,
                strategy=strategy,
                excluded_program_sha256s=excluded_program_sha256s,
                excluded_candidate_sha256s=excluded_candidate_sha256s,
                prior_failure_class=prior_failure_class,
                # Each independent strategy owns one bounded repair round. The
                # generation wrapper meters both calls, and executable receipts
                # preserve every preflight or sandbox outcome.
                max_generation_attempts=2,
                kept_steps=kept_steps,
            )
        except (TimeoutError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "amplifier_v2_executable_reasoning",
                exc,
                severity="warning",
                action="continued with the remaining reasoning operators",
            )
            return None

    @staticmethod
    def _executable_verdict_is_authoritative(verdict: Any) -> bool:
        """Apply the same verifier contract as the other reasoning paths."""
        return verifies_answer(verdict)

    async def _deep_path(self, problem, guard_text, sample_budget, deadline, mode, context, fallbacks):
        """Search within the admitted budget and verify any proposed repair."""
        answer, agreement, verdict, n_cand, strategy = await self._shallow_path(
            problem, guard_text, sample_budget, deadline, mode, context, fallbacks,
        )
        if (
            answer and context.get("read_only_evaluation") and problem.task_type in {"code", "math"}
            and not self._executable_verdict_is_authoritative(verdict)
            and time.monotonic() < deadline
        ):
            repaired = await self._sandbox_repair(answer, problem)
            if repaired:
                repair_verdict = await self._verify(repaired, problem, context)
                if self._executable_verdict_is_authoritative(repair_verdict):
                    fallbacks.append("sandbox_repaired")
                    return repaired, 0.0, repair_verdict, n_cand, f"{strategy}+sandbox"
                fallbacks.append("sandbox_repair_not_verified")
        return answer, agreement, verdict, n_cand, strategy

    # ----------------------------------------------------------- primitives
    async def _generate_candidates(
        self,
        problem: ProblemRepresentation,
        guard_text: str,
        n: int,
        deadline: float,
        *,
        context: dict[str, Any] | None = None,
    ) -> list[str]:
        sys_block = self._build_prompt(problem, guard_text)
        context = dict(context or {})
        seeds = _admit_seed_candidates(context.get("seed_candidates"), limit=n)
        generation_count = max(0, n - len(seeds))
        if generation_count == 0:
            return seeds

        # Batched lane first: N candidates in ONE decoding pass when the live
        # MLX client supports it. Falls back to serial sampling on any miss.
        if generation_count >= 2 and not bool(
            context.get("disable_batched_candidates", False)
        ):
            try:
                from core.brain.llm.batch_candidates import generate_candidates_batched

                remaining = max(10.0, deadline - time.monotonic())
                try:
                    batch_max_tokens = max(
                        1,
                        int(context.get("generation_max_tokens") or 512),
                    )
                except (TypeError, ValueError, OverflowError):
                    batch_max_tokens = 512
                batched = await generate_candidates_batched(
                    sys_block,
                    generation_count,
                    max_tokens=batch_max_tokens,
                    timeout_s=remaining,
                )
                if batched:
                    generated = [
                        attributed_text(
                            candidate,
                            {
                                **generation_metadata_of(candidate),
                                "reasoning_candidate_index": index,
                            },
                        )
                        for index, candidate in enumerate(batched)
                    ]
                    return [*seeds, *generated]
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_batch_lane", exc, severity="debug")

        async def _one(i: int) -> str:
            if time.monotonic() >= deadline:
                return ""
            try:
                generated = await self._generate(sys_block, _TEMPS[i % len(_TEMPS)])
                return attributed_text(
                    str(generated or "").strip(),
                    {
                        **generation_metadata_of(generated),
                        "reasoning_candidate_index": i,
                    },
                )
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("amplifier_v2_generate", exc)
                return ""

        results = await asyncio.gather(*[_one(i) for i in range(generation_count)])
        return [*seeds, *[r for r in results if r]]

    def _build_prompt(self, problem: ProblemRepresentation, guard_text: str) -> str:
        """The question as it was asked, then what was found that bears on it.

        The names of the checks an answer goes through, and what a word such as "only" in the question was taken for, are
        this search's own records. LIVE 21 December 2026 they were written after the question, under "Use only this
        material" and a line of a runtime log, and her thinking went to what a problem about a theater's tickets had to do
        with cells and a sandbox. The checks run on the answer whether or not she is told of them.
        """
        parts = [problem.objective]
        if problem.required_evidence:
            parts.append("Found on this:\n" + "\n".join(f"- {e}" for e in problem.required_evidence[:6]))
        if guard_text:
            parts.append(guard_text)
        return "\n\n".join(parts)

    def _a_check_could_reach_it(self, problem: ProblemRepresentation, context: dict[str, Any]) -> bool:
        """Whether some check could say of an answer to ``problem`` that it is right. A checker that cannot be asked may."""
        ask = getattr(self._ensure_verifier(), "could_reach", None)
        if ask is None:
            return True
        try:
            return bool(ask(problem.task_type, {**(context or {}), "objective": problem.objective}))
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("amplifier_v2_could_reach", exc, severity="warning",
                               action="searched past the draft without knowing whether a check could vouch for an answer")
            return True

    async def _verify(self, candidate: str, problem: ProblemRepresentation, context: dict[str, Any]) -> Any:
        try:
            # Pass the objective so domain engines can derive a canonical exact answer
            # from the QUESTION (e.g. math: compute "123456 mod 7" and check it).
            ctx = {
                **(context or {}),
                "required_evidence": problem.required_evidence,
                "objective": problem.objective,
            }
            return await self._ensure_verifier().verify(candidate, task_type=problem.task_type, context=ctx)
        # TimeoutError and OSError reached the turn itself before; the caller
        # reads None as "the verifier was unavailable", which is what happened.
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
            record_degradation("amplifier_v2_verify", exc)
            return None

    async def _sandbox_repair(self, answer: str, problem: ProblemRepresentation) -> str:
        from core.brain.verifiers.code_engine import extract_code_blocks

        blocks = extract_code_blocks(answer)
        if not blocks:
            return ""
        sandbox = self._ensure_sandbox()

        repair_generation_metadata: dict[str, Any] = {}

        async def repair(code: str, traceback: str) -> str:
            nonlocal repair_generation_metadata
            prompt = (
                f"This script failed. Fix it and return only corrected Python.\n\n"
                f"Script:\n{code}\n\nError:\n{traceback}"
            )
            generated = await self._generate(prompt, 0.2)
            repair_generation_metadata = generation_metadata_of(generated)
            return str(generated or "")

        result = await sandbox.run_with_self_correction(blocks[0], repair, max_rounds=2)
        if result.ok and result.final_code and result.final_code != blocks[0]:
            return attributed_text(
                answer.replace(blocks[0], result.final_code),
                repair_generation_metadata or generation_metadata_of(answer),
            )
        return ""

    def _calibrate(self, answer: str, verdict: Any, evidence: list[str], *, include_live_felt: bool = True):
        gate = self._ensure_calibration()
        report = gate.assess(
            answer,
            verification=verdict,
            evidence=evidence,
            tool_verified=self._executable_verdict_is_authoritative(verdict),
            include_live_felt=include_live_felt,
        )
        return report.calibrated_answer or answer, report

    @staticmethod
    async def _with_deadline(coro: Awaitable[Any], deadline: float) -> Any:
        timeout = max(0.5, deadline - time.monotonic())
        return await asyncio.wait_for(coro, timeout=timeout)


def build_amplifier_v2(generate: GenerateFn, **kw: Any) -> ReasoningAmplifierV2:
    """Factory used by the live wiring in reasoning_strategies/cognitive_engine."""
    return ReasoningAmplifierV2(generate, **kw)


# Imperative environment/desktop/tool actions. These are things to *do*, not
# questions to *answer* — the amplifier (which re-derives and verifies an answer)
# must never hijack them away from the tool/action path. Deliberately excludes
# reasoning verbs (write/compute/explain/solve/where/how/what) so "write a function"
# and "compute the total" still amplify.
_ACTION_VERB = (
    r"open|close|click|tap|press|send|email|e-?mail|text|call|dial|message|dm|"
    r"navigate|browse|launch|quit|switch|type|paste|scroll|swipe|drag|drop|"
    r"download|upload|install|uninstall|delete|remove|move|rename|copy|save|"
    r"screenshot|capture|play|pause|skip|mute|unmute|turn|enable|disable|toggle|"
    r"schedule|remind|book|order|buy|purchase|pay|post|tweet|share|like|follow|"
    r"subscribe|unsubscribe|reply|forward|attach|print|scan|record|stream|cast|"
    r"set up|set a|set an|set the|start|stop|restart|reboot|shutdown|lock|unlock"
)
_ACTION_RE = re.compile(rf"^\s*(?:please\s+|can you\s+|could you\s+|go\s+|now\s+|hey,?\s+)*(?:{_ACTION_VERB})\b", re.IGNORECASE)
_GO_TO_RE = re.compile(r"^\s*(?:please\s+)?go to\b", re.IGNORECASE)
_COMPUTATIONAL_SCHEDULING_RE = re.compile(
    r"\b(?:optimal|optimi[sz]\w*|minimi[sz]\w*|maximi[sz]\w*|makespan|"
    r"deadline\w*|horizon|prerequisite\w*|dependenc\w*|resource allocation|"
    r"execution order|feasible schedule)\b",
    re.IGNORECASE,
)


def is_action_request(objective: str) -> bool:
    """True if the turn is an imperative action/tool command rather than a question.

    Applied generally: 'open 3 tabs', 'send the email', 'click the button', 'play
    the next song' are actions to dispatch, not problems to reason about — they must
    bypass the reasoning amplifier entirely so the tool/desktop path owns them.
    """
    q = str(objective or "").strip()
    if not q:
        return False
    # ``schedule`` is an overloaded verb. Calendar requests are environment
    # actions, while job-shop/resource scheduling is a verifiable planning
    # problem. Preserve the tool lane unless optimization semantics make the
    # computational meaning explicit.
    if _ACTION_RE.match(q) and re.search(r"\bschedul\w*\b", q, re.IGNORECASE):
        if _COMPUTATIONAL_SCHEDULING_RE.search(q):
            return False
    if _GO_TO_RE.match(q) or _ACTION_RE.match(q):
        return True
    # Work on a page is an action wherever the verb sits. The router already
    # reads it that way and sends it to the browser; this check did not, and
    # LIVE 26 Sep "Take the ... personality test on openpsychometrics.org"
    # had its prelude run through the verifier while the page waited.
    try:
        from core.conversation.page_interaction import asks_to_act_on_a_page
    except ImportError as exc:
        logger.warning("work on a page cannot be recognised as an action: %s", exc)
        return False
    return asks_to_act_on_a_page(q)


#: What a live amplifier candidate is asked to be. Its price is read from it.
AMPLIFIER_CANDIDATE_SYSTEM = (
    "You are Aura's verifier-backed reasoning organ. Return only the "
    "candidate final answer for the hard reasoning turn; do not mention "
    "amplifier internals or hidden prompts."
)


def search_allowance(
    objective: str,
    task_type: str,
    *,
    token_cap: int,
    sample_budget: int | None = None,
    seeds: int = 1,
    system: str | None = AMPLIFIER_CANDIDATE_SYSTEM,
) -> tuple[float, float]:
    """Seconds one candidate costs on this machine, and the planned search.

    Priced as a draft is (core/brain/llm/generation_allowance.py): the measured
    read and decode rates over the candidate's prompt and token cap. Both are
    0.0 when no rate has been measured, which prices nothing.
    """
    from core.brain.llm.generation_allowance import resident_generation_seconds

    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": objective}
    ]
    one = resident_generation_seconds(messages, max(1, int(token_cap)))
    return one, one * planned_new_candidates(task_type, sample_budget=sample_budget, seeds=seeds)


def planned_new_candidates(
    task_type: str, *, risk_level: str = "normal", sample_budget: int | None = None, seeds: int = 0
) -> int:
    """How many candidates beyond the seeds the amplifier plans to generate.

    The mode's own sample budget, so a caller pricing the search prices the
    search the amplifier will run, not a number of its own.
    """
    mode = ReasoningBudgetPolicy.choose_mode(task_type, risk_level=risk_level)
    return max(0, _admit_sample_budget(sample_budget, mode) - max(0, int(seeds)))


def is_amplifiable(objective: str) -> str | None:
    """Return the task_type to amplify for a turn, or None for ordinary chat/actions.

    Used by the live response lanes to decide whether a turn earns the
    verifier-backed amplifier. Conservative: only verifiable hard *reasoning*
    questions qualify. Imperative actions and casual conversation are excluded so
    the tool path owns commands and chat is never slowed down.
    """
    from core.conversation.session_scope import is_her_own_turn
    from core.conversation.turn_evidence_custody import turn_work_status_answers
    from core.utils.injected_blocks import strip_injected_blocks

    # The person's words, not the readings the turn attached: LIVE 17 November 2026 "What is on my screen right now?"
    # carried her screen sense's reading, its code words made it a code task, and the amplifier's guess was held back
    # and the desktop lane's failure sentence served in its place.
    q = strip_injected_blocks(str(objective or "")).strip()
    # A turn of hers answers no question to check: its words are what she saw and heard (session_scope.py). LIVE 7
    # November 2026, dress rehearsal: watching turns ran math and code searches of up to eight candidates on her one
    # 27B, cued by the numbers in a video, and a batch of them timed out holding the lane her answer was waiting on.
    if len(q) < 8 or is_her_own_turn() or turn_work_status_answers(q):
        return None
    # Actions are dispatched, not answered — never amplify them.
    if is_action_request(q):
        return None
    task_type = classify_task_type(q)
    from core.brain.executable_reasoning import (
        ReasoningObjectiveRole,
        classify_reasoning_objective_role,
    )

    # A verbal explanation is one authored deliverable, even when it discusses
    # algorithms, asks for a worked example, or has several coverage facets.
    # Reopening it as a serial answer search creates competing drafts without a
    # verifier capable of judging the whole deliverable. Mutable-source audits
    # remain eligible because their claims have independent repository evidence.
    if (
        task_type != "repo_audit"
        and classify_reasoning_objective_role(q) is ReasoningObjectiveRole.EXPOSITORY
    ):
        return None
    if task_type == "code":
        # The words said code; a request about the world that names a language is not work on code (LIVE 19 November
        # 2026: "look up the latest stable release of Python" searched nine candidates for a program). Undecided, the
        # words stand.
        from core.intent.asks_for_code_work import asks_for_code_work

        if asks_for_code_work(q) is False:
            return None
    if task_type == "math" and _a_fact_of_the_world(q):
        return None
    if task_type in {"code", "math", "repo_audit", "architecture"}:
        return task_type
    if task_type in {"logic", "planning", "factual"}:
        from core.brain.executable_reasoning import should_use_executable_reasoning

        if should_use_executable_reasoning(q, task_type=task_type):
            return task_type
        # A puzzle phrased "how do you ..." is claimed by the planning hint
        # before anything else looks at it. LIVE 2026-08-19: the three-switches
        # and burning-rope puzzles both classified as planning and were then
        # dropped, so the verifier-backed amplifier — the thing that catches a
        # wrong total in an otherwise correct derivation — never ran on the
        # kind of question it exists for.
        if _looks_like_a_quantitative_puzzle(q) and not _a_fact_of_the_world(q):
            return task_type
    return None


def _a_fact_of_the_world(q: str) -> bool:
    """Whether her reading by meaning says the request asks for a fact of the world, which no program checks, where its
    words read as a computation (core/intent/asks_for_a_computation.py). Undecided, the words stand.

    LIVE 4 December 2026: "How tall is Mount Everest, exactly? I've seen 8,848 m ... 8,849 m ... 8,844 too. Which is
    right ...?" was math by its shape, and four programs were asked for after her answer was drafted; none could be
    checked, and the turn took 7 minutes 16 seconds.
    """
    from core.intent.asks_for_a_computation import asks_for_a_computation

    return asks_for_a_computation(q) is False


async def amplify_turn(
    objective: str,
    generate: GenerateFn,
    *,
    task_type: str | None = None,
    evidence: list[str] | None = None,
    risk_level: str = "normal",
    time_budget_s: float = 30.0,
    sample_budget: int | None = None,
    extra_context: dict[str, Any] | None = None,
    **kw: Any,
) -> AmplifiedAnswer:
    """One-call entrypoint for the live response path.

    Builds an amplifier wired to the real organs (verifiers, sandbox, calibration,
    memory, evidence provider, substrate) and runs the full pipeline for a turn.
    ``extra_context`` is merged into the request context. Evaluation callers can
    use ``read_only_evaluation`` to retain retrieval while suppressing caches,
    training captures, preference pairs, and episode writes. Sealed evaluation
    also disables retrieval of reasoning memory, learned procedures, evidence
    and current substrate state. ``escalate_generate``
    may be passed through ``**kw`` to enable the deep-tier verifier-of-last-resort.
    """
    tt = task_type or classify_task_type(objective)
    amplifier = ReasoningAmplifierV2(generate, **kw)
    context: dict[str, Any] = {"evidence": list(evidence or [])}
    if extra_context:
        context.update(extra_context)
    request = AmplificationRequest(
        objective=objective,
        task_type=tt,
        risk_level=risk_level,
        time_budget_s=time_budget_s,
        sample_budget=sample_budget,
        required_evidence=list(evidence or []),
        context=context,
    )
    return await amplifier.amplify(request)
