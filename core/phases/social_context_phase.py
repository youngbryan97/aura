from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any

from core.container import ServiceContainer
from core.kernel.bridge import Phase
from core.runtime.cognitive_contract import (
    BranchSpec,
    CognitiveTransformContract,
    register_contract,
)
from core.runtime.errors import FallbackClassification, record_degradation
from core.runtime.service_access import optional_service
from core.service_names import ServiceNames
from core.state.aura_state import AuraState

logger = logging.getLogger("Aura.SocialContextPhase")

_SOCIAL_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    OSError,
    ConnectionError,
    TimeoutError,
)


def _record_social_degradation(
    error: BaseException,
    *,
    action: str,
    stage: str,
    severity: str = "warning",
) -> None:
    try:
        record_degradation(
            "social_context_phase",
            error,
            severity=severity,  # type: ignore[arg-type]
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            extra={"stage": stage},
        )
    except TypeError:
        record_degradation(
            "social_context_phase",
            error,
            severity=severity,  # type: ignore[arg-type]
            action=action,
        )


def _safe_text(value: Any, *, max_chars: int = 60_000) -> str:
    if value is None:
        return ""
    try:
        text = str(value)
    except (RuntimeError, TypeError, ValueError):
        return ""
    text = text.replace("\x00", "").strip()
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def _safe_float(value: Any, default: float = 0.5) -> float:
    try:
        parsed = float(value if value is not None else default)
    except (RuntimeError, TypeError, ValueError):
        parsed = default
    return min(1.0, max(0.0, parsed))


def _ensure_modifiers(state: AuraState) -> dict[str, Any]:
    modifiers = getattr(state.cognition, "modifiers", None)
    if not isinstance(modifiers, dict):
        modifiers = {}
        state.cognition.modifiers = modifiers
    return modifiers


def _service_get(container: Any, name: str, default: Any = None) -> Any:
    getter = getattr(container, "get", None)
    if callable(getter):
        return getter(name, default=default)
    return default


class SocialContextPhase(Phase):
    """
    Phase to inject social context from Ava (SocialModelingEngine).
    Ensures that Aura's responses are tailored to the user's communication style.
    """

    def __init__(self, container: Any = None):
        super().__init__(kernel=container)
        self.container = container or ServiceContainer

    async def execute(self, state: AuraState, objective: str | None = None, **kwargs) -> AuraState:
        """
        Analyze social context for a user turn and write response-shaping modifiers.
        """
        objective_text = _safe_text(objective)
        if not objective_text:
            return state

        try:
            ava = _service_get(self.container, ServiceNames.AVA, default=None)
        except _SOCIAL_RECOVERABLE_ERRORS as exc:
            ava = None
            _record_social_degradation(
                exc,
                action="continued with the other social observations after Ava service lookup failed",
                stage="ava_lookup",
            )

        modifiers = _ensure_modifiers(state)
        if state.cognition.current_origin in ("user", "voice", "admin") and ava:
            await self._analyze_user_message(ava, objective_text)

        for old in ("mirror_length_target", "interaction_style", "desired_brevity", "lexical_mirror"):
            modifiers.pop(old, None)
        if ava:
            self._synchronize_ava_context(ava, modifiers)
        self._apply_theory_of_mind_register(modifiers)
        if state.cognition.current_origin in ("user", "voice", "admin"):
            await self._read_pragmatic_evidence(modifiers, objective_text)
        return state

    async def _read_pragmatic_evidence(self, modifiers: dict[str, Any], message: str) -> None:
        """Carry this turn's attributable observations without diagnosing the speaker."""
        for name in ("pragmatic_evidence", "communicative_stance", "stance_confidence",
                     "take_literally", "stance_factual_conflict", "flagged_false_claim"):
            modifiers.pop(name, None)
        try:
            from core.cognition.semantic_runtime import chat_pragmatic_evidence
            from core.conversation.session_scope import (
                current_conversation_session,
                current_conversation_turn,
                current_user_question,
            )

            session_id, turn_id = current_conversation_session(), current_conversation_turn()
            if session_id and turn_id:
                reading = await asyncio.to_thread(
                    chat_pragmatic_evidence, current_user_question() or message, session_id=session_id, turn_id=turn_id,
                )
                if reading is not None:
                    modifiers["pragmatic_evidence"] = {**reading, "turn_id": turn_id, "session_id": session_id}
        except _SOCIAL_RECOVERABLE_ERRORS as exc:
            _record_social_degradation(
                exc, action="continued with the other social observations", stage="pragmatic_evidence",
            )

    async def _analyze_user_message(self, ava: Any, objective: str) -> None:
        analyzer = getattr(ava, "analyze_message", None)
        if not callable(analyzer):
            return
        try:
            result = analyzer(objective)
            if inspect.isawaitable(result):
                await result
        except _SOCIAL_RECOVERABLE_ERRORS as exc:
            _record_social_degradation(
                exc,
                action="continued social cue injection after Ava message analysis failed",
                stage="ava_analysis",
            )

    def _synchronize_ava_context(self, ava: Any, modifiers: dict[str, Any]) -> None:
        context_provider = getattr(ava, "get_context_injection", None)
        if not callable(context_provider):
            return
        try:
            injection = _safe_text(context_provider(), max_chars=4_000)
        except _SOCIAL_RECOVERABLE_ERRORS as exc:
            _record_social_degradation(
                exc,
                action="continued with the other social observations after Ava context injection failed",
                stage="ava_context",
            )
            return
        if injection and modifiers.get("social_context") != injection:
            modifiers["social_context"] = injection
            logger.debug("Social context synchronized: %s", injection)

    def _apply_theory_of_mind_register(self, modifiers: dict[str, Any]) -> None:
        try:
            estimator = _service_get(self.container, "other_agent_model", default=None)
            if estimator is None:
                estimator = optional_service("other_agent_model")
            agent_id = str(getattr(estimator, "active_agent_id", "") or "")
            if estimator and agent_id and hasattr(estimator, "cognitive_snapshot"):
                snapshot = estimator.cognitive_snapshot(agent_id)
                recommendation = snapshot.get("recommendation")
                recommendation = recommendation if isinstance(recommendation, dict) else {}
                modifiers["social_state_confidence"] = _safe_float(
                    snapshot.get("confidence"),
                    default=0.0,
                )
                modifiers["social_state_is_hypothesis"] = True
                if recommendation.get("slow_down"):
                    modifiers["relational_register"] = "repair"
                elif recommendation.get("offer_reassurance"):
                    modifiers["relational_register"] = "careful"
                else:
                    modifiers["relational_register"] = "neutral"
                return

            # No exact active estimator means no person-specific social claim.
            return
        except _SOCIAL_RECOVERABLE_ERRORS as exc:
            _record_social_degradation(
                exc,
                action="continued without a calibrated register for this person",
                stage="theory_of_mind",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Declared semantics. See core/runtime/cognitive_contract.py.
#
# `writes` is MEASURED — tools/observe_phase_writes.py ran this phase against a
# real AuraState and recorded which fields moved. It is not a reading of the
# code, which is how a declaration ends up describing what the author believed.

register_contract(
    CognitiveTransformContract(
        name="SocialContextPhase",
        version="1.0",
        module=__name__,
        purpose=(
            "Establish who is being spoken to and how, and express it as "
            "modifiers the rest of the tick can read."
        ),
        reads=("cognition.working_memory", "identity.relationships"),
        writes=("cognition.modifiers",),
        preconditions=("state carries a cognition block",),
        branches=(
            BranchSpec(
                "known_interlocutor",
                "the speaker resolves to a known relationship",
                "apply that relationship's social modifiers",
            ),
            BranchSpec(
                "unknown_interlocutor",
                "no relationship resolves",
                "apply default social modifiers",
            ),
        ),
        calibration_source=(
            "writes measured by tools/observe_phase_writes.py"
            "; reads reach state through this phase's delegate rather than appearing in this module, so they are declared from the delegate's behaviour and not checkable by scanning this file alone"
        ),
    )
)
