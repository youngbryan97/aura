"""Live, outcome-grounded intake for the shared semantic-development cycle.

This adapter receives pre-execution metadata and the executor's observation
of the adapter protocol. World-state verification has its own evidence lane.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from core.cognition.concept_formation import get_concept_formation_engine
from core.cognition.concept_handle import get_concept_registry
from core.cognition.indirect_meaning import (
    IndirectReading,
    PragmaticEpisode,
    PragmaticEvidence,
    SourcePassage,
)
from core.cognition.indirect_meaning_proposals import consult_indirect_meaning
from core.cognition.semantic_development import SemanticCase, SemanticDevelopment
from core.language.contextual_usage import (
    MeaningFeedback,
    UsageEvent,
    lexical_terms,
    source_text_digest,
)
from core.runtime.lockdep import checked_thread_semaphore
from core.security.structural_redaction import redact_text

logger = logging.getLogger("Aura.SemanticDevelopment")
_OUTCOME = "skill_terminal_adapter_return"
_SERVICE: SemanticDevelopment | None = None
_SERVICE_INIT = checked_thread_semaphore(
    "core.cognition.semantic_runtime.singleton", budget_s=30.0,
)
_SAVE_EVERY = 16
_DISCOVER_EVERY = 32


@dataclass(frozen=True, slots=True)
class SkillTrial:
    """One proposed action and the features available before its result."""

    source_id: str
    context_id: str
    features: dict[str, Any]
    prediction_ids: tuple[str, ...]


def get_semantic_development() -> SemanticDevelopment:
    global _SERVICE
    if _SERVICE is not None:
        return _SERVICE
    if not _SERVICE_INIT.acquire():
        raise TimeoutError("semantic development is still opening its evidence")
    try:
        if _SERVICE is None:
            _SERVICE = SemanticDevelopment(
                registry=get_concept_registry(),
                concept_engine=get_concept_formation_engine(),
                durable_usage=True,
            )
        return _SERVICE
    finally:
        _SERVICE_INIT.release()


def admitted_chat_usage_context(session_id: str) -> str | None:
    """Address evidence by the same authorized scope that owns chat recall."""
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    if (scope is None or not session_id or scope.session_id != session_id
            or not scope.principal_id or not scope.principal_surface):
        return None
    key = json.dumps((scope.principal_surface, scope.principal_id, scope.session_id), ensure_ascii=True)
    return "chat:admitted:" + hashlib.sha256(key.encode()).hexdigest()


def _chat_usage_identity(session_id: str, turn_id: str) -> tuple[str, str]:
    if context_id := admitted_chat_usage_context(session_id):
        turn = (context_id + "\0" + turn_id).encode("utf-8", errors="surrogatepass")
        return "chat:admitted:" + hashlib.sha256(turn).hexdigest(), context_id
    # Standalone lexical exposures retain their earlier identifiers. The
    # foreground reader requires principal-bound custody for interpretation.
    source_id = "chat:" + hashlib.sha256(
        (session_id + "\0" + turn_id).encode("utf-8", errors="replace")
    ).hexdigest()[:32]
    context_id = "chat:" + hashlib.sha256(
        session_id.encode("utf-8", errors="replace")
    ).hexdigest()[:32]
    return source_id, context_id


def chat_pragmatic_evidence(text: str, *, session_id: str, turn_id: str) -> dict[str, Any] | None:
    """Read scoped pragmatic evidence only for the observed source of this turn."""
    service = _SERVICE
    if service is None or not turn_id or admitted_chat_usage_context(session_id) is None:
        return None
    source_id, context_id = _chat_usage_identity(session_id, turn_id)
    return service.observed_pragmatic_evidence(source_id, context_id, source_text_digest(text), as_of=time.time())


def record_chat_usage(text: str, *, session_id: str, turn_id: str = "") -> bool:
    """Retain bounded user exposure; no meaning or affect is inferred from it."""
    _redacted, contains_sensitive_text = redact_text(text)
    if contains_sensitive_text or not lexical_terms(text):
        return False
    source_id, context_id = _chat_usage_identity(session_id, turn_id or str(uuid.uuid4()))
    service = get_semantic_development()
    event = UsageEvent.from_text(source_id, context_id, text,
                                 setting="conversation", speaker="user")
    added = service.observe_usage(event)
    if not service.retains_usage_incrementally:
        service.save()
    return added


def record_contextual_usage(event: UsageEvent) -> bool:
    """Persist typed observations from another sensor or action owner."""
    service = get_semantic_development()
    added = service.observe_usage(event)
    if not service.retains_usage_incrementally:
        service.save()
    return added


def record_attributed_meaning(feedback: MeaningFeedback) -> bool:
    """Persist a later reading without converting it to an objective fact."""
    service = get_semantic_development()
    added = service.observe_meaning_feedback(feedback)
    if not service.retains_usage_incrementally:
        service.save()
    return added


def assess_indirect_episode(
    episode: PragmaticEpisode, readings: tuple[IndirectReading, ...],
    evidence: tuple[PragmaticEvidence, ...], *, as_of: float | None = None,
) -> dict[str, Any]:
    """Run the source-bound comparison through Aura's retained usage store."""
    return get_semantic_development().assess_indirect_episode(
        episode, readings, evidence, as_of=as_of)


def propose_indirect_bridges(
    episode: PragmaticEpisode, *, as_of: float | None = None,
    max_results: int = 16,
) -> dict[str, Any]:
    """Find candidate correspondences from retained observations."""
    return get_semantic_development().propose_indirect_bridges(
        episode, as_of=as_of, max_results=max_results)


async def consult_indirect_episode(
    utterance: UsageEvent, context: tuple[UsageEvent, ...],
    passages: tuple[SourcePassage, ...], *, advisor: Any = None,
    deadline_s: float | None = None,
) -> dict[str, Any]:
    """Let the local cortex propose graphs for sources Aura already retained."""
    service = get_semantic_development()
    events = (utterance, *context)
    service.require_retained_usage(events)
    result = await consult_indirect_meaning(
        utterance, context, passages, advisor=advisor, deadline_s=deadline_s)
    service.require_retained_usage(events)
    if result.get("status") == "source_cited_hypotheses":
        text_by_source = {passage.source_id: passage.text for passage in passages}
        evidence = {}
        for event in events:
            for relation in sorted(event.relations, key=lambda row: row.observed_at):
                if relation.source_id != event.source_id or relation.kind not in {"observation", "claim"}:
                    continue
                kind = "observation" if relation.kind == "observation" else "report"
                key = (relation.proposition, relation.polarity, event.source_id, kind)
                evidence.setdefault(key, PragmaticEvidence(
                    relation.proposition, relation.polarity, event.source_id, kind,
                    max(event.observed_at, relation.observed_at), text_by_source[event.source_id], relation,
                ))
        result["assessment"] = service.assess_indirect_episode(
            result["episode"], result["readings"], tuple(evidence.values()))
    return result


def prepare_skill_trial(
    skill_name: str, params: dict[str, Any], context: dict[str, Any]
) -> SkillTrial:
    """Commit compatible hypotheses before the skill is actually invoked."""
    service = get_semantic_development()
    source_id = "skill:" + str(uuid.uuid4())
    context_id = "skill:" + skill_name
    features = {
        "skill": skill_name,
        "origin": str(context.get("origin") or "unknown")[:64],
        "effect_scope": str(context.get("effect_scope") or "unknown")[:64],
        "parameter_count": min(len(params), 64),
    }
    for name, value in sorted(params.items())[:16]:
        if isinstance(name, str) and name.isidentifier() and len(name) <= 48:
            features["parameter_type:" + name] = type(value).__name__
    predicted = []
    for proposal_id in service.eligible_proposals(_OUTCOME, features, context_id=context_id):
        try:
            predicted.append(service.commit_prediction(
                proposal_id, source_id=source_id, context_id=context_id,
                features=features))
        except ValueError as exc:
            logger.debug("Skill hypothesis had no eligible prospective path: %s", exc)
    if predicted:
        service.save()
    return SkillTrial(source_id, context_id, features, tuple(predicted))


def complete_skill_trial(trial: SkillTrial, returned_ok: bool | None) -> None:
    """Settle predictions about the adapter protocol after a terminal return."""
    service = get_semantic_development()
    if returned_ok is None:
        if service.close_unobserved(trial.source_id, trial.context_id, _OUTCOME):
            service.save()
        return
    case = SemanticCase(
        trial.source_id, trial.context_id, _OUTCOME,
        returned_ok, trial.features,
    )
    if not service.observe(case):
        return
    count = service.observation_count
    if count >= 3 * service.min_support and count % _DISCOVER_EVERY == 0:
        finding = service.test(_OUTCOME)
        logger.info("Skill-outcome semantic trial: %s", finding["status"])
        proposed = service.propose_from_fit(_OUTCOME)
        logger.debug("Fit-derived skill hypotheses prepared: %d", len(proposed))
    if trial.prediction_ids or count % _SAVE_EVERY == 0:
        service.save()


__all__ = ["SkillTrial", "admitted_chat_usage_context", "assess_indirect_episode", "chat_pragmatic_evidence", "complete_skill_trial",
           "consult_indirect_episode",
           "get_semantic_development",
           "prepare_skill_trial", "propose_indirect_bridges",
           "record_attributed_meaning", "record_chat_usage",
           "record_contextual_usage"]
