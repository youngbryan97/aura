"""Typed conversation memory for actions Aura actually attempted.

An action receipt is authoritative for the turn that produced it. This module
reduces that receipt to a bounded, non-sensitive episode that can remain
attached to the same conversation exchange and ground later questions about
what happened.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from core.language.action_outcome import (
    action_outcome_question,
    episode_nominals,
    past_reaction_target,
)
from core.runtime.tool_result_contracts import (
    tool_execution_outcome,
    tool_receipt_is_unconfirmed,
    tool_requires_reconciliation,
)

__all__ = [
    "ActionEpisode",
    "action_episode_from_execution",
    "action_episode_grounding",
    "action_episode_reply",
    "is_action_episode_question",
    "select_action_episode",
]

_MAX_OBJECTIVE_CHARS = 500
_MAX_DETAIL_CHARS = 600
_MAX_SUMMARY_CHARS = 800
_MAX_EVIDENCE_REFS = 12
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RETRIEVAL_STOPWORDS = frozenset(
    {
        "a", "about", "an", "and", "can", "could", "did", "do", "does",
        "explain", "for", "how", "i", "it", "me", "of", "please", "that",
        "the", "there", "this", "to", "was", "what", "why", "you",
    }
)
_OUTCOME_TERMS = frozenset(
    "attempt action task run operation process earlier before previous previously last time know tell exactly "
    "again actually already once fail failed failing break broke broken wrong work worked happen happened "
    "turn turned out go went stop stopped error crash crashed finish finished complete completed succeed succeeded".split()
)


def _text(value: Any, *, limit: int) -> str:
    try:
        text = " ".join(str(value or "").split())
    except (RuntimeError, TypeError, ValueError):
        return ""
    return text[:limit]


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        return 0


def _first_detail(*containers: Mapping[str, Any]) -> tuple[str, str]:
    for key in ("error", "failure_reason", "blocked_reason", "reason"):
        for container in containers:
            value = _text(container.get(key), limit=_MAX_DETAIL_CHARS)
            if value:
                return key, value
    for container in containers:
        value = _text(container.get("status"), limit=120)
        if value and value.casefold() not in {"failed", "error", "false"}:
            return "status", value
    return "", ""


def _receipt_refs(result: Mapping[str, Any]) -> tuple[str, ...]:
    refs: list[str] = []
    receipts = result.get("receipts")
    if not isinstance(receipts, list):
        return ()
    for receipt in receipts:
        if not isinstance(receipt, Mapping):
            continue
        for key in (
            "durable_receipt_id", "receipt_id", "tool_receipt_id", "governance_receipt_id",
            "action_id", "execution_id",
        ):
            value = _text(receipt.get(key), limit=160)
            if value and value not in refs:
                refs.append(value)
                break
        if len(refs) >= _MAX_EVIDENCE_REFS:
            break
    return tuple(refs)


@dataclass(frozen=True, slots=True)
class ActionEpisode:
    """A bounded causal account of one attempted action."""

    objective: str
    capability: str
    status: str
    succeeded: bool
    failure_kind: str = ""
    failure_detail: str = ""
    summary: str = ""
    steps_completed: int = 0
    steps_requested: int = 0
    evidence_refs: tuple[str, ...] = ()
    recorded_at: float = 0.0
    authority_kind: str = ""
    authority_proven: bool = False
    authority_reason: str = ""
    observed_outcome: str = ""
    account: tuple[str, ...] = ()
    activity: str = ""
    reaction: tuple[str, ...] = ()
    appraisal_event_id: str = ""

    @property
    def recorded_open_outcome(self) -> bool:
        return (
            self.authority_kind == "governed_action_episode"
            and not self.authority_proven
            and self.authority_reason in {"effect_requires_reconciliation", "action_outcome_unconfirmed"}
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Any) -> ActionEpisode | None:
        if not isinstance(value, Mapping):
            return None
        objective = _text(value.get("objective"), limit=_MAX_OBJECTIVE_CHARS)
        capability = _text(value.get("capability"), limit=120)
        status = _text(value.get("status"), limit=160)
        succeeded = value.get("succeeded")
        if not objective or not capability or not status or type(succeeded) is not bool:
            return None
        refs = value.get("evidence_refs")
        evidence_refs = tuple(
            text
            for item in (refs if isinstance(refs, (list, tuple)) else ())
            if (text := _text(item, limit=160))
        )[:_MAX_EVIDENCE_REFS]
        try:
            recorded_at = float(value.get("recorded_at") or 0.0)
        # not a failure: a value that is not a number is not one this can read.
        except (TypeError, ValueError):
            recorded_at = 0.0
        return cls(
            objective=objective,
            capability=capability,
            status=status,
            succeeded=succeeded,
            failure_kind=_text(value.get("failure_kind"), limit=80),
            failure_detail=_text(value.get("failure_detail"), limit=_MAX_DETAIL_CHARS),
            summary=_text(value.get("summary"), limit=_MAX_SUMMARY_CHARS),
            steps_completed=_nonnegative_int(value.get("steps_completed")),
            steps_requested=_nonnegative_int(value.get("steps_requested")),
            evidence_refs=evidence_refs,
            recorded_at=recorded_at,
            authority_kind=_text(value.get("authority_kind"), limit=120),
            authority_proven=value.get("authority_proven") is True,
            authority_reason=_text(value.get("authority_reason"), limit=200),
            observed_outcome=_text(value.get("observed_outcome"), limit=100),
            account=_paragraphs(value.get("account")),
            activity=_text(value.get("activity"), limit=100),
            reaction=_paragraphs(value.get("reaction")),
            appraisal_event_id=_text(value.get("appraisal_event_id"), limit=160),
        )


def _paragraphs(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(part for raw in value if isinstance(raw, str) and (part := _text(raw, limit=_MAX_DETAIL_CHARS)))


def _verified_action_account(result: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read the single observed account in independently checked step receipts."""
    from core.epistemics.turn_effects import receipt_verifies_effect

    receipts = result.get("receipts")
    if not isinstance(receipts, list):
        return {}
    accounts = []
    for item in receipts:
        step = _mapping(item)
        if not receipt_verifies_effect(step, adapter_output=True):
            continue
        payload = _mapping(step.get("result"))
        account = _mapping(payload.get("action_account"))
        if _paragraphs(account.get("paragraphs")):
            accounts.append(account)
    return accounts[0] if len(accounts) == 1 else {}


def recorded_action_account(result: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    """Read the outcome and narrative of a checked action."""
    account = _verified_action_account(result)
    return _text(account.get("outcome"), limit=100), _paragraphs(account.get("paragraphs"))


def action_episode_from_execution(
    objective: str,
    execution: Any,
    *,
    capability: str,
    authority_kind: str = "",
    authority_proven: bool = False,
    authority_reason: str = "",
) -> ActionEpisode | None:
    """Build an episode from a governed capability result."""
    outer = _mapping(execution)
    if not outer:
        return None
    result = _mapping(outer.get("result"))
    outcome = outer.get("ok")
    succeeded = outcome is True
    inner = result if "ok" in result else {**result, "ok": outcome}
    if tool_requires_reconciliation(outer):
        authority_proven = False
        authority_reason = "effect_requires_reconciliation"
    elif type(outcome) is not bool:
        authority_proven = False
        authority_reason = "missing_explicit_outcome"
    else:
        readings = tuple(tool_execution_outcome(envelope).partition(":")[0] for envelope in (outer, inner))
        if tool_receipt_is_unconfirmed(outer) or "unknown" in readings:
            authority_proven = False
            authority_reason = "action_outcome_unconfirmed"
        elif any((reading == "ok") != succeeded for reading in readings):
            authority_proven = False
            authority_reason = "conflicting_action_outcomes"
    status = _text(
        outer.get("status") or result.get("status") or ("completed" if succeeded else "failed"),
        limit=160,
    )
    failure_kind, failure_detail = ("", "")
    if not succeeded:
        failure_kind, failure_detail = _first_detail(outer, result)
    account = _verified_action_account(result) if authority_proven and succeeded else {}
    return ActionEpisode(
        objective=_text(objective, limit=_MAX_OBJECTIVE_CHARS),
        capability=_text(capability, limit=120),
        status=status,
        succeeded=succeeded,
        failure_kind=failure_kind,
        failure_detail=failure_detail,
        summary=_text(
            result.get("evidence") or result.get("summary"),
            limit=_MAX_SUMMARY_CHARS,
        ),
        steps_completed=_nonnegative_int(result.get("steps_completed")),
        steps_requested=_nonnegative_int(result.get("steps_requested")),
        evidence_refs=_receipt_refs(result),
        recorded_at=time.time(),
        authority_kind=_text(authority_kind, limit=120),
        authority_proven=authority_proven is True,
        authority_reason=_text(authority_reason, limit=200),
        observed_outcome=_text(account.get("outcome"), limit=100),
        account=_paragraphs(account.get("paragraphs")),
        activity=_text(account.get("activity"), limit=100),
        reaction=_paragraphs(account.get("reaction")),
        appraisal_event_id=_text(account.get("appraisal_event_id"), limit=160),
    )


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN_RE.findall(str(text or "").casefold())
        if len(token) > 1 and token not in _RETRIEVAL_STOPWORDS
    }


def select_action_episode(
    question: str,
    episodes: Iterable[ActionEpisode],
    *,
    previous: ActionEpisode | None = None,
) -> ActionEpisode | None:
    """Select the recent action episode referred to by an outcome question."""

    relation = action_outcome_question(question)
    if not relation.asks_about_outcome:
        return None
    episodes = list(episodes)
    if any(episode.account for episode in episodes):
        target = episode_nominals(question)
        if target:
            matched = []
            for episode in episodes:
                operands = episode_nominals(episode.objective)
                if operands is not None and target <= operands | {(name, "") for name, _ in operands}:
                    matched.append(episode)
            if any(episode.account for episode in matched):
                return matched[0] if len(matched) == 1 else None
    question_terms = _tokens(question) - _OUTCOME_TERMS
    if not question_terms:
        return previous if relation.referential else None
    scored = []
    for recency, episode in enumerate(episodes):
        if episode.account:
            continue
        terms = _tokens(episode.objective)
        overlap = len(question_terms & terms)
        if overlap:
            is_failure = episode.authority_proven and not episode.succeeded
            scored.append((overlap, relation.asks_about_failure and is_failure, recency, episode))
    if not scored:
        return None
    return max(scored, key=lambda item: item[:3])[3]


def select_reaction_episode(
    target: str, episodes: Iterable[ActionEpisode], *, previous: ActionEpisode | None,
) -> ActionEpisode | None:
    """Resolve a reaction question to a named event or the adjacent exchange."""
    def matches(episode: ActionEpisode) -> bool:
        if not episode.authority_proven or not episode.succeeded or not episode.account:
            return False
        operands = episode_nominals(episode.objective)
        if operands is None:
            return False
        names = operands | {(name, "") for name, _ in operands}
        if episode.activity:
            names |= {(episode.activity, "")}
        return terms <= names

    terms = episode_nominals(target)
    if terms is None or (not terms and target.casefold() not in {"it", "that", "this"}):
        return None
    demonstrative = target.casefold().split(maxsplit=1)[0] in {"it", "that", "this"}
    if demonstrative:
        return previous if previous is not None and matches(previous) else None
    matched = [episode for episode in episodes if matches(episode)]
    return matched[0] if len(matched) == 1 else None


def select_observed_episode(
    reference: tuple[frozenset[str], frozenset[str]], episodes: Iterable[ActionEpisode],
) -> ActionEpisode | None:
    """Bind a named past event to an exact recorded outcome, or leave it open."""
    from core.language.english_grammar import parse

    targets, predicates = reference
    matched = []
    for episode in episodes:
        if not episode.authority_proven or not episode.account or episode.observed_outcome not in predicates:
            continue
        document = parse(episode.objective)
        if document is None:
            continue
        names = {
            " ".join(token.text.casefold() for token in chunk if token.dep_ != "det")
            for chunk in document.noun_chunks
        }
        # The stated outcome is not sufficient to identify which event occurred.
        identity = targets - {episode.observed_outcome}
        if identity and identity <= names:
            matched.append(episode)
    return matched[0] if len(matched) == 1 else None


def is_action_episode_question(text: str) -> bool:
    """Whether ``text`` asks about the outcome of an earlier action."""

    return action_outcome_question(text).asks_about_outcome


def action_episode_grounding(episode: ActionEpisode) -> str:
    """Serialize verified episode facts for the conversational model."""

    if episode.recorded_open_outcome:
        return "\n".join((
            "[PRIOR ACTION EPISODE]",
            f"objective: {episode.objective}",
            f"capability: {episode.capability}",
            "status: unconfirmed",
            f"authority_reason: {episode.authority_reason}",
            "[END PRIOR ACTION EPISODE]",
        ))

    lines = [
        "[PRIOR ACTION EPISODE]",
        f"objective: {episode.objective}",
        f"capability: {episode.capability}",
        f"status: {episode.status}",
        f"succeeded: {'true' if episode.succeeded else 'false'}",
    ]
    if episode.failure_kind:
        lines.append(f"failure_field: {episode.failure_kind}")
    if episode.failure_detail:
        lines.append(f"failure_detail: {episode.failure_detail}")
    if episode.steps_requested:
        lines.append(f"steps: {episode.steps_completed}/{episode.steps_requested} completed")
    if episode.evidence_refs:
        lines.append(f"evidence_refs: {', '.join(episode.evidence_refs)}")
    lines.extend(f"observed: {paragraph}" for paragraph in episode.account)
    lines.append("[END PRIOR ACTION EPISODE]")
    return "\n".join(lines)


_FAILED_OPERATION_PREFIX_RE = re.compile(
    r"^[a-z][a-z0-9_.-]*\s+failed:\s*",
    re.IGNORECASE,
)


def _causal_detail(value: str) -> str:
    """Turn a receipt field into a grammatical causal clause."""

    detail = _FAILED_OPERATION_PREFIX_RE.sub("", _text(value, limit=_MAX_DETAIL_CHARS)).strip()
    detail = detail.rstrip(" .")
    if len(detail) > 1 and detail[0].isupper() and detail[1].islower():
        detail = detail[0].lower() + detail[1:]
    return detail


def action_episode_reply(question: str, episode: ActionEpisode, *, bound: bool = False) -> str | None:
    """Project an exact prior-action answer without probabilistic re-interpretation.

    The episode is already the verified reduction of the executor receipts.
    Questions about whether or why that action succeeded are therefore state
    reads, like arithmetic or a settings query, rather than model-generation
    tasks. Open-ended questions continue through normal cognition.
    """

    relation = action_outcome_question(question)
    if episode.recorded_open_outcome and relation.asks_about_outcome:
        if episode.authority_reason == "effect_requires_reconciliation":
            return "The effect is still unconfirmed. It needs reconciliation before the operation can be retried."
        return "The record leaves the outcome of that operation open."
    if not episode.authority_proven:
        return None
    if not relation.asks_about_outcome and not bound:
        return None
    if bound and past_reaction_target(question) is not None and episode.account:
        reaction = episode.reaction if episode.appraisal_event_id else ()
        if not reaction:
            return f"{episode.account[0]} I don’t have an appraisal recorded for that event."
        return " ".join((episode.account[0], *reaction))
    if episode.account and not relation.asks_about_failure:
        return "\n\n".join(episode.account)
    if relation.asks_about_failure:
        if episode.succeeded:
            return "That attempt did not fail; it completed successfully."
        detail = _causal_detail(episode.failure_detail)
        if detail:
            return f"It failed because {detail}."
        status = _text(episode.status, limit=160).replace("_", " ").strip()
        return f"It failed with status {status}." if status else "That attempt failed."
    summary = _text(episode.summary, limit=_MAX_SUMMARY_CHARS)
    if summary:
        return summary
    if episode.succeeded:
        return "It completed successfully."
    detail = _causal_detail(episode.failure_detail)
    if detail:
        return f"It did not complete because {detail}."
    status = _text(episode.status, limit=160).replace("_", " ").strip()
    return f"It ended with status {status}." if status else "It did not complete."
