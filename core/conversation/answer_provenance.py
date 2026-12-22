"""Exact evidence available to the turn that authored one delivered answer.

This is not an explanation of transformer internals.  It records the inputs the
runtime can prove reached the answer's turn: exact-turn tool receipts, sensory
observations, and admitted grounding.  When none of those exist, the remaining
supported account is model-native inference from the checkpoint and ordinary
conversation context.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from core.conversation.discourse_repair_pursuit import question_focus
from core.runtime.cognitive_provenance import (
    AFFECT_CHANNELS,
    AppraisalContribution,
    AppraisalCounterfactual,
    AppraisalPath,
    current_graph,
    turn_affect_evidence,
)

if TYPE_CHECKING:
    from core.conversation.our_shared_past import SharedPastScope

__all__ = [
    "AnswerProvenance",
    "answer_provenance_from_turn",
    "answer_provenance_reply",
    "affect_context_for_prior_answer",
    "current_affect_context",
    "asks_for_prior_answer_provenance",
    "provenance_grounding_json",
    "select_prior_answer_provenance",
    "select_prior_affect_observation",
    "select_prior_delivered_answer",
]

_SCHEMA = "aura.answer_provenance.v1"
_MAX_RECEIPTS = 12
_MAX_GROUNDING = 12
_MAX_SENSES = 3
_MAX_APPRAISAL_CONTRIBUTIONS = 4
_MAX_WORLD_READINGS = 4
_MAX_SPECIALIST_FINDINGS = 4
_EPISTEMIC_OBJECTS = frozenset(
    {
        "basis",
        "evidence",
        "ground",
        "grounds",
        "origin",
        "source",
    }
)
_EPISTEMIC_ACQUISITION = frozenset(
    {
        "arrive",
        "arrived",
        "came",
        "come",
        "conclude",
        "concluded",
        "derive",
        "derived",
        "determine",
        "determined",
        "find",
        "found",
        "get",
        "got",
        "infer",
        "inferred",
        "knew",
        "know",
        "learn",
        "learned",
        "reach",
        "reached",
    }
)
_EPISTEMIC_STANCE = frozenset(
    {
        "believe",
        "believed",
        "conclude",
        "concluded",
        "infer",
        "inferred",
        "say",
        "said",
        "tell",
        "think",
        "thought",
    }
)
_CAUSAL_LINKS = frozenset({"based", "led", "made", "prompted"})
_ANSWER_REFERENTS = frozenset({"answer", "conclusion", "response"})
_REFERENTIAL_TERMS = _ANSWER_REFERENTS | {"it", "that", "this"}


def _text(value: Any, *, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


def _sha256(value: Any) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()


def _bounded_receipt(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    receipt_id = _text(value.get("receipt_id"), limit=64)
    tool = _text(value.get("tool"), limit=128)
    if not receipt_id or not tool:
        return None
    try:
        recorded_at = float(value.get("recorded_at") or 0.0)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        recorded_at = 0.0
    return {
        "receipt_id": receipt_id,
        "tool": tool,
        "action": _text(value.get("action"), limit=160),
        "object_ref": _text(value.get("object_ref"), limit=320),
        "ok": value.get("ok") is True,
        "effect_observed": value.get("effect_observed") is True,
        "verification": _text(value.get("verification"), limit=240),
        "recorded_at": recorded_at,
        "session_id": _text(value.get("session_id"), limit=160),
        "turn_id": _text(value.get("turn_id"), limit=160),
    }


def _bounded_sense(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    channel = _text(value.get("channel"), limit=32).casefold()
    if channel not in {"camera", "microphone", "screen"}:
        return None
    try:
        observed_at = float(value.get("observed_at") or 0.0)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        observed_at = 0.0
    return {
        "channel": channel,
        "ok": value.get("ok") is True,
        "observation": _text(value.get("observation"), limit=480),
        "observed_at": observed_at,
        "session_id": _text(value.get("session_id"), limit=160),
        "turn_id": _text(value.get("turn_id"), limit=160),
    }


def _bounded_appraisal_path(value: Any) -> AppraisalPath | None:
    if not isinstance(value, Mapping):
        return None
    strength = value.get("strength")
    checks = value.get("checks")
    meanings = value.get("meanings")
    if (type(strength) not in (int, float) or not -1 <= strength <= 1 or not strength
            or not isinstance(checks, (tuple, list)) or not isinstance(meanings, (tuple, list))
            or not 1 <= len(checks) == len(meanings) <= 16
            or any(not isinstance(name, str) or len(name) > 48 or not name.isidentifier()
                   for name in checks)
            or any(not isinstance(meaning, str) or not 1 <= len(meaning) <= 120
                   for meaning in meanings)):
        return None
    return AppraisalPath(float(strength), tuple(checks), tuple(meanings))


def _bounded_appraisal_counterfactual(value: Any, checks: tuple[str, ...]) -> AppraisalCounterfactual | None:
    if not isinstance(value, Mapping):
        return None
    withheld, delta = value.get("withheld"), value.get("delta")
    if (
        not isinstance(withheld, (tuple, list)) or not 1 <= len(withheld) <= len(checks)
        or any(not isinstance(check, str) or check not in checks for check in withheld)
        or len(withheld) != len(set(withheld))
        or type(delta) not in (int, float) or not -1 <= delta <= 1
    ):
        return None
    return AppraisalCounterfactual(tuple(withheld), float(delta))


def _bounded_appraisal(value: Any) -> AppraisalContribution | None:
    if not isinstance(value, Mapping):
        return None
    emotion = value.get("emotion")
    delta = value.get("observed_delta")
    raw_checks = value.get("checks")
    if (not isinstance(emotion, str) or len(emotion) > 48 or not emotion.isidentifier()
            or type(delta) not in (int, float) or not -1.0 <= delta <= 1.0 or not delta
            or not isinstance(raw_checks, (list, tuple))):
        return None
    checks = tuple(check for check in raw_checks[:16]
                   if isinstance(check, str) and len(check) <= 48 and check.isidentifier())
    raw_paths = value.get("paths")
    paths = tuple(path for item in raw_paths[:16]
                  if (path := _bounded_appraisal_path(item)) is not None
                  and set(path.checks) <= set(checks)) if isinstance(raw_paths, (list, tuple)) else ()
    raw_counterfactuals = value.get("counterfactuals")
    counterfactuals = tuple(
        contrast for row in raw_counterfactuals[:17]
        if (contrast := _bounded_appraisal_counterfactual(row, checks)) is not None
    ) if isinstance(raw_counterfactuals, (list, tuple)) else ()
    return AppraisalContribution(emotion, float(delta), checks, paths, counterfactuals)


def _bounded_world_readings(rows: Any) -> tuple[dict[str, str], ...]:
    if not isinstance(rows, (list, tuple)):
        return ()
    return tuple(
        {
            "origin": _text(row.get("origin"), limit=240),
            "title": _text(row.get("title"), limit=240),
            "location": _text(row.get("location"), limit=800),
            "passage": row["passage"][:1_400].strip(),
            **{name: value for name, limit in (
                ("evidence_kind", 64), ("material_digest", 64), ("canonical_url", 800), ("requested_url", 800),
                ("publisher_date", 64),
            ) if isinstance((value := row.get(name)), str) and value and len(value) <= limit},
        }
        for row in rows[:_MAX_WORLD_READINGS]
        if isinstance(row, Mapping) and isinstance(row.get("passage"), str) and row["passage"].strip()
    )


def _bounded_specialist_findings(rows: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(rows, (list, tuple)):
        return ()
    findings = []
    for row in rows[:_MAX_SPECIALIST_FINDINGS]:
        if not isinstance(row, Mapping):
            continue
        producer = _text(row.get("producer"), limit=100)
        source = row.get("source_sha256")
        observation = row.get("observation_sha256")
        if (not producer or not all(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                                    for digest in (source, observation))):
            continue
        raw_roots = row.get("evidence_roots")
        roots = tuple(dict.fromkeys(
            root for root in raw_roots[:8]
            if isinstance(root, str) and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", root)
        )) if isinstance(raw_roots, (list, tuple)) else ()
        request = row.get("request_sha256")
        findings.append({
            "producer": producer,
            "source_sha256": source,
            "observation_sha256": observation,
            "finding": _text(row.get("observation") or row.get("finding"), limit=480),
            "scope": _text(row.get("scope"), limit=240),
            **({"evidence_roots": roots} if roots else {}),
            **({"request_sha256": request} if isinstance(request, str) and re.fullmatch(r"[0-9a-f]{64}", request) else {}),
        })
    return tuple(findings)


@dataclass(frozen=True, slots=True)
class AnswerProvenance:
    """Bounded evidence contract for one delivered answer."""

    answer_sha256: str
    session_id: str
    turn_id: str
    captured_at: float
    response_path: str = ""
    tool_receipts: tuple[dict[str, Any], ...] = ()
    sensory_evidence: tuple[dict[str, Any], ...] = ()
    grounding_digests: tuple[str, ...] = ()
    model_native_inference: bool = True
    causal_scope: str = "available_inputs_not_hidden_state_attribution"
    schema: str = _SCHEMA
    affect_change: dict[str, tuple[float, float]] = field(default_factory=dict)
    appraisal: tuple[AppraisalContribution, ...] = ()
    world_readings: tuple[dict[str, str], ...] = ()
    specialist_findings: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_value(cls, value: Any) -> AnswerProvenance | None:
        if not isinstance(value, Mapping) or value.get("schema") != _SCHEMA:
            return None
        answer_sha256 = _text(value.get("answer_sha256"), limit=64)
        if len(answer_sha256) != 64:
            return None
        session_id = _text(value.get("session_id"), limit=160)
        turn_id = _text(value.get("turn_id"), limit=160)
        raw_receipts = value.get("tool_receipts")
        receipt_values = raw_receipts if isinstance(raw_receipts, (list, tuple)) else ()
        receipts = tuple(
            receipt
            for raw in receipt_values[:_MAX_RECEIPTS]
            if (receipt := _bounded_receipt(raw)) is not None
            and session_id and turn_id and (receipt["session_id"], receipt["turn_id"]) == (session_id, turn_id)
        )
        raw_senses = value.get("sensory_evidence")
        sense_values = raw_senses if isinstance(raw_senses, (list, tuple)) else ()
        senses = tuple(
            sense
            for raw in sense_values[:_MAX_SENSES]
            if (sense := _bounded_sense(raw)) is not None
            and session_id and turn_id and (sense["session_id"], sense["turn_id"]) == (session_id, turn_id)
        )
        raw_grounding = value.get("grounding_digests")
        grounding_values = raw_grounding if isinstance(raw_grounding, (list, tuple)) else ()
        grounding = tuple(
            digest
            for raw in grounding_values[:_MAX_GROUNDING]
            if len(digest := _text(raw, limit=64)) == 64
        )
        raw_affect = value.get("affect_change")
        affect_change = {}
        if isinstance(raw_affect, Mapping):
            for name, (low, high) in AFFECT_CHANNELS.items():
                endpoints = raw_affect.get(name)
                if (isinstance(endpoints, (list, tuple)) and len(endpoints) == 2
                        and all(type(point) in (float, int) and low <= point <= high for point in endpoints)
                        and endpoints[0] != endpoints[1]):
                    affect_change[name] = (float(endpoints[0]), float(endpoints[1]))
        raw_appraisal = value.get("appraisal")
        appraisal = tuple(
            contribution for row in raw_appraisal[:_MAX_APPRAISAL_CONTRIBUTIONS]
            if (contribution := _bounded_appraisal(row)) is not None
        ) if isinstance(raw_appraisal, (list, tuple)) else ()
        try:
            captured_at = float(value.get("captured_at") or 0.0)
        # not a failure: a value that is not a number is not one this can read.
        except (TypeError, ValueError):
            captured_at = 0.0
        return cls(
            answer_sha256=answer_sha256,
            session_id=session_id,
            turn_id=turn_id,
            captured_at=captured_at,
            response_path=_text(value.get("response_path"), limit=120),
            tool_receipts=receipts,
            sensory_evidence=senses,
            grounding_digests=grounding,
            model_native_inference=value.get("model_native_inference", True) is True,
            causal_scope="available_inputs_not_hidden_state_attribution",
            affect_change=affect_change,
            appraisal=appraisal,
            world_readings=_bounded_world_readings(value.get("world_readings")),
            specialist_findings=_bounded_specialist_findings(value.get("specialist_findings")),
        )


def answer_provenance_from_turn(
    answer_text: Any,
    *,
    response_path: Any = "",
    model_native_inference: bool = True,
) -> AnswerProvenance:
    """Snapshot the exact-turn evidence still under active custody."""

    from core.conversation.supporting_evidence import checked_specialist_observations
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.conversation.turn_evidence_custody import (
        current_turn_evidence_custody,
        turn_grounding_evidence,
        turn_sensory_evidence,
        turn_world_sources,
    )

    custody = current_turn_evidence_custody()
    receipts = tuple(
        receipt
        for raw in turn_tool_receipts()[:_MAX_RECEIPTS]
        if (receipt := _bounded_receipt(raw)) is not None
    )
    senses = tuple(
        sense
        for raw in turn_sensory_evidence()[:_MAX_SENSES]
        if (sense := _bounded_sense(raw)) is not None
    )
    grounding_digests = tuple(
        _sha256(text)
        for raw in turn_grounding_evidence()[:_MAX_GROUNDING]
        if (text := str(raw or "").strip())
    )
    turn_id = _text(getattr(custody, "turn_id", ""), limit=160)
    affect = turn_affect_evidence(turn_id)
    return AnswerProvenance(
        answer_sha256=_sha256(answer_text),
        session_id=_text(getattr(custody, "session_id", ""), limit=160),
        turn_id=turn_id,
        captured_at=time.time(),
        response_path=_text(response_path, limit=120),
        tool_receipts=receipts,
        sensory_evidence=senses,
        grounding_digests=grounding_digests,
        model_native_inference=bool(model_native_inference),
        affect_change=dict(affect.changes) if affect is not None else {},
        appraisal=affect.appraisal[:_MAX_APPRAISAL_CONTRIBUTIONS] if affect is not None else (),
        world_readings=_bounded_world_readings(turn_world_sources()),
        specialist_findings=_bounded_specialist_findings(checked_specialist_observations()),
    )


def _asks_how_answer_was_obtained(question: str) -> bool:
    from core.language.english_grammar import parse

    document = parse(question)
    if document is None:
        return False
    for interrogative in document:
        if interrogative.lower_ not in {"how", "where"} or interrogative.dep_ not in {"advmod", "pobj"}:
            continue
        predicate = interrogative.head
        if predicate.dep_ == "prep":
            predicate = predicate.head
        if predicate.dep_ not in {"ROOT", "conj"} or predicate.lemma_ not in _EPISTEMIC_ACQUISITION:
            continue
        arguments = [
            token
            for token in predicate.children
            if token.dep_ in {"nsubj", "nsubjpass", "dobj", "obj"}
        ]
        prepositional_objects = (
            token
            for child in predicate.children
            if child.dep_ == "prep"
            for token in child.children
            if token.dep_ == "pobj"
        )
        if any(
            token.lemma_ in _ANSWER_REFERENTS or token.lemma_ in _EPISTEMIC_OBJECTS
            for token in (*arguments, *prepositional_objects)
        ):
            return True
        if predicate.lemma_ in {"arrive", "come", "reach"}:
            continue
        if any(token.dep_ == "nsubj" and token.lower_ == "you" for token in arguments) and all(
            token.dep_ == "nsubj" or token.lower_ in _REFERENTIAL_TERMS for token in arguments
        ):
            return True
    return False


def asks_for_prior_answer_provenance(value: Any) -> bool:
    """Identify a request for evidence supporting an earlier answer."""

    focus = question_focus(value)
    if focus is None or focus.kind not in {
        "cause",
        "entity_or_description",
        "mechanism_or_manner",
        "location",
    }:
        return False
    normalized = " ".join(str(value or "").casefold().split())
    surface_terms = set(re.findall(r"[a-z0-9]+", normalized))
    terms = set(focus.terms)
    refers_to_prior_answer = bool(surface_terms & _REFERENTIAL_TERMS)
    semantic_terms = terms - {"'s", "for", "of"}

    # Evidence nouns name provenance directly.  The prior-answer referent may
    # be implicit in a possessive source question ("what is your source?").
    if terms & _EPISTEMIC_OBJECTS:
        return (
            refers_to_prior_answer
            or "your" in surface_terms
            or bool(semantic_terms and semantic_terms <= _EPISTEMIC_OBJECTS)
        )

    # How/where + acquisition asks for the path by which the answer was
    # obtained.  A short "how did you know?" carries its referent by discourse.
    if focus.kind in {"mechanism_or_manner", "location"} and (
        terms & _EPISTEMIC_ACQUISITION
    ):
        return _asks_how_answer_was_obtained(focus.question)

    # Why + an epistemic stance asks for its grounds.  By contrast, "what did
    # your answer say?" and "what do you think about that answer?" ask for
    # content, not provenance, despite containing the same vocabulary.
    if focus.kind == "cause" and terms & _EPISTEMIC_STANCE:
        return refers_to_prior_answer

    # Entity questions can express the same causal relation with an overt
    # linker: "what made you say that?" or "what led you to that conclusion?".
    return bool(
        focus.kind == "entity_or_description"
        and terms & _CAUSAL_LINKS
        and "you" in surface_terms
        and refers_to_prior_answer
    )


def select_prior_answer_provenance(
    current_question: Any,
    recent_exchanges: Sequence[Mapping[str, Any]] | Any,
) -> AnswerProvenance | None:
    """Resolve an epistemic follow-up to the latest delivered answer."""

    if not asks_for_prior_answer_provenance(current_question) or not isinstance(
        recent_exchanges, Sequence
    ):
        return None
    for exchange in reversed(list(recent_exchanges)):
        if not isinstance(exchange, Mapping):
            continue
        provenance = AnswerProvenance.from_value(exchange.get("answer_provenance"))
        if provenance is None:
            continue
        # A provenance projection explains an earlier answer; it does not
        # become the new epistemic subject when the user repeats or emphasizes
        # the same question. Walk through it to the authored answer beneath.
        if provenance.response_path == "verified_answer_provenance":
            continue
        aura_text = str(exchange.get("aura") or "")
        if aura_text and provenance.answer_sha256 == _sha256(aura_text):
            return provenance
    return None


def select_prior_delivered_answer(
    recent_exchanges: Sequence[Mapping[str, Any]], *, session_id: str, scope: SharedPastScope | None = None,
) -> AnswerProvenance | None:
    """Bind a follow-up to the latest delivered answer, with no fallback to older turns."""
    latest = _prior_delivery(recent_exchanges, session_id=session_id, scope=scope)
    if latest is None:
        return None
    exchange, provenance = latest
    return provenance if provenance.answer_sha256 == _sha256(exchange["aura"]) else None


def select_prior_affect_observation(
    recent_exchanges: Sequence[Mapping[str, Any]], *, session_id: str, scope: SharedPastScope,
) -> str:
    """Describe only state measured on a sealed turn whose delivered wording changed."""
    latest = _prior_delivery(recent_exchanges, session_id=session_id, scope=scope)
    if latest is None:
        return ""
    exchange, provenance = latest
    if (provenance.turn_id != exchange.get("delivery_turn_id")
            or _sha256(exchange["aura"]) != exchange.get("delivered_response_sha256")):
        return ""
    return affect_context_for_prior_answer(provenance)


def _prior_delivery(
    recent_exchanges: Sequence[Mapping[str, Any]], *, session_id: str, scope: SharedPastScope | None,
) -> tuple[Mapping[str, Any], AnswerProvenance] | None:
    from core.conversation.transcript_scope import same_transcript

    if not session_id:
        return None
    exchange = next((row for row in reversed(recent_exchanges) if row.get("aura")), None)
    if exchange is None:
        return None
    origin = str(exchange.get("session_id") or "")
    if scope is not None and (scope.session_id != session_id or not scope.principal_id or not scope.principal_surface):
        return None
    if not same_transcript(origin, session_id, desktop_host=scope.desktop_host if scope is not None else None):
        return None
    provenance = AnswerProvenance.from_value(exchange.get("answer_provenance"))
    if provenance is None or provenance.session_id != origin or not provenance.turn_id:
        return None
    if scope is not None and not _readable_for_followup(exchange, provenance, scope.admitted_at):
        return None
    return exchange, provenance


def _readable_for_followup(exchange: Mapping[str, Any], provenance: AnswerProvenance, before: float) -> bool:
    from core.conversation.sitting import when
    from core.runtime.what_is_not_to_be_read import (
        CannotTellError,
        may_be_read_during,
        times_not_to_be_read,
    )

    try:
        policy = times_not_to_be_read()
        opened = when(exchange.get("opened_at") or exchange.get("timestamp"))
        delivered = when(exchange.get("completed_at") or exchange.get("timestamp"))
    except (CannotTellError, OverflowError, OSError):
        return False
    captured = provenance.captured_at
    if opened is None or delivered is None or not 0 < opened <= captured <= delivered < before:
        return False
    return (all(may_be_read_during(at, policy) for at in (opened, captured, delivered))
            and not any(start <= delivered and opened < end for start, end in policy))


def answer_provenance_reply(provenance: AnswerProvenance) -> str:
    """Render only facts established by the answer's bound provenance."""

    successful_tools = [row for row in provenance.tool_receipts if row.get("ok")]
    live_senses = [row for row in provenance.sensory_evidence if row.get("ok")]
    parts: list[str] = []
    if successful_tools:
        names = ", ".join(dict.fromkeys(str(row["tool"]) for row in successful_tools))
        parts.append(f"That answer's turn actually used {names}; the receipts are bound to that turn.")
    if live_senses:
        channels = ", ".join(dict.fromkeys(str(row["channel"]) for row in live_senses))
        parts.append(f"It also had a current {channels} observation available.")
    if provenance.grounding_digests:
        parts.append("It had authenticated grounding attached to the same turn.")
    if provenance.world_readings:
        parts.append("It had source passages attached to the same turn.")
    for finding in provenance.specialist_findings:
        if finding["finding"]:
            parts.append(f"The {finding['producer']} specialist established this during the turn. {finding['finding']}")
            if finding["scope"]:
                parts.append(finding["scope"])
    if not (successful_tools or live_senses or provenance.grounding_digests or provenance.world_readings
            or provenance.specialist_findings):
        if provenance.model_native_inference:
            parts.append(
                "That answer came from the cortex's learned parameters and inference over the conversation; "
                "there was no tool lookup or sensor reading bound to that turn."
            )
        else:
            parts.append("The retained record identifies the turn that produced that reply.")
    elif not successful_tools:
        parts.append("There was no tool lookup bound to that turn.")
    if provenance.model_native_inference:
        parts.append(
            "I can establish which inputs reached the turn, but not attribute an individual token to a "
            "particular hidden representation."
        )
    return " ".join(parts)


def affect_context_for_prior_answer(provenance: AnswerProvenance) -> str:
    """Offer observed direction and strength without asserting a cause."""
    changes = []
    for channel, (before, after) in sorted(
        provenance.affect_change.items(), key=lambda item: abs(item[1][1] - item[1][0]), reverse=True,
    ):
        # Compare at the precision presented, so rounding cannot narrate a
        # transition whose two reported endpoints are identical.
        start, end = round(before, 2), round(after, 2)
        if start == end:
            continue
        direction = "rose" if end > start else "fell"
        changes.append(f"{channel.capitalize()} {direction} from {start:g} to {end:g}.")
    appraised, named_explanation = _appraisal_lines(provenance.appraisal, when="during that reply")
    changes.extend(appraised)
    if not changes:
        return ""
    return "\n".join([
        "[MEASURED CHANGES DURING THE PREVIOUS ANSWER]",
        *changes,
        ("These readings explain the change in how I felt. Why I chose those words remains unmeasured."
         if named_explanation else
         "The readings describe how the state moved during the answer. The cause and the reason for speaking remain unmeasured."),
    ])

def _appraisal_lines(
    contributions: Sequence[AppraisalContribution], *, when: str,
) -> tuple[list[str], bool]:
    changes = []
    named_explanation = False
    for contribution in contributions:
        shift = round(contribution.observed_delta, 2)
        if not shift:
            continue
        emotion = contribution.emotion.replace("_", " ")
        direction = "more" if shift > 0 else "less"
        changes.append(f"I felt {direction} {emotion} {when}.")
        for rising in (True, False):
            branches = tuple(path.meanings for path in contribution.paths
                             if (path.strength > 0) is rising)
            if not branches:
                continue
            named_explanation = True
            wording = "raised" if rising else "eased"
            if len(branches) == 1:
                changes.append(f"What {wording} that feeling was " + " and ".join(branches[0]) + ".")
            else:
                alternatives = " or ".join(" and ".join(branch) if len(branch) == 1
                                           else "the combination of " + " and ".join(branch)
                                           for branch in branches)
                changes.append(f"What {wording} that feeling was {alternatives}.")
        if contribution.counterfactuals:
            individual = [trial for trial in contribution.counterfactuals if len(trial.withheld) == 1]
            joint = next((trial for trial in contribution.counterfactuals
                          if len(trial.withheld) > 1 and set(trial.withheld) == set(contribution.checks)), None)
            changed = [
                trial.withheld[0] for trial in individual
                if round(trial.delta, 2) != shift
            ]
            meanings = {check: meaning for path in contribution.paths
                        for check, meaning in zip(path.checks, path.meanings, strict=True)}
            if changed and all(check in meanings for check in changed):
                changes.append("The appraisal would have moved that feeling differently without "
                               + " or ".join(meanings[check] for check in changed) + ".")
            elif joint is not None and round(joint.delta, 2) != shift:
                changes.append("The readings could cover for one another in the appraisal. "
                               "Withholding them together changed the result.")
    return changes, named_explanation


def current_affect_context() -> str:
    """Describe measured appraisals belonging to the currently admitted turn."""
    from core.runtime.turn_outcome import current_turn

    turn = current_turn()
    if turn is None:
        return ""
    graph = current_graph()
    if graph is not None and graph.priority and graph.turn_id == turn.turn_id and not graph.ended_at:
        contributions = graph.appraisal
    else:
        held = turn.affect_evidence()
        contributions = held.appraisal if held is not None else ()
    lines, _ = _appraisal_lines(contributions[:_MAX_APPRAISAL_CONTRIBUTIONS], when="in this turn")
    if not lines:
        return ""
    return "\n".join([
        "## CURRENT AFFECT APPRAISAL",
        *lines,
        "This is a functional record of the appraisal and its measured effect.",
    ])


def provenance_grounding_json(provenance: AnswerProvenance) -> str:
    """Serialize provenance metadata. Source passages travel in fenced evidence."""

    payload = provenance.to_dict()
    payload["world_reading_count"] = len(payload.pop("world_readings"))
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
