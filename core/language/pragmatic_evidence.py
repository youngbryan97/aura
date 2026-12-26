"""Compare attributed meaning evidence without inferring a speaker's motive.

Incongruity can be an error, a change, a joke, fiction, a misleading claim, or
an incomplete observation. A source-bound contradiction is evidence to ask
about those possibilities, not a classifier for any one of them.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from core.language.contextual_usage import ScopedProposition, UsageEvent, UsageRelation


@dataclass(frozen=True, slots=True)
class ScopedUsageEvidence:
    """What retained, attributable evidence established about one proposition."""

    proposition: ScopedProposition
    observations: tuple[tuple[str, bool, float, str], ...]
    claims: tuple[tuple[str, bool, float], ...]
    withholding: tuple[tuple[str, float], ...]

    @property
    def status(self) -> Literal["observed_true", "observed_false", "disputed", "reported_only", "withheld", "unknown"]:
        outcomes = {value for _, value, _, _ in self.observations}
        if len(outcomes) > 1:
            return "disputed"
        if True in outcomes:
            return "observed_true"
        if False in outcomes:
            return "observed_false"
        if self.claims:
            return "reported_only"
        return "withheld" if self.withholding else "unknown"

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposition": self.proposition.to_dict(),
            "status": self.status,
            "observations": self.observations,
            "claims": self.claims,
            "withholding": self.withholding,
        }


def scope_usage_evidence(
    propositions: Sequence[ScopedProposition],
    focal: UsageEvent,
    context: Sequence[UsageEvent],
    *,
    as_of: float,
    admitted_observations: Collection[UsageRelation] | None = None,
) -> tuple[ScopedUsageEvidence, ...]:
    """Use source-owned observations at the cutoff, with optional stricter admission."""
    if not math.isfinite(as_of) or as_of < focal.observed_at:
        raise ValueError("pragmatic context cannot precede the focal event")
    wanted = dict.fromkeys(propositions)
    exclusive = defaultdict(set)
    for relation in focal.relations:
        if relation.exclusive and relation.observed_at <= as_of and relation.proposition in wanted:
            exclusive[relation.subject, relation.predicate, relation.scope].add(relation.proposition)
    observations = {proposition: set() for proposition in wanted}
    claims = {proposition: set() for proposition in wanted}
    withholding = {proposition: set() for proposition in wanted}
    for event in (focal, *context):
        if event.context_id != focal.context_id or event.observed_at > as_of:
            continue
        for relation in event.relations:
            if relation.observed_at > as_of:
                continue
            if (relation.kind == "observation"
                    and (relation.source_id != event.source_id
                         or (admitted_observations is not None and relation not in admitted_observations))):
                continue
            proposition = relation.proposition
            if relation.kind == "observation" and relation.exclusive and relation.polarity:
                for target in exclusive[relation.subject, relation.predicate, relation.scope] - {proposition}:
                    observations[target].add((relation.source_id, False, relation.observed_at, relation.value))
            if proposition not in wanted:
                continue
            if relation.kind == "observation":
                observations[proposition].add((relation.source_id, relation.polarity, relation.observed_at, relation.value))
            elif relation.kind == "claim":
                claims[proposition].add((relation.source_id, relation.polarity, relation.observed_at))
            else:
                withholding[proposition].add((relation.source_id, relation.observed_at))
    return tuple(ScopedUsageEvidence(proposition, tuple(sorted(observations[proposition])),
                                    tuple(sorted(claims[proposition])), tuple(sorted(withholding[proposition])))
                 for proposition in wanted)


def _relation_fit(left: UsageRelation, right: UsageRelation) -> str | None:
    if (left.source_id == right.source_id
            or (left.subject, left.predicate, left.scope)
            != (right.subject, right.predicate, right.scope)
            or left.kind == "withholding" or right.kind == "withholding"):
        return None
    if left.value == right.value:
        return "aligned" if left.polarity == right.polarity else "incongruent"
    if left.exclusive and right.exclusive and left.polarity and right.polarity:
        return "incongruent"
    return None


def compare_pragmatic_context(
    focal: UsageEvent, context: Sequence[UsageEvent], *, as_of: float,
) -> dict[str, Any]:
    """Measure compatible relations and explicit omissions in one context.

    Only a witnessed contradiction in the same declared scope is counted.
    Different sources may disagree, but neither source is thereby marked as
    truthful or deceptive. Future evidence is excluded by the caller's cutoff.
    """
    if not math.isfinite(as_of) or as_of < focal.observed_at:
        raise ValueError("pragmatic context cannot precede the focal event")
    rows = []
    compared: set[frozenset[UsageRelation]] = set()
    withheld: dict[tuple[str, str, str, str], dict[str, str]] = {}
    focal_relations = tuple(relation for relation in focal.relations
                            if relation.observed_at <= as_of)

    def retain(left: UsageRelation, right: UsageRelation) -> None:
        fit = _relation_fit(left, right)
        if fit is None:
            return
        pair = frozenset((left, right))
        if pair in compared:
            return
        compared.add(pair)
        rows.append({"status": fit, "focal_source_id": left.source_id,
                     "context_source_id": right.source_id,
                     "subject": left.subject, "predicate": left.predicate,
                     "scope": left.scope, "context_kind": right.kind})

    def remember_withholding(relation: UsageRelation) -> None:
        if relation.kind == "withholding":
            key = relation.source_id, relation.subject, relation.predicate, relation.scope
            withheld.setdefault(key, dict(zip(("source_id", "subject", "predicate", "scope"), key, strict=True)))

    for index, relation in enumerate(focal_relations):
        remember_withholding(relation)
        for other in focal_relations[index + 1:]:
            retain(relation, other)
    for event in context:
        if (event.source_id == focal.source_id or event.context_id != focal.context_id
                or event.observed_at > as_of):
            continue
        for relation in event.relations:
            if relation.observed_at > as_of:
                continue
            remember_withholding(relation)
            for claim in focal_relations:
                retain(claim, relation)
    aligned = sum(row["status"] == "aligned" for row in rows)
    incongruent = len(rows) - aligned
    return {"status": "measured" if rows else "no_comparable_relations",
            "comparable": len(rows), "aligned": aligned,
            "incongruent": incongruent,
            "congruence": aligned / len(rows) if rows else None,
            "comparisons": tuple(rows),
            "explicit_withholding": tuple(withheld.values()),
            "intent": "unmeasured", "serving_authority": False}


def compare_echoed_claims(
    focal: UsageEvent, received_context: Sequence[tuple[UsageEvent, float]], *, as_of: float,
) -> tuple[dict[str, Any], ...]:
    """Find a repeated claim in tension with an audience's accessible evidence.

    Echoic accounts of irony predict a relationship to a prior attribution,
    while a factual contradiction alone is equally compatible with error.
    This exposes that relationship for pragmatic inquiry. A claim being
    echoed says nothing by itself about the speaker's attitude or intent.
    Verbatim delivery can establish the echo relationship. Copies of the
    echoed text cannot independently establish the contradiction.
    """
    if not math.isfinite(as_of) or as_of < focal.observed_at:
        raise ValueError("echo comparison cannot precede the focal event")
    if not focal.source_text_sha256:
        return ()
    prior_claims = []
    observations = []
    content_digests = {}
    for event, received_at in received_context:
        if (event.source_id == focal.source_id or event.context_id != focal.context_id
                or not event.source_text_sha256
                or not math.isfinite(received_at)
                or not event.observed_at <= received_at <= as_of):
            continue
        content_digests[event.source_id] = event.source_text_sha256
        for relation in event.relations:
            if relation.source_id != event.source_id or relation.observed_at > received_at:
                continue
            if (relation.kind == "claim" and event.observed_at < focal.observed_at
                    and relation.observed_at < focal.observed_at):
                prior_claims.append(relation)
            elif relation.kind == "observation" and event.source_text_sha256 != focal.source_text_sha256:
                observations.append(relation)

    contrasts = []
    for claim in focal.relations:
        if (claim.kind != "claim" or claim.source_id != focal.source_id
                or claim.observed_at > as_of):
            continue
        echo_sources = {prior.source_id for prior in prior_claims
                        if prior.value == claim.value
                        and _relation_fit(claim, prior) == "aligned"}
        if not echo_sources:
            continue

        echo_digests = {content_digests[source] for source in echo_sources}
        opposed = set()
        aligned = set()
        for observed in observations:
            if content_digests[observed.source_id] in echo_digests:
                continue
            fit = _relation_fit(claim, observed)
            if fit == "incongruent":
                opposed.add(observed.source_id)
            elif fit == "aligned":
                aligned.add(observed.source_id)
        if not opposed:
            continue
        contrasts.append({
            "claim": claim.to_dict(),
            "echo_source_ids": tuple(sorted(echo_sources)),
            "verbatim_echo_source_ids": tuple(sorted(
                source for source in echo_sources if content_digests[source] == focal.source_text_sha256
            )),
            "contradicting_observations": tuple(sorted(opposed)),
            "corroborating_observations": tuple(sorted(aligned)),
            "status": "disputed" if aligned else "observed_echo_contrast",
        })
    return tuple(contrasts)


__all__ = ["ScopedUsageEvidence", "compare_echoed_claims", "compare_pragmatic_context", "scope_usage_evidence"]
