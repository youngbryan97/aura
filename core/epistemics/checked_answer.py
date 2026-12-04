"""Exact answers with the deciding readings attached to the question."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class Reading:
    address: str
    digest: str
    excerpt: str = ""
    read_on: str = ""


@dataclass(frozen=True, slots=True)
class AnswerEvidence:
    """An answer and the readings that establish it for one exact question."""

    question: str
    answer: str
    readings: tuple[Reading, ...]
    valid_on: str = ""
    # Optional exact candidate value, distinct from the answer's explanation.
    candidate: str = ""
    claim_value: Literal["holds", "refuted"] | None = None

    def matches(self, question: str) -> bool:
        return (self.question == question and bool(self.answer.strip()) and bool(self.readings)
                and all(r.address and r.digest for r in self.readings)
                and (not self.valid_on or self.valid_on == time.strftime("%Y-%m-%d")))

    @staticmethod
    def of(kept: dict[str, Any]) -> AnswerEvidence:
        return AnswerEvidence(kept["question"], kept["answer"], tuple(Reading(**r) for r in kept["readings"]),
                              kept.get("valid_on", ""), kept.get("candidate", ""), kept.get("claim_value"))


def checked_answer(question: str) -> AnswerEvidence | None:
    """Read an exact computation or the deciding readings for the same retained claim."""
    from core.epistemics.epistemic_reach import check_arithmetic_claim
    from core.epistemics.what_she_has_verified import (
        REFUTED,
        SUPPORTED,
        VERIFIED,
        her_verified_facts,
        source_text_digest,
    )

    computation = check_arithmetic_claim(question)
    if computation is not None:
        result = "The equality holds." if computation.verdict == SUPPORTED else "The equality does not hold."
        digest = source_text_digest(f"{computation.claim}\n{computation.evidence_excerpt}")
        reading = Reading(computation.source_url, digest, computation.evidence_excerpt)
        claim_value = "holds" if computation.verdict == SUPPORTED else "refuted"
        return AnswerEvidence(question, f"{result} {reading.excerpt}", (reading,), claim_value=claim_value)

    fact = her_verified_facts().get(question)
    if fact is None:
        return None
    today = time.strftime("%Y-%m-%d")
    assessment = fact.assessment(today)
    if assessment.status not in (VERIFIED, REFUTED):
        return None
    readings = tuple(Reading(a.url, a.source_digest, a.quote, a.read_at) for a in assessment.basis)
    result = "Independent sources support this claim." if assessment.status == VERIFIED else "Independent sources refute this claim."
    excerpts = " ".join(r.excerpt for r in readings if r.excerpt)
    claim_value = "holds" if assessment.status == VERIFIED else "refuted"
    return AnswerEvidence(
        question, f"{result} {excerpts}".strip(), readings, today if fact.dated else "", claim_value=claim_value,
    )
