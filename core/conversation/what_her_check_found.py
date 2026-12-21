"""What her check of a claim found, said by her runtime from the readings it kept.

"Is it true that the Titanic sank in 1912?" is answered by what the sources she read say. Handed those readings, her model
worked out the verdict again in its own words, over a check that had already come to one. Bryan, 20 December 2026: "The system
should report it because the system knows its own actions. Not because the llm decides to interpret what happened."

``tell`` answers a message that is that one question and nothing more, where the check came to something: two independent
sources agree, they disagree, or one that counts says so. Where it came to nothing the turn goes on as any other, with what was
read beside it and without reading it again.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextvars import ContextVar
from urllib.parse import urlparse

from core.epistemics.epistemic_reach import ReachVerdict
from core.epistemics.what_she_has_verified import Attestation
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.WhatHerCheckFound")

__all__ = ["read_for_this_turn", "tell"]

_READ_ERRORS = (AttributeError, ImportError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)
#: The claim a turn checked and what came of it, by the turn.
_CHECKED: ContextVar[tuple[str, str, list[ReachVerdict]] | None] = ContextVar("aura_claim_checked_this_turn", default=None)


async def read_for_this_turn(claim: str, *, timeout_s: float) -> list[ReachVerdict]:
    """What each source said of ``claim``: read once in a turn, whoever asks."""
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.epistemics.epistemic_reach import check_asked, get_epistemic_reach

    custody = current_turn_evidence_custody()
    turn, held = custody.turn_id if custody is not None else "", _CHECKED.get()
    if turn and held is not None and held[:2] == (turn, claim):
        return held[2]
    read = await asyncio.to_thread(check_asked, claim, timeout_s=timeout_s, reach=get_epistemic_reach())
    _CHECKED.set((turn, claim, read))
    return read


async def tell(said: str) -> str:
    """The answer to a message that only asks whether something is true, from what her sources say of it; "" where the message is
    anything else, or they settle nothing."""
    from core.conversation.what_the_world_says import CHECK_ASKED_S
    from core.epistemics.epistemic_reach import check_arithmetic_claim
    from core.language.search_request import asks_to_check

    try:
        asked = await asyncio.to_thread(asks_to_check, said)
        # A sum is worked out, and has its own answer (what_the_world_says.explicit_arithmetic_read).
        if not asked.only_explicit_claim or await asyncio.to_thread(check_arithmetic_claim, asked.claim) is not None:
            return ""
        if not await read_for_this_turn(asked.claim, timeout_s=CHECK_ASKED_S):
            return ""
        told = _what_came_of_it(asked.claim)
    except _READ_ERRORS as exc:
        record_degradation("what_her_check_found", exc, severity="info", action="her turn went on without her check's own answer")
        return ""
    if told:
        logger.info("Her runtime answers from its own check of a claim.")
    return told


def _what_came_of_it(claim: str) -> str:
    from core.epistemics.what_she_has_verified import (
        DISPUTED,
        REFUTED,
        SINGLE_SOURCE,
        SUPPORTED,
        VERIFIED,
        her_verified_facts,
    )

    fact = her_verified_facts().get(claim)
    assessment = fact.assessment() if fact is not None else None
    if assessment is None or not assessment.basis:
        return ""
    says_so = assessment.basis[0].verdict == SUPPORTED
    came_to = {
        VERIFIED: "Yes. Two independent sources say so:",
        REFUTED: "No. Two independent sources say otherwise:",
        DISPUTED: "My sources disagree on it:",
        SINGLE_SOURCE: f"One source I count says {'so' if says_so else 'otherwise'}, and I found no second one to confirm it:",
    }.get(assessment.status)
    if came_to is None:
        return ""
    return "\n\n".join([came_to, *(_as_read(reading) for reading in assessment.basis)])


def _as_read(reading: Attestation) -> str:
    host = (urlparse(reading.url).hostname or reading.publisher).removeprefix("www.")
    when = "" if reading.read_at == time.strftime("%Y-%m-%d") else f", read on {reading.read_at}"
    return f"“{reading.quote}” ([{host}]({reading.url}){when})"
