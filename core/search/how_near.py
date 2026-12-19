"""Whether what a search found is about what was looked up, by her own measure of evidence.

On 19 December 2026, of 48 answers her search gave to 24 plain questions, 13 were about something else: "the rules of
cribbage" was answered with the rules of Outlook, and "who wrote Middlemarch" with the meaning of "wrote". The engine had
answered with pages about one word of the question, as engines do when they take the asker for a machine, and the check for
that read shared words and passed every one of them.

Her reader of evidence (core/cognition/evidence_relevance.py) measures how well a passage can answer a question, with limits
settled on matched and mismatched pairs of its own. It loads nothing here: where her encoder is not in, nothing can be said.
Choosing pages, passages and sentences by it as well was measured and is not done: 22 to 25 right of 30 whichever way, where
the words they share give 23, for up to 14 seconds a question.
"""
from __future__ import annotations

from collections.abc import Sequence
from statistics import median
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.cognition.evidence_relevance import EvidenceAlignment

__all__ = ["mostly_about_something_else", "nothing_about", "what_is_about"]


def _how_near(asked: str, found: Sequence[str]) -> list[EvidenceAlignment] | None:
    """How near each of ``found`` is to what was asked. None where any of it cannot be measured now, so that nothing
    measured is set beside something that was not. Not on her event loop."""
    from core.cognition.evidence_relevance import assess_evidence_cohort

    if not str(asked or "").strip() or not found:
        return None
    measured = assess_evidence_cohort((asked,), found)[0]
    return measured if all(one.measured or one.reason == "empty" for one in measured) else None


def mostly_about_something_else(asked: str, found: Sequence[str]) -> bool | None:
    """Whether the greater part of what an engine gave is not about what was asked. None where it cannot be measured.

    Over 30 plain questions the middle result of a set about one word came to 0.53 at most, and of a real set to 0.72 at
    least; the floor that matched pairs clear (0.69) lies between. Being wrong here costs asking the next engine."""
    from core.cognition.evidence_relevance import EVIDENCE_MATCHED_FLOOR

    near = _how_near(asked, found)
    return None if near is None else median(one.score or 0.0 for one in near) < EVIDENCE_MATCHED_FLOOR


def nothing_about(asked: str, found: Sequence[str]) -> bool:
    """Whether all of it was measured and none of it can be an answer to what was asked."""
    near = _how_near(asked, found)
    return near is not None and not any(one.relevant for one in near)


def what_is_about(asked: str, found: Sequence[str]) -> list[int]:
    """Which of ``found`` can be an answer to what was asked, the nearest first; all of them, in order, where it cannot be
    measured."""
    near = _how_near(asked, found)
    if near is None:
        return list(range(len(found)))
    return sorted((place for place, one in enumerate(near) if one.relevant), key=lambda place: -(near[place].score or 0.0))
