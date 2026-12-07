"""What a research cycle may say, and what it may believe it learned.

Small policies, lifted out of ``ResearchCycle`` because none of them touch
the cycle's state and the class was well past the size the ratchet allows.
Each one is a CP126 finding:

* ``69bca04d`` — the resident model was asked to "research" a topic it can
  only recall, and its prose was mined for concrete facts. A finding with
  no external source now carries a prefix that travels with it into
  knowledge and memory.
* ``0d164a09`` — a generated sentence was appended straight to the
  identity narrative. Since 7 December 2026 research writes no sentence of
  her identity at all, so the check that admitted or refused one went with
  it (ResearchCycle._update_narrative).
* ``0768770c`` — a denied tool, a saturated model, a parse error and a
  network outage all counted identically toward suppressing a goal, so two
  of them permanently retired a valuable initiative.
"""

from __future__ import annotations

__all__ = [
    "PARAMETRIC_PREFIX",
    "is_transient_failure",
    "label_findings",
]

#: Prefix carried by anything derived without consulting a source outside
#: the model.
PARAMETRIC_PREFIX = "[unverified — from the model's own training, no source consulted] "

#: Failures that say nothing about whether the GOAL is researchable.
_TRANSIENT_FAILURE_MARKERS = (
    "timeout",
    "timederror",
    "connection",
    "network",
    "unavailable",
    "ratelimit",
    "rate limit",
    "429",
    "saturat",
    "denied",
    "permission",
    "jsondecode",
    "parse",
    "cancelled",
)



def label_findings(findings: list[str], parametric: bool) -> list[str]:
    """Mark findings that rest on recall rather than a consulted source."""
    if not parametric:
        return findings
    return [
        item if item.startswith(PARAMETRIC_PREFIX) else PARAMETRIC_PREFIX + item
        for item in findings
    ]


def is_transient_failure(error_text: str) -> bool:
    """Whether a failure was about the lane rather than about the goal."""
    from core.conversation.word_markers import names_any

    return names_any(str(error_text or "").lower(), _TRANSIENT_FAILURE_MARKERS)
