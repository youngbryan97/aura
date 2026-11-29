"""Authority entry for changes to the active identity."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.will import WillDecision


def authorize_identity_reflection(proposal: str) -> WillDecision:
    from core.will import ActionDomain, get_will

    return get_will().decide(
        content=proposal, source="identity_reflection",
        domain=ActionDomain.STATE_MUTATION, priority=0.7,
    )
