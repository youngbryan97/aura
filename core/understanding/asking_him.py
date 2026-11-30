"""Asking Bryan, from anywhere in her, of something she would do that he is asked about.

What she said she would do could ask him, and nothing else of hers could: in a pause, between two steps, and on her own
time, what he is asked about was refused. Bryan, 30 November 2026: "'Can I connect to [blank] device' or something
(again. General)". So whatever she is doing, such an act waits for him on its card (core/understanding/acts_held.py), as
a request of her own. What comes of it is told in the conversation as what comes of any other is, across a restart too.

She asks of one act once. It is not asked again while it waits, and where he has said no to it, it is let go.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Mapping
from typing import Any

from core.understanding.acts_held import DENIED, WAITS, HeldAct, get_acts_held
from core.understanding.requests_of_her import HERSELF, UNMET, Step, get_requests_of_her
from core.understanding.steps_of_a_promise import WAITS as STEP_WAITS
from core.understanding.steps_of_a_promise import as_parts
from core.understanding.what_she_says_she_does import HERS

logger = logging.getLogger("Aura.Understanding.AskingHim")

__all__ = ["asks_him"]

#: How much of what she was thinking about is kept with it, in characters.
THOUGHT = 1600


def asks_him(concern: Any) -> Any:
    """How an act for ``concern`` is asked of him, where what raised it has no way of its own
    (core/cognition/invoking_herself.py Concern.hold)."""

    async def hold(skill: str, params: Mapping[str, Any], what_for: str, scope: str, into: tuple[Any, ...]) -> HeldAct | None:
        acts, ledger = get_acts_held(), get_requests_of_her()
        before = await asyncio.to_thread(acts.like_it, skill, params, into)
        if before is not None:
            if before.stands == DENIED:
                logger.info("%s is not asked for: he said no to it", skill)
            return before if before.stands == WAITS else None
        known_as = secrets.token_hex(4)
        act = await acts.hold(skill, params, what_for=what_for, scope=scope, request_id=known_as, into=into)
        if act is None:
            return None
        # A line of its own: nothing said in a conversation is taken for more of it.
        request = ledger.asked(str(concern.what)[:THOUGHT], effect=HERS, conversation=HERSELF, known_as=known_as)
        request.stands, request.his = UNMET, not concern.for_somebody_else
        request.steps = [Step("", stands=STEP_WAITS, way=skill, says=f"{skill} waits for their word, on its card with the code {act.code}")]
        request.parts = as_parts(request.steps)
        await ledger.changed(request)
        return act

    return hold
