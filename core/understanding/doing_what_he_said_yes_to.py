"""An act that waited for Bryan's word, done once he has said yes to it, or let go where he said no.

It is done as he was shown it and only once, through her Will and her permissions, as anything she turns to with his yes
is (core/cognition/invoking_herself.py do_as_held). What it came to is put on the request it was for, as a try of that
request, and told in the conversation as what any other came to is. Where he said no, the request is set aside, and
nothing else is tried for it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from core.runtime.errors import record_degradation
from core.understanding.acts_held import HeldAct, get_acts_held
from core.understanding.requests_of_her import SET_ASIDE, Part, Request, Try, get_requests_of_her

logger = logging.getLogger("Aura.Understanding.DoingWhatHeSaidYesTo")

__all__ = ["he_said_no", "he_said_yes"]


def _request_of(act: HeldAct) -> Request | None:
    return get_requests_of_her().get(act.request_id) if act.request_id else None


async def he_said_yes(act: HeldAct, told: Callable[[Request], Awaitable[None]]) -> bool:
    """Do an act that has been taken, and say what it came to; whether it came back done."""
    from core.cognition.invoking_herself import do_as_held
    from core.understanding.carriers.turning_to_herself import TASK, TURNED_TO, _came_back
    from core.understanding.carrying_out import stands_by

    began, done, says = time.time(), False, ""
    try:
        done, says = _came_back(await do_as_held(act.skill, act.params, no_more_than=act.scope))
    except asyncio.CancelledError:
        # It may have been done. Left as it is, it is read after a restart as one that may have been.
        raise
    except Exception as exc:  # noqa: BLE001 - an act that breaks is one that did not come back done
        record_degradation("doing_what_he_said_yes_to", exc, severity="warning", action=f"an act he said yes to broke off: {act.skill}")
    await get_acts_held().came(act, done)
    logger.info("An act he said yes to %s: %s", "came back done" if done else "did not come back done", act.skill)
    request = await asyncio.to_thread(_request_of, act)
    if request is None:
        return done
    request.tries.append(Try(at=began, how=f"{TURNED_TO}{act.skill}, with their yes", came_to="came back done" if done else "did not come back done"))
    if says:
        request.made["what came back"] = says[:1600]
    request.parts = [Part(TASK, "met" if done else "unmet", f"{act.skill} {'came back done' if done else 'did not come back done'}, with their yes")]
    await get_requests_of_her().changed(request, stands=stands_by(request.parts), now="")
    await told(request)
    return done


async def he_said_no(act: HeldAct) -> None:
    """Set aside the request an act that will not be done was for: no to the act is not a yes to another way."""
    request = await asyncio.to_thread(_request_of, act)
    if request is not None:
        request.tries.append(Try(at=time.time(), how="they said no to it", came_to="set aside"))
        await get_requests_of_her().changed(request, stands=SET_ASIDE, now="")
    logger.info("An act he said no to is let go: %s", act.skill)
