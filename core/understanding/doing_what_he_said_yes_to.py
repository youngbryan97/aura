"""An act that waited for Bryan's word, done once he has said yes to it, or let go where he said no.

It is done as he was shown it and only once, through her Will and her permissions (core/cognition/invoking_herself.py
do_as_held). She has been let into each place it goes into, and does not ask about those again. What it came to is put on
the request it was for, as a try of that request, and told in the conversation as what any other came to is. Where he
said no, the request is set aside, and nothing else is tried for it.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from core.runtime.errors import record_degradation
from core.understanding.acts_held import HeldAct, get_acts_held
from core.understanding.requests_of_her import SET_ASIDE, Request, Step, Try, get_requests_of_her

logger = logging.getLogger("Aura.Understanding.DoingWhatHeSaidYesTo")

__all__ = ["he_said_no", "he_said_yes"]


def _request_of(act: HeldAct) -> Request | None:
    return get_requests_of_her().get(act.request_id) if act.request_id else None


async def he_said_yes(
    act: HeldAct,
    told: Callable[[Request], Awaitable[None]],
    *,
    resume: Callable[[Request], bool] | None = None,
) -> bool:
    """Do an act that has been taken, and say what it came to; whether it came back done."""
    from core.cognition.invoking_herself import do_as_held
    from core.skills.action_scope import within_scope
    from core.skills.where_it_goes import Place, let_into
    from core.understanding.carriers.turning_to_herself import NO_MORE_THAN, SAYS, TURNED_TO, _settled_return
    from core.understanding.carrying_out import stands_by, wait_for_attempt
    from core.understanding.steps_of_a_promise import DONE, MAY_BE_DONE, OPEN, WAITS, as_parts, can_be_taken

    request = await asyncio.to_thread(_request_of, act)
    if request is not None:
        await wait_for_attempt(request)
    began, says = time.time(), ""
    done: bool | None = None  # not known, where it breaks off
    into = tuple(Place(**place) for place in act.into)
    try:
        await let_into(into)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("doing_what_he_said_yes_to", exc, severity="warning", action="she asks again about a place he said yes to")
    try:
        result = await do_as_held(act.skill, act.params, no_more_than=act.scope, into=into)
        done, says = _settled_return(result, effect_started=not within_scope(act.scope, NO_MORE_THAN))
    except asyncio.CancelledError:
        # It may have been done. Left as it is, it is read after a restart as one that may have been.
        raise
    except Exception as exc:  # noqa: BLE001 - an act that breaks off may have been done by then
        record_degradation("doing_what_he_said_yes_to", exc, severity="warning", action=f"an act he said yes to broke off: {act.skill}")
    await get_acts_held().came(act, done)
    came_to = "broke off, and may have been done" if done is None else "came back done" if done else "did not come back done"
    logger.info("An act he said yes to %s: %s", came_to, act.skill)
    if request is None or request.removed_at:
        return done is True
    waiting = [step for step in request.steps if step.stands == WAITS]
    exact = [step for step in waiting if step.held_act_id == act.id]
    if len(exact) == 1:
        step = exact[0]
    elif len(waiting) == 1 and not waiting[0].held_act_id:
        step = waiting[0]
    elif not request.steps:
        # Legacy cards predating the saved step ledger.
        step = Step("")
        request.steps = [step]
    else:
        return done is True
    request.tries.append(Try(at=began, how=f"{TURNED_TO}{act.skill}, with their yes", came_to=came_to))
    step.way, step.says = act.skill, says[:SAYS] if done else ""
    step.stands = MAY_BE_DONE if done is None else DONE if done else OPEN
    step.held_act_id = ""
    if done is False:
        step.tried.append(act.skill)
    if done:
        request.made["what came back"] = "\n\n".join(
            one.says for one in request.steps if one.stands == DONE
        )[:SAYS]
    request.parts = as_parts(request.steps)
    await get_requests_of_her().changed(request, stands=stands_by(request.parts), now="")
    if not (done and resume is not None and can_be_taken(request.steps) and resume(request)):
        await told(request)
    return done is True


async def he_said_no(act: HeldAct) -> None:
    """Set aside the request an act that will not be done was for: no to the act is not a yes to another way."""
    request = await asyncio.to_thread(_request_of, act)
    if request is not None:
        request.tries.append(Try(at=time.time(), how="they said no to it", came_to="set aside"))
        await get_requests_of_her().changed(request, stands=SET_ASIDE, now="")
    logger.info("An act he said no to is let go: %s", act.skill)
