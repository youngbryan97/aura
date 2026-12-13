"""An act that waited for Bryan's word, done once he has said yes to it, or let go where he said no.

It is done as he was shown it and only once, through her Will and her permissions (core/cognition/invoking_herself.py
do_as_held). She has been let into each place it goes into, and does not ask about those again. What it came to is put on
the request it was for, as a try of that request, and told in the conversation as what any other came to is. Where he
said no, the request is set aside, and nothing else is tried for it.
"""
from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import replace

from core.runtime.errors import record_degradation
from core.understanding.acts_held import DENIED, DONE as ACT_DONE, FAILED, UNKNOWN, HeldAct, get_acts_held
from core.understanding.requests_of_her import SET_ASIDE, Request, RequestsOfHer, Step, Try, get_requests_of_her

logger = logging.getLogger("Aura.Understanding.DoingWhatHeSaidYesTo")

__all__ = ["he_said_no", "he_said_yes", "restore_held_act_outcomes", "work_after_held_act"]


def _request_of(act: HeldAct) -> Request | None:
    return get_requests_of_her().get(act.request_id) if act.request_id else None


def work_after_held_act(request: Request, act: HeldAct, *, legacy: bool) -> Request | None:
    """Project a stored outcome onto the step that held this act."""
    from core.understanding.carriers.turning_to_herself import SAYS, TURNED_TO
    from core.understanding.carrying_out import stands_by
    from core.understanding.steps_of_a_promise import DONE, MAY_BE_DONE, OPEN, WAITS, as_parts, can_be_taken

    if (act.request_id != request.id or request.removed_at or type(act.settled_at) not in (int, float)
            or not math.isfinite(act.settled_at) or act.settled_at <= 0 or not isinstance(act.result_text, str)):
        return None
    waiting = [index for index, step in enumerate(request.steps) if step.stands == WAITS]
    exact = [index for index in waiting if request.steps[index].held_act_id == act.id]
    if act.stands == DENIED and (len(exact) == 1 or (legacy and not exact)):
        tries = [*request.tries, Try(act.settled_at, "they said no to it", "set aside")]
        steps = list(request.steps)
        if exact:
            index = exact[0]
            steps[index] = replace(steps[index], held_act_id="", stands=OPEN, says="The owner declined this action.")
        return replace(request, steps=steps, parts=as_parts(steps), tries=tries,
                       stands=SET_ASIDE, now="", changed_at=act.settled_at, held_act_continuation="")
    if act.stands not in {ACT_DONE, FAILED, UNKNOWN}:
        return None

    steps = list(request.steps)
    if len(exact) == 1:
        index = exact[0]
    elif legacy and len(waiting) == 1 and not steps[waiting[0]].held_act_id:
        index = waiting[0]
    elif legacy and not steps:
        steps, index = [Step("")], 0
    else:
        return None
    previous = steps[index]
    done = act.stands == ACT_DONE
    stands = DONE if done else OPEN if act.stands == FAILED else MAY_BE_DONE
    steps[index] = replace(previous, way=act.skill, says=act.result_text[:SAYS] if done else "",
                           stands=stands, held_act_id="",
                           tried=[*previous.tried, act.skill] if act.stands == FAILED else previous.tried)
    came_to = "came back done" if done else (
        "did not come back done" if act.stands == FAILED else "broke off, and may have been done"
    )
    attempt = Try(act.settled_at, f"{TURNED_TO}{act.skill}, with their yes", came_to)
    made = request.made
    if done:
        made = {**made, "what came back": "\n\n".join(step.says for step in steps if step.stands == DONE)[:SAYS]}
    parts = as_parts(steps)
    stopped = request.stands == SET_ASIDE
    return replace(request, steps=steps, parts=parts, tries=[*request.tries, attempt], made=made,
                   stands=SET_ASIDE if stopped else stands_by(parts), now="", changed_at=act.settled_at,
                   held_act_continuation=act.id if done and not stopped and can_be_taken(steps) else "")


async def restore_held_act_outcomes(ledger: RequestsOfHer, request: Request) -> bool:
    """Finish a Work update interrupted after the act ledger committed."""
    from core.understanding.steps_of_a_promise import WAITS

    if request.removed_at:
        return False
    recovered = False
    for step in request.steps:
        if step.stands == WAITS and step.held_act_id:
            act = await asyncio.to_thread(get_acts_held().get, step.held_act_id)
            if act is not None and await ledger.keep_held_act_outcome(request, act):
                recovered = True
    return recovered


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
    from core.understanding.carriers.turning_to_herself import NO_MORE_THAN, SAYS, _settled_return
    from core.understanding.carrying_out import wait_for_attempt

    request = await asyncio.to_thread(_request_of, act)
    if request is not None:
        await wait_for_attempt(request)
    says = ""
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
    settled = await get_acts_held().came(act, done, result_text=says[:SAYS])
    if settled is None:
        return False
    logger.info("Approved act %s settled as %s.", settled.skill, settled.stands)
    if request is None or not await get_requests_of_her().keep_held_act_outcome(request, settled, legacy=True):
        return done is True
    if not (request.held_act_continuation and resume is not None and resume(request)):
        await told(request)
    return done is True


async def he_said_no(act: HeldAct) -> None:
    """Set aside the request an act that will not be done was for: no to the act is not a yes to another way."""
    request = await asyncio.to_thread(_request_of, act)
    if request is not None:
        settled = await asyncio.to_thread(get_acts_held().get, act.id)
        if settled is not None and settled.stands == DENIED:
            await get_requests_of_her().keep_held_act_outcome(request, settled, legacy=True)
    logger.info("An act he said no to is let go: %s", act.skill)
