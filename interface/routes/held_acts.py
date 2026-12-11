"""The cards for acts of hers that wait for Bryan's word: each shown whole, and answered only here and by him.

Nothing anybody says in a conversation answers one. Its buttons are for the owner's own surface (interface/routes/
devices.py), and a yes is not taken from a button: she can press one. It is asked for by the Mac, by Touch ID or
password, for the act with the code its card shows (core/capabilities/the_owner_confirms.py). It asks once at a time, so
that asking again and again cannot be what gets a yes.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from core.runtime.lockdep import checked_async_lock
from core.understanding.acts_held import DOING, WAITS, HeldAct, get_acts_held
from interface.routes.devices import _require_owner

logger = logging.getLogger("Aura.HeldActs")

router = APIRouter()

#: What each scope an act can have means to him (core/skills/action_scope.py).
DOES = {"state_mutation": "Changes what Aura keeps", "foreground_browser_dialogue": "Uses a page in your browser",
        "foreground_desktop_control": "Uses your screen, keyboard or mouse", "external_io": "Reaches outside this Mac",
        "privileged_mutation": "Can change this Mac, such as by running commands or installing things",
        "unknown": "What it does can't be told from what it is given"}


class Named(BaseModel):
    """The act an answer is for, by the digest of exactly what its card showed."""

    digest: str = Field(min_length=64, max_length=64, pattern="^[0-9a-f]{64}$")


#: Held while the Mac is asking about one.
_ASKING = checked_async_lock("routes.held_acts.asking")


def _card(act: HeldAct, before: str) -> dict[str, Any]:
    return {"id": act.id, "skill": act.skill, "what_for": act.what_for, "does": DOES.get(act.scope, act.scope), "inputs": act.params,
            "code": act.code, "digest": act.digest, "at": act.at, "stands": act.stands,
            # Where it goes that she has not been let into. A place nothing tells from others is asked about each time.
            "into": [{"called": place["called"], "once": bool(place["known_by"])} for place in act.into],
            # One just like it was being done when she was closed, or was done: this may be doing it again.
            "before": before}


@router.get("/held-acts")
async def held_acts(request: Request) -> dict[str, Any]:
    """Every act that waits for his word, or is being done now."""
    _require_owner(request)

    def read() -> list[dict[str, Any]]:
        acts = get_acts_held()
        return [_card(act, acts.before(act)) for act in acts.waiting()]

    return {"acts": await asyncio.to_thread(read)}


async def _the_act(act_id: str, named: Named) -> HeldAct:
    act = await asyncio.to_thread(get_acts_held().get, act_id)
    if act is None or act.stands != WAITS or not secrets.compare_digest(act.digest, named.digest):
        raise HTTPException(status_code=409, detail="That act isn't waiting any more, or isn't the one its card showed.")
    return act


@router.post("/held-acts/{act_id}/approve")
async def approve(act_id: str, named: Named, request: Request) -> dict[str, Any]:
    """Ask the owner at the Mac, and where they confirm, do the act once."""
    _require_owner(request)
    act = await _the_act(act_id, named)
    if _ASKING.locked():
        raise HTTPException(status_code=409, detail="The Mac is already asking about an act. Answer that one first.")
    async with _ASKING:
        from core.capabilities.the_owner_confirms import the_owner_confirms

        if not await the_owner_confirms(f"let Aura use {act.skill}, as the card with the code {act.code} shows"):
            return {"confirmed": False, "stands": WAITS}
        taken = await get_acts_held().take(act.id, named.digest)
    if taken is None:
        raise HTTPException(status_code=409, detail="That act isn't waiting any more, or isn't the one its card showed.")
    from core.understanding.doing_what_he_said_yes_to import he_said_yes
    from core.utils.task_tracker import get_task_tracker
    from interface.routes.chat_carrying_out import resume_held_work, tell_what_it_came_to

    get_task_tracker().create_task(
        he_said_yes(taken, tell_what_it_came_to, resume=resume_held_work), name=f"held_act.{taken.id}",
    )
    return {"confirmed": True, "stands": DOING}


@router.post("/held-acts/{act_id}/deny")
async def deny(act_id: str, named: Named, request: Request) -> dict[str, Any]:
    """Let an act go, with nothing done. Doing nothing needs nobody to confirm it."""
    _require_owner(request)
    act = await get_acts_held().deny((await _the_act(act_id, named)).id, named.digest)
    if act is None:
        raise HTTPException(status_code=409, detail="That act isn't waiting any more.")
    from core.understanding.doing_what_he_said_yes_to import he_said_no

    await he_said_no(act)
    return {"stands": act.stands}
