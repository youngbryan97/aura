"""Her tool loop pauses between its steps, and what she turns to there comes back into it.

Every loop in which she uses her tools comes through here: somebody's turn, and work of her own. A call made is a step
taken (core/agency/between_her_steps.py says what she can do with the moment after one). What came of turning to a part
of herself goes into the loop as a call of hers and what it came back with, in the form her template gives one, so the
next step is taken knowing it.

Something worked out, or a skill used, is kept with the calls of the turn, and what she answers can rest on it. What her
model says when it is asked for advice is not: the same model writes the answer, and would be its own evidence.

A pause is no longer than the longest pass so far, and leaves time for a call and then a reply after it, which is what
this_pass_writes asks for. A loop that gives no time by which it must be writing has none to spare here.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from core.agency.between_her_steps import InSteps
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.PausingBetweenSteps")

__all__ = ["Aside", "in_steps", "spare_s", "what_came_between"]


@dataclass(frozen=True)
class Aside:
    """What came of a part of her turned to between two steps."""

    #: Her call and what it came back with, for the loop to go on from.
    messages: list[dict[str, Any]]
    #: The call as the loop keeps its own, or None where nothing may rest on it.
    call: dict[str, Any] | None


def in_steps(objective: Any, context: Any) -> InSteps:
    """A tool loop, as something she is doing in steps."""
    from core.memory.what_she_was_asked_to_keep import (
        somebody_else_is_speaking,
        the_owner_is_speaking,
    )

    held = context if isinstance(context, Mapping) else {}
    waits = bool(held.get("a_person_is_waiting"))
    # Where somebody waits on it and it is not known to be Bryan, it is for somebody else.
    theirs = somebody_else_is_speaking() or (waits and not the_owner_is_speaking())
    return InSteps("what somebody asked of her" if waits else "something of her own", toward=str(objective or ""),
                   somebody_waits=waits, for_somebody_else=theirs, no_more_than=str(held.get("authorised_effect_scope") or ""))


def spare_s(write_by: float, longest_pass_s: float, now: float) -> float:
    """How many seconds a pause may take, from when the loop must be writing and its longest pass so far."""
    if write_by <= 0.0 or longest_pass_s <= 0.0:
        return 0.0
    return max(0.0, min(longest_pass_s, write_by - now - 2.0 * longest_pass_s))


async def what_came_between(course: InSteps, step: str, done: bool, brought_back: Any, *, write_by: float,
                            longest_pass_s: float, serialize: Callable[[str, Any], str],
                            can_pause: bool = True) -> Aside | None:
    """The moment after a step, and what came of it; None where she goes on. It never ends the loop."""
    has_s = spare_s(write_by, longest_pass_s, time.monotonic()) if can_pause else 0.0
    began = time.monotonic()
    from core.brain.llm_health_router_gate_owners import lending_the_gate

    try:
        # The loop generates nothing until this is over, so what she turns to can have her model. Choosing takes time
        # too, so all of it is held to what there is.
        if has_s <= 0.0:
            await course.after(step, done, "", has_s=0.0)
            return None
        async with lending_the_gate():
            came = await asyncio.wait_for(course.after(step, done, str(brought_back or ""), has_s=has_s), timeout=has_s)
    except TimeoutError:
        logger.info("what she turned to between two steps did not come back in the %.0f s there were", has_s)
        return None
    except (AttributeError, ImportError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError) as why:
        record_degradation("pausing_between_steps", why, severity="info", action="she goes on to the next step")
        return None
    if came is None:
        return None
    from core.brain.llm.her_steps import came_back_done
    from core.cognition.her_ways_of_thinking import Advised
    from core.cognition.worked_apart import Worked

    way, found = came
    advised = isinstance(found, Advised)
    if isinstance(found, Worked):
        if not found.established:
            return None
    elif not advised and not came_back_done(found):
        return None
    name = re.sub(r"\W+", "_", way).strip("_") or "a_part_of_herself"
    if isinstance(found, Mapping):
        payload = found
    elif advised:
        payload = {"advice": str(found)}
    else:
        payload = {"ok": True, "result": str(found)}
    result = serialize(name, payload)
    made = f"call_{uuid.uuid4().hex[:12]}"
    logger.info("between two steps she turned to %s, which came back in %.1f s%s", way, time.monotonic() - began,
                " with advice" if advised else "")
    messages = [
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": made, "type": "function", "function": {"name": name, "arguments": {}}}]},
        {"role": "tool", "tool_call_id": made, "name": name, "content": result},
    ]
    return Aside(messages, None if advised else {"id": made, "tool": name, "args": {}, "result": result,
                                                 "effect_observed": False, "ok": True})
