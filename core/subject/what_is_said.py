"""What the people in a run say to her, read by her own reader before the run starts.

Live, her encoder is up and her reader takes each message as it comes
(core/kernel/turn_door.py, appraise_the_turn). A campaign had neither, so for
every run up to 22 December 2026 what somebody said could not bear on her. A
campaign's lines are known before it starts. They are measured once here, with
her live encoder and in one batch, and held: every arm reads a line as the same
numbers, and no arm waits for a model.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Iterable
from typing import Any

from core.epistemics.what_her_record_refutes import prewarm_reader
from core.kernel.turn_door import USER_ORIGINS
from core.subject.conditions import CONDITIONS

logger = logging.getLogger("Aura.Subject.WhatIsSaid")

__all__ = ["CannotHearError", "hear_in_advance", "lines_people_say", "read_in_advance"]


class CannotHearError(RuntimeError):
    """What people say in this run cannot be read or weighed, so the run is not one of her with people."""


def lines_people_say(runtime: Any, *more: str) -> tuple[str, ...]:
    """Every line a person says to her in this run: the script's, the conversation tape's if it has one, and ``more``."""
    tape = getattr(runtime, "conversation_tape", None)
    said = [c.objective for c in CONDITIONS if c.origin in USER_ORIGINS and c.objective]
    if tape is not None:
        said += [tape.at(index) for index in range(int(tape.provenance()["turns"]))]
    return tuple(dict.fromkeys((*said, *more)))


def read_in_advance(lines: Iterable[str]) -> dict[str, Any]:
    """Measure these lines and hold them. How many there are, how many were read, and a digest of the numbers.

    Two processes of one campaign with different digests heard different things.
    """
    from core.interiority.what_a_turn_did import TASK, her_turn_reader
    from core.memory.embedding_runtime import her_query_vector, hold_query_vectors
    from core.self.recognition import claims_about_her

    lines = tuple(lines)
    # What somebody says she feels is read on its own as well (core/kernel/turn_door.py, what_they_expressed).
    wanted = [*lines, *(claim for line in lines for claim in claims_about_her(line))]
    read = hold_query_vectors(wanted, TASK) if her_turn_reader() is not None else 0
    digest = hashlib.sha256()
    for text in dict.fromkeys(wanted):
        vector = her_query_vector(text, TASK) if read else None
        digest.update(b"unread" if vector is None else vector.tobytes())
    if read < len(set(wanted)):
        logger.warning("%d of %d things said in this run could not be read; she will not know what they mean.",
                       len(set(wanted)) - read, len(set(wanted)))
    return {"lines": len(set(wanted)), "read": read, "digest": digest.hexdigest()}


async def hear_in_advance(lines: Iterable[str]) -> dict[str, Any]:
    """`read_in_advance` for a run that is starting on an event loop. Raises where any line went unread, or where the
    model she weighs one statement against another with is not up.

    Her encoder does not load on a loop's own thread: it answers nothing and
    loads beside it. Asked from there, as this was until 16:00 on 22 December
    2026, a run read none of its lines, said so once in its log, and went on.

    That model loads the first time a turn needs it, and a turn's phase has a
    limit on the machine's clock. The same evening the phase that decides what a
    message asks for ran past 12 s while it loaded, in 4 of 18 runs, all on a busy
    machine. In the other 14 she took that turn for a request about code, and in
    those four she did not. It is up before the first turn now, so no turn waits.
    """
    heard = await asyncio.to_thread(read_in_advance, tuple(lines))
    if heard["read"] < heard["lines"]:
        raise CannotHearError(
            f"{heard['lines'] - heard['read']} of {heard['lines']} things said in this run could not be read: "
            "her encoder is not here, or another process holds the model lane"
        )
    if not await asyncio.to_thread(prewarm_reader):
        raise CannotHearError("the model she weighs statements with is not here, or there is no room for it now")
    return heard
