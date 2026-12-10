"""Carry social observations from a delivered exchange into her model of the person.

The worker has the admitted clauses and any verified predecessor in the same
conversation. This observation does not advance the response engine's state.
"""
from __future__ import annotations

import logging

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.WatchingPeople")


def watch_a_typed_exchange(who: str, said: str, she_replied: str, *, previous_reply: str = "") -> bool:
    """Record the form of the person's turn and which verified reply it faced."""
    who = " ".join(str(who or "").split())
    said = str(said or "")
    if not who or not said.strip():
        return False
    try:
        from core.conation.what_she_wants import get_what_she_wants
        from core.consciousness.theory_of_mind import watch_the_turn
        from core.language.what_she_is_asked_to_do import grammatical_move

        their_act = grammatical_move(said)
        if not their_act:
            return False
        her_act = (grammatical_move(previous_reply) or "reply") if previous_reply else ""
        subjects = get_what_she_wants().about.read_already(said, she_replied) or []
        topic = next((subject.title for subject in subjects if 0 in subject.named_in), "")
        watch_the_turn(who, their_act=their_act, her_act=her_act, topic=topic)
        logger.info("Her model of %s saw a %s about %s, facing her %s.", who, their_act,
                    topic or "nothing named", her_act or "opening")
        return True
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("watching_people", exc, severity="warning",
                           action="her model of the person did not see this typed exchange")
        return False
