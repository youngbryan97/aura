"""What the turn being answered was read to ask for, where every door that could act on it can see it.

About thirty places used to decide for themselves whether a sentence asked for something, from the words in it, and each
acted when it thought so. The reading of a turn is taken once (core/understanding) and held here, below everything that
acts. A door that asks about this turn's words is told what was read; a door that asks about other words, or in a turn
nothing was read for, is told nothing and does what it did before.

Held twice: in the context of the turn, and by the words, since some doors run on threads of their own and some are
handed the words alone.
"""
from __future__ import annotations

import contextvars
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from core.runtime.lockdep import checked_lock

__all__ = ["Asked", "asked_by", "carried", "clear", "hold", "is_done_and_not_said", "licensed", "not_read", "take", "this_turn", "held_for",
           "held_with_requests", "was_not_read"]

#: How long a reading answers for its words outside the context of its turn: as long as a turn can run.
HELD_FOR_S = 3600.0
#: How many are held by their words.
HELD = 64


@dataclass(frozen=True)
class Asked:
    """What one turn asks for."""

    said: str
    #: The kind of thing to be brought about (core/understanding/effects.py), or ``talk``.
    effect: str
    #: ``act``, ``ask_first`` or ``talk``: what is to be done about it.
    decision: str
    #: How sure, of the kind and of its asking for anything at all.
    sure: float = 0.0
    asking: float = 0.0
    by_effect: dict[str, float] = field(default_factory=dict, hash=False, compare=False)
    at: float = 0.0
    #: The request this turn belongs to, once one is open for it.
    request_id: str = ""

    @property
    def acts(self) -> bool:
        return self.decision == "act"


_THIS_TURN: contextvars.ContextVar[Asked | None] = contextvars.ContextVar("aura_what_this_turn_asks", default=None)
#: The words of this turn where it was to be read for what it asks and was not: in time, or at all.
_UNREAD: contextvars.ContextVar[str] = contextvars.ContextVar("aura_this_turn_unread", default="")
_BY_WORDS: OrderedDict[str, Asked] = OrderedDict()
_LOCK = checked_lock("runtime.what_this_turn_asks")


def _words(text: Any) -> str:
    return " ".join(str(text or "").split())


def hold(asked: Asked) -> None:
    """Hold this reading for its turn and for its words."""
    _THIS_TURN.set(asked)
    key = _words(asked.said)
    if not key:
        return
    with _LOCK:
        _BY_WORDS.pop(key, None)
        _BY_WORDS[key] = asked
        while len(_BY_WORDS) > HELD:
            _BY_WORDS.popitem(last=False)


def clear() -> None:
    """This turn was read for nothing: doors decide as they did before."""
    _THIS_TURN.set(None)
    _UNREAD.set("")


def not_read(said: Any) -> None:
    """This turn was to be read for what it asks and was not. No door that acts on the screen opens for it on the strength of
    its words alone. LIVE 28 November 2026, 19:15, Bryan's opinion of a film ("I think Hunger Games is overrated! Tatiana is
    making me re-watch it ...") was not read within its 12 s, and the words "re-watch" and "Hunger Games" sent it to her
    desktop: she began pressing keys on his screen."""
    _UNREAD.set(_words(said))


def was_not_read(text: Any) -> bool:
    """Whether these words are, or hold, a turn that was to be read for what it asks and was not."""
    unread, key = _UNREAD.get(), _words(text)
    return bool(unread and key) and (key == unread or unread in key or (len(key.split()) >= 4 and key in unread))


def this_turn() -> Asked | None:
    return _THIS_TURN.get()


def asked_by(text: Any) -> Asked | None:
    """What was read of these words, where they are a turn's own words or a part of them."""
    key = _words(text)
    if not key:
        return None
    current = _THIS_TURN.get()
    if current is not None:
        said = _words(current.said)
        # A part of what was said is what was said, and so is a composed prompt that holds it. A turn of a word or two
        # is found by accident in anything, so it counts only at either end.
        if key in said or key.startswith(said + " ") or key.endswith(" " + said):
            return current
        if len(said.split()) >= 4 and said in key:
            return current
    with _LOCK:
        held = _BY_WORDS.get(key)
    if held is not None and time.time() - held.at <= HELD_FOR_S:
        return held
    return None


def held_for(text: Any) -> Asked | None:
    """What was last held for these words, the turn's own reading aside: where a later hold of the turn, such as the request
    it began, was made in a task whose context did not come back to the turn."""
    key = _words(text)
    with _LOCK:
        held = _BY_WORDS.get(key) if key else None
    return held if held is not None and time.time() - held.at <= HELD_FOR_S else None


def held_with_requests() -> list[Asked]:
    """The readings held lately that began a request, the latest first."""
    now = time.time()
    with _LOCK:
        held = list(_BY_WORDS.values())
    return [one for one in reversed(held) if one.request_id and now - one.at <= HELD_FOR_S]


def carried(words: Any = "") -> dict[str, Any] | None:
    """The reading of this turn, as a job for another process of hers carries it."""
    asked = (asked_by(words) if str(words or "").strip() else None) or _THIS_TURN.get()
    if asked is None:
        return None
    return {"said": asked.said[:4000], "effect": asked.effect, "decision": asked.decision, "request_id": asked.request_id}


def take(job: Any) -> None:
    """The reading a job carries, held while it is done; nothing held where it carries none."""
    clear()
    if isinstance(job, dict) and str(job.get("said") or "").strip():
        hold(Asked(said=str(job["said"]), effect=str(job.get("effect") or ""), decision=str(job.get("decision") or ""),
                   request_id=str(job.get("request_id") or ""), at=time.time()))


def is_done_and_not_said(text: Any) -> bool:
    """Whether what these words ask for is brought about by work of hers or by something done, so that the reply is to say so
    and not to be it. LIVE 24 November 2026, asked for an app of her houseplants, "I'm building the plant-watering tracker
    and will confirm here when it's ready" was refused for not covering the six things asked of the app, seven drafts
    running, for over five minutes; and "I'm on it. Let me first look at what actually exists" as a plan let slip."""
    asked = asked_by(text)
    return asked is not None and (bool(asked.request_id) or (asked.acts and asked.effect in _DONE_AND_NOT_SAID))


#: Kinds that are met by something being done, and not by what the reply says.
_DONE_AND_NOT_SAID = frozenset({"program", "program_changed", "found", "on_machine", "sent", "kept", "resume", "status"})


def licensed(text: Any, *effects: str) -> bool | None:
    """Whether these words were read as asking for one of these effects now; None where they were not read."""
    asked = asked_by(text)
    if asked is None:
        return None
    return asked.acts and asked.effect in effects
