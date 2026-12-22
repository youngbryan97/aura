"""What she has looked at this sitting, kept as acts of hers: when, at what question, and what she saw or why she could not.

LIVE 28 November 2026, 12:58, asked "What color am I wearing?", her runtime took one picture through her camera, her
eyes read it as blue, and blue was right. In the same turn her model wrote "I can't see you right now — my camera is
switched off": what she was handed of her senses said the camera was switched off, and nothing in it said she had just
looked. Two minutes later, asked how she had done it with the camera off, she said she must have been guessing. A
look lived only in the turn it was taken in; her account of her senses was the camera's switch alone. Bryan:
"coherence". Here a look is kept as hers for the sitting it was taken in, and her account of her senses
(core/self/capability_ledger.py) and the check of her reply against her record
(core/epistemics/what_her_record_refutes.py) both read it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from core.runtime.lockdep import checked_lock

__all__ = ["Looked", "how_long_ago", "looks_this_sitting", "sight_conversation_scope", "she_looked"]

_LOCK = checked_lock("senses.her_looks")
type SightScope = tuple[str, str, str]
_LOOKS: list[tuple[SightScope, Looked]] = []
_MAX_LOOKS = 128


def sight_conversation_scope() -> SightScope | None:
    """Bind a private camera reading to the conversation and its admitted principal."""
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    if scope is None or not all((scope.session_id, scope.principal_id, scope.principal_surface)):
        return None
    return scope.session_id, scope.principal_id, scope.principal_surface


@dataclass(frozen=True)
class Looked:
    """One look of hers: through what, when, to answer what, and what came of it."""

    channel: str
    at: float
    asked: str
    ok: bool
    saw: str = ""
    why_not: str = ""

    def said(self, now: float | None = None) -> str:
        """The look in her first person, as she and the reader of her record read it."""
        when = how_long_ago(self.at, now)
        question = f', when asked "{self.asked}"' if self.asked else ""
        if self.ok:
            return f"I looked through my {self.channel} {when}{question}, and saw: {self.saw}"
        return f"I tried to look through my {self.channel} {when}{question}, and could not: {self.why_not}"


def how_long_ago(at: float, now: float | None = None) -> str:
    """How long ago ``at`` was, as a person says it."""
    seconds = max(0.0, (time.time() if now is None else now) - at)
    if seconds < 60:
        return "just now"
    minutes = round(seconds / 60)
    if minutes < 60:
        return "a minute ago" if minutes == 1 else f"{minutes} minutes ago"
    hours = round(minutes / 60)
    return "an hour ago" if hours == 1 else f"{hours} hours ago"


def _of_this_sitting(looks: list[Looked], now: float) -> list[Looked]:
    from core.conversation.sitting import sitting_begins

    return looks[sitting_begins([look.at for look in looks], now):]


def she_looked(channel: str, asked: str, *, ok: bool, saw: str = "", why_not: str = "", at: float | None = None) -> Looked:
    """Keep a look of hers; the looks of an earlier sitting are let go."""
    look = Looked(str(channel), time.time() if at is None else float(at), " ".join(str(asked or "").split()), bool(ok),
                  " ".join(str(saw or "").split()), " ".join(str(why_not or "").split()))
    if (scope := sight_conversation_scope()) is not None:
        with _LOCK:
            _LOOKS.append((scope, look))
            del _LOOKS[:-_MAX_LOOKS]
    return look


def looks_this_sitting(now: float | None = None) -> list[Looked]:
    """Her looks of the sitting going on now, the oldest first."""
    scope = sight_conversation_scope()
    if scope is None:
        return []
    at = time.time() if now is None else now
    with _LOCK:
        held = [look for owner, look in _LOOKS if owner == scope and look.at <= at]
    held.sort(key=lambda look: look.at)
    # A sitting ends after a quiet that long since the last look as well (core/conversation/sitting.py).
    return _of_this_sitting([*held, Looked("", at, "", False)], at)[:-1] if held else []
