"""What the turn being answered was read to ask for, where every door that could act on it can see it.

About thirty places used to decide for themselves whether a sentence asked for something, from the words in it, and each
acted when it thought so. The reading of a turn is taken once (core/understanding) and held here, below everything that
acts. A door that asks about this turn's words is told what was read; a door that asks about other words, or in a turn
nothing was read for, is told nothing and does what it did before.

The turn keeps its reading through awaited work. A worker in another process receives that reading in its job.
Equal words elsewhere do not identify the same request or grant the same authority.
"""
from __future__ import annotations

import contextvars
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

__all__ = ["Asked", "a_text_was_asked_for", "asked_by", "begin_request_reading", "carried", "clear", "hold", "hold_what_is_due", "hold_not_theirs", "in_request_reading",
           "is_done_and_not_said", "licensed", "not_read", "not_theirs", "take", "the_reply_is_the_work", "this_turn", "was_not_read",
           "words_of_this_turn"]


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
    resume_interrupted_work: bool = False
    #: Something is asked for, and it is her reply that brings it about: a text, a figure, an answer. Nothing else will.
    left_to_the_reply: bool = False

    @property
    def acts(self) -> bool:
        return self.decision == "act"


_THIS_TURN: contextvars.ContextVar[Asked | None] = contextvars.ContextVar("aura_what_this_turn_asks", default=None)
#: The words of this turn where it was to be read for what it asks and was not: in time, or at all.
_UNREAD: contextvars.ContextVar[str] = contextvars.ContextVar("aura_this_turn_unread", default="")
#: The sentences of this turn that ask her for an act, where none of its words were the speaker's own.
_NOT_THEIRS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("aura_this_turn_not_theirs", default=())


#: The words of this turn where they state what the reply has to be, though they ask for no act.
_DUE: contextvars.ContextVar[str] = contextvars.ContextVar("aura_this_turn_states_what_is_due", default="")


#: In a worker, the words of the job it was given where they ask for a text that is not about her.
_FOR_A_TEXT: contextvars.ContextVar[str] = contextvars.ContextVar("aura_a_text_is_asked_for", default="")


@dataclass(slots=True)
class _TurnReading:
    asked: Asked | None = None
    unread: str = ""
    closed: bool = False
    not_theirs: tuple[str, ...] = ()
    due: str = ""


_READING: contextvars.ContextVar[_TurnReading | None] = contextvars.ContextVar("aura_turn_reading", default=None)


def begin_request_reading() -> Callable[[], None]:
    """Open a reading frame and return its owning execution's close operation."""
    frame = _TurnReading()
    token = _READING.set(frame)

    def close() -> None:
        frame.closed = True
        frame.asked, frame.unread, frame.not_theirs, frame.due = None, "", (), ""
        _READING.reset(token)

    return close


@contextmanager
def in_request_reading() -> Iterator[None]:
    """Share updates with the tasks of this turn until its owner closes it."""
    close = begin_request_reading()
    try:
        yield
    finally:
        close()


def _words(text: Any) -> str:
    return " ".join(str(text or "").split())


def hold(asked: Asked) -> None:
    """Hold this reading in the current turn or in the receiving worker job."""
    frame = _READING.get()
    if frame is None:
        _THIS_TURN.set(asked)
        _UNREAD.set("")
        _NOT_THEIRS.set(())
    elif not frame.closed:
        frame.asked, frame.unread, frame.not_theirs = asked, "", ()


def clear() -> None:
    """This turn was read for nothing: doors decide as they did before."""
    frame = _READING.get()
    if frame is None:
        _THIS_TURN.set(None)
        _UNREAD.set("")
        _NOT_THEIRS.set(())
        _DUE.set("")
    elif not frame.closed:
        frame.asked, frame.unread, frame.not_theirs, frame.due = None, "", (), ""


def not_read(said: Any) -> None:
    """This turn was to be read for what it asks and was not. No door that acts on the screen opens for it on the strength of
    its words alone. LIVE 28 November 2026, 19:15, Bryan's opinion of a film ("I think Hunger Games is overrated! Tatiana is
    making me re-watch it ...") was not read within its 12 s, and the words "re-watch" and "Hunger Games" sent it to her
    desktop: she began pressing keys on his screen."""
    frame = _READING.get()
    if frame is None:
        _THIS_TURN.set(None)
        _UNREAD.set(_words(said))
    elif not frame.closed:
        frame.asked, frame.unread = None, _words(said)


def hold_what_is_due(said: Any) -> None:
    """These words of this turn state what the reply has to be ("the note must be in lowercase"), whether or not they also
    ask for an act. It opens no door: it only says that there is something to work out before the reply is written."""
    frame = _READING.get()
    if frame is None:
        _DUE.set(_words(said))
    elif not frame.closed:
        frame.due = _words(said)


def hold_not_theirs(sentences: Iterable[str]) -> None:
    """The sentences of this turn that ask her for an act, where none of its words were the speaker's own: all pasted or
    quoted. No door acts on them, and ``this_turn`` stays as it was. They are kept so the runtime can say what it did not
    take up, and why."""
    held = tuple(" ".join(str(sentence).split()) for sentence in sentences if str(sentence).strip())
    frame = _READING.get()
    if frame is None:
        _NOT_THEIRS.set(held)
    elif not frame.closed:
        frame.not_theirs = held


def not_theirs() -> tuple[str, ...]:
    """The sentences of this turn that ask her for an act where none of its words were the speaker's own; () where they
    were, or none asks."""
    frame = _READING.get()
    return _NOT_THEIRS.get() if frame is None else () if frame.closed else frame.not_theirs


def _unread_words() -> str:
    frame = _READING.get()
    return _UNREAD.get() if frame is None else "" if frame.closed else frame.unread


def was_not_read(text: Any) -> bool:
    """Whether these words are, or hold, a turn that was to be read for what it asks and was not."""
    unread = _unread_words()
    key = _words(text)
    return bool(unread and key) and (key == unread or unread in key or (len(key.split()) >= 4 and key in unread))


def this_turn() -> Asked | None:
    frame = _READING.get()
    return _THIS_TURN.get() if frame is None else None if frame.closed else frame.asked


def words_of_this_turn() -> str:
    """The words of the turn being answered, read for what they ask or not; "" outside a turn."""
    current = this_turn()
    return current.said if current is not None else _unread_words()


def a_text_was_asked_for(text: Any) -> bool:
    """In a worker, whether it was told that these words ask for a text that is not about her."""
    held, key = _FOR_A_TEXT.get(), _words(text)
    return bool(held and key) and held in key


def asked_by(text: Any) -> Asked | None:
    """What was read of these words, where they are a turn's own words or a part of them."""
    key = _words(text)
    if not key:
        return None
    current = this_turn()
    if current is not None:
        said = _words(current.said)
        # A part of what was said is what was said, and so is a composed prompt that holds it. A turn of a word or two
        # is found by accident in anything, so it counts only at either end.
        if key in said or key.startswith(said + " ") or key.endswith(" " + said):
            return current
        if len(said.split()) >= 4 and said in key:
            return current
    return None


def the_reply_is_the_work(text: Any) -> bool:
    """Whether these words are a turn that asks for something only the reply to it will bring about, or states what the
    reply has to be, and that no work was opened for.

    What is asked for then has still to be worked out where the reply is written. On 300 requests asked on 23 and 24
    December 2026, 155 were taken for closed questions by the count of their clauses, so she wrote 147 of those without
    thinking first and 51 came out right. Of the 132 she did think about, 86 did.
    """
    asked = asked_by(text)
    if asked is not None and (asked.request_id or asked.acts and not asked.left_to_the_reply):
        return False
    frame = _READING.get()
    due = _DUE.get() if frame is None else "" if frame.closed else frame.due
    key = _words(text)
    stated = bool(due and key) and (due in key or len(key.split()) >= 4 and key in due)
    return stated or asked is not None and asked.left_to_the_reply


def carried(words: Any) -> dict[str, Any] | None:
    """Carry the reading only with the same visible request."""
    visible = _words(words)
    if visible and visible == _unread_words():
        return {"said": visible, "unread": True}
    asked = this_turn()
    if asked is None or not visible or visible != _words(asked.said):
        return None
    return {"said": asked.said[:4000], "effect": asked.effect, "decision": asked.decision, "request_id": asked.request_id}


def take(job: Any) -> None:
    """The reading a job carries, held while it is done; nothing held where it carries none."""
    clear()
    _FOR_A_TEXT.set(_words(job.get("a_text")) if isinstance(job, dict) else "")
    if isinstance(job, dict) and str(job.get("said") or "").strip():
        if job.get("unread") is True:
            not_read(job["said"])
            return
        hold(Asked(said=str(job["said"]), effect=str(job.get("effect") or ""), decision=str(job.get("decision") or ""),
                   request_id=str(job.get("request_id") or ""), at=time.time()))


def is_done_and_not_said(text: Any) -> bool:
    """Whether this exact request has been taken up by the Work ledger."""
    asked = this_turn()
    words = _words(text)
    return bool(asked is not None and asked.request_id and words and words == _words(asked.said))


def licensed(text: Any, *effects: str) -> bool | None:
    """Check the held reading. A failed reading withholds licenses for this request."""
    if was_not_read(text):
        return False
    asked = asked_by(text)
    if asked is None:
        return None
    return asked.acts and asked.effect in effects
