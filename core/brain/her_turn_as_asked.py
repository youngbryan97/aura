"""Her turn as her model was asked it, kept so that a draft her checks refused is asked again exactly as it was.

Her stabilizer used to write a repair turn of its own: "You are Aura. This is a user-facing repair turn." with how
to sound and what not to say, put to her model in place of the turn. That is instruction on the path to her words
(F06; Bryan's rule, no prompt engineering, ever). LIVE 11 November 2026, on a typed follow-up, it ran a 30 s chain of
rewrites and its draft was withheld anyway. Asked again, her model gets the messages her gate dispatched for the
person's turn and nothing else; the checks that refused the first draft judge the second.

The chat route binds one holder per turn (`a_turn_is_asked`); her inference gate fills it once, at the dispatch of
the person's turn, so the dispatch of a turn asked again never overwrites it.

The checks her reply passes through also keep here what the record says that her draft contradicted, as readings
(`the_record_says`): a file that is not on disk, a sense with no reading, a number no channel produced. They used to
append that to her reply in her first person ("I cut a sentence there — I had written ...", "Correction on one thing I
just said: ..."), runtime text she never said; LIVE 12 November 2026 Bryan saw it as the leak it is. Asked again, her
model reads the record among the turn's readings, and what she says of it is hers.
"""
from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_HOLDER: ContextVar[dict[str, Any] | None] = ContextVar("aura_her_turn_as_asked", default=None)


@contextmanager
def a_turn_is_asked(conversation: str = "") -> Iterator[None]:
    """One person's turn in ``conversation``: what her model is asked for it can be kept."""
    token = _HOLDER.set({"conversation": str(conversation or "")} if conversation else {})
    try:
        yield
    finally:
        _HOLDER.reset(token)


def keep(*, prompt: Any, messages: Any, system_prompt: Any, max_tokens: Any) -> None:
    """The person's turn as her gate dispatched it. Only the first dispatch of a turn is kept."""
    holder = _HOLDER.get()
    if holder is None or "messages" in holder or not isinstance(messages, list) or not messages:
        return
    holder.update(prompt=str(prompt or ""), messages=copy.deepcopy(messages),
                  system_prompt=str(system_prompt or ""), max_tokens=max_tokens)


def as_asked() -> dict[str, Any] | None:
    """The person's turn as her model was asked it, or None when none was kept. With anything the record said since,
    as a reading at the head of the person's message."""
    holder = _HOLDER.get()
    if not holder or "messages" not in holder:
        return None
    messages = copy.deepcopy(holder["messages"])
    record = holder.get("record") or []
    if record:
        reading = _reading(record)
        for message in reversed(messages):
            if isinstance(message, dict) and str(message.get("role") or "").lower() == "user":
                message["content"] = reading + str(message.get("content") or "")
                break
    return {key: value for key, value in holder.items() if key not in ("record", "conversation", "ended")} | {"messages": messages}


def _its_ending(text: Any) -> str:
    """The letters and digits a text ends on, which survive a change of its spacing, marks or notation."""
    return "".join(mark for mark in str(text or "") if mark.isalnum())[-12:].casefold()


def her_draft_ended(stop_reason: Any, draft: Any) -> None:
    """How a generation of this turn stopped, as her worker recorded it, kept by the text it ended on.

    Every generation of the turn is kept, and none is asked whether it was the reply. LIVE 21 December 2026 the gate
    kept only those it took for a reply, and desktop chat reaches it marked as her own reasoning, so nothing was kept on
    any typed turn: "\\boxed{2500}" and a letter's closing "Regards" were cut from replies she had finished. Which
    generation the reply came from is settled by where the reply ends."""
    holder = _HOLDER.get()
    ending = _its_ending(draft)
    if holder is not None and ending:
        holder.setdefault("ended", {})[ending] = str(stop_reason or "").strip().lower()


def she_ended_it_there(reply: Any) -> bool:
    """Whether her model ended this turn itself and the reply still stops where it did.

    A reply she ended is whole however it reads. "The answer is: (A)", "\\boxed{81}" and a plan's last step carry no
    full stop, and taken for sentences cut short they lost exactly that. False where nothing was recorded, where the
    runtime stopped her, and where something since has taken the ending off.
    """
    holder = _HOLDER.get()
    from core.conversation.how_a_reply_ended import her_model_ended_it

    return her_model_ended_it(((holder or {}).get("ended") or {}).get(_its_ending(reply)))


def the_record_says(fact: str) -> None:
    """A fact the runtime holds that her draft contradicted, for her turn asked again. Written as a reading."""
    holder = _HOLDER.get()
    fact = " ".join(str(fact or "").split())
    if holder is None or not fact:
        return
    record = holder.setdefault("record", [])
    if fact not in record:
        record.append(fact)


def what_the_record_says() -> list[str]:
    """What the record said against her draft on this turn, so far."""
    holder = _HOLDER.get()
    return list(holder.get("record") or []) if holder else []


def clear_the_record() -> None:
    """A new draft is checked from nothing."""
    holder = _HOLDER.get()
    if holder is not None:
        holder.pop("record", None)


#: What the record said against her last reply, per conversation, until her next turn there reads it.
_CARRIED: dict[str, list[str]] = {}
#: Conversations whose record is held at once; the oldest is let go past this. A person has a handful of chats open.
_CARRIED_CONVERSATIONS = 64


def _reading(facts: list[str]) -> str:
    return "[WHAT THE RECORD SAYS]\n" + "\n".join(f"- {fact}" for fact in facts) + "\n[END WHAT THE RECORD SAYS]\n\n"


def carry_the_record_to_the_next_turn() -> None:
    """What the record said against her reply on this turn, held for her next turn in the same conversation.

    Her reply is served with what the record refuted taken out; asking her again at once cost a whole generation
    (LIVE 13 November 2026, a 131 s turn; Bryan: checks should not slow the process). Her next turn reads the fact
    among its readings, and whether and how she speaks to it is hers."""
    holder = _HOLDER.get()
    conversation = str((holder or {}).get("conversation") or "")
    facts = what_the_record_says()
    clear_the_record()
    if not conversation or not facts:
        return
    kept = _CARRIED.setdefault(conversation, [])
    kept.extend(fact for fact in facts if fact not in kept)
    while len(_CARRIED) > _CARRIED_CONVERSATIONS:
        _CARRIED.pop(next(iter(_CARRIED)))


def with_what_the_record_said(messages: Any) -> Any:
    """This turn's messages with what the record said against her last reply in this conversation, as a reading at the
    head of the person's message. Given once."""
    holder = _HOLDER.get()
    conversation = str((holder or {}).get("conversation") or "")
    if not conversation or not isinstance(messages, list) or conversation not in _CARRIED:
        return messages
    facts = _CARRIED.pop(conversation)
    given = copy.deepcopy(messages)
    for message in reversed(given):
        if isinstance(message, dict) and str(message.get("role") or "").lower() == "user":
            message["content"] = _reading(facts) + str(message.get("content") or "")
            return given
    return messages
