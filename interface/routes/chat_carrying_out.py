"""A turn that asks for something to be brought about: the request opened or found, the work begun, and what it comes to
told in the conversation when it is known.

Her reply to the turn is hers. What reaches her is her own call and what it came back with, in the form her template
gives a call of hers (core/conversation/surface_disposition.py): that the work has begun, or how it stands, from the
request itself. A turn she has begun work for offers no second way to do the same work.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.what_this_turn_asks import Asked, held_for, held_with_requests, hold, this_turn
from core.understanding.effects import BY_NAME
from core.understanding.examples import Turn
from core.understanding.her_model_between_turns import ORIGIN, nobody_waiting
from core.understanding.requests_of_her import ASKED, SET_ASIDE, Ask, Request, get_requests_of_her, line_of
from core.understanding.what_is_meant import Meant
from core.understanding.what_she_says_she_does import HERS
from core.understanding.workbench import get_workbench
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS

logger = logging.getLogger("Aura.Chat")

__all__ = ["ORIGIN", "ask_them", "her_question_is_asked", "her_word_is_kept", "her_word_on_the_request", "said_to_work", "take_up_what_is_asked", "tell_what_it_came_to", "the_message"]

#: The least time her words on what a request came to may take to form.
LEAST_S = 60.0
#: What an ask of hers is about where it is an offer.
OFFERED = "offered"


def _recorded(said: str, returned: dict[str, Any], *, ok: bool = True, request: Request | None = None) -> None:
    """Her call, and what it came back with, where her turn reads its calls; with ``request``, each part of it that is not
    so yet, so that what she says of the work is held to it. LIVE 28 November 2026 she told somebody the one thing broken in
    a program of hers was "fixed and verified", and its record had that part not done in every try."""
    from core.conversation.surface_disposition import record_tool_receipt
    from core.conversation.turn_evidence_custody import record_turn_grounding

    text = json.dumps(returned, ensure_ascii=False)
    # What this turn did is what it records, and that is seen where it is done: the work begun is under way, the question is
    # held, the account is read from the ledger. What the work comes to is its own, told when it ends. Recorded as only
    # asserted, every turn that began a work ended "requested_effect_observed_but_unconfirmed", a fault (LIVE 28 November 2026).
    not_so = [part.what for part in request.parts if part.stands != "met"] if request is not None else []
    record_tool_receipt(ORIGIN, ok=ok, effect_observed=ok, verification="taken_up_as_work" if ok else "", evidence=text[:1000],
                        observed_content=text, as_made={"arguments": {"request": said}, "returned": text}, not_so=not_so)
    record_turn_grounding(text)


async def _the_words_before(session_id: str, said: str) -> list[str]:
    from interface.routes import chat_memory_state

    recent = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message=said, session_id=session_id, limit=1, allow_cross_session=False)
    return [str(exchange.get("user") or "") for exchange in recent]


async def _the_turns_before(session_id: str, said: str) -> list[Turn]:
    """What was said in this conversation before this turn, as far back as a turn of hers sees, the latest last."""
    from core.conversation.delivered_history import VISIBLE_CONVERSATION_EXCHANGES
    from interface.routes import chat_memory_state

    recent = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message=said, session_id=session_id, limit=VISIBLE_CONVERSATION_EXCHANGES, allow_cross_session=False)
    return [Turn(role, words) for exchange in recent for role, key in (("user", "user"), ("assistant", "aura"))
            if (words := str(exchange.get(key) or "").strip())]


async def take_up_what_is_asked(said: str, *, session_id: str, attachments: Sequence[str] = (), typed: str = "") -> bool:
    """Take up what this turn was read as asking for; whether her turn is now about work of hers. ``typed`` is what was typed
    of it (``typed_by_them``)."""
    asked = this_turn()
    if asked is None:
        return False
    try:
        return await _take_up(asked, said, session_id=session_id, attachments=[str(a) for a in attachments], his=_his(typed))
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("carrying_out", exc, severity="warning", action="what this turn asked for was not begun")
        return False


def _his(typed: str) -> bool:
    """Whether what was typed of this turn is the owner's. With nothing typed, and all of it pasted or quoted, it is
    somebody else's to ask."""
    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking

    return bool(typed.strip()) and the_owner_is_speaking()


async def _take_up(asked: Asked, said: str, *, session_id: str, attachments: list[str], his: bool) -> bool:
    from core.understanding import carrying_out
    from core.understanding.taking_up import settle
    from core.understanding.what_is_meant import what_it_goes_on_from

    ledger = get_requests_of_her()
    before = await _the_words_before(session_id, said)
    ledger.gave(session_id, said, attachments)
    settled = settle(asked, ledger, conversation=session_id, before=before)
    asked = settled.asked
    hold(asked)
    _offers_wait(ledger.of(session_id), taken=settled.request)
    waiting = next((r for r in reversed(ledger.of(session_id)) if (ask := r.waits_on()) is not None and ask.about != OFFERED), None)
    # What a turn does for itself is carried out as work only where its own words do not say what is wanted.
    meant, by_the_turn = None, settled.request is None and asked.effect in carrying_out.BY_THE_TURN
    if by_the_turn:
        meant = await asyncio.to_thread(what_it_goes_on_from, said, await _the_turns_before(session_id, said))
    if asked.decision == "ask_first" and asked.effect in carrying_out.carriers() and waiting is None and (meant is not None or not by_the_turn):
        # Not sure it was asked for: asked, and held open, so that a yes begins it.
        request = settled.request if settled.request is not None and settled.request.stands == ASKED else ledger.asked(
            said, effect=asked.effect, conversation=session_id, materials=attachments or ledger.given(session_id, with_words=before))
        request.stands = ASKED
        _means(request, meant, his=his)
        ask = request.ask(f"Should I go ahead with that: {_short(request.what)}?", about="wanted")
        hold(dataclasses.replace(asked, request_id=request.id))
        await ledger.keep()
        _recorded(said, {"begun": False, "held_open_until_they_answer": ask.words, "could_be_asked_for": BY_NAME[asked.effect].met,
                         "sure_it_was_asked_for": round(asked.asking, 2)})
        return True
    if waiting is not None:
        _answered(waiting, asked, said)
    if not asked.acts:
        return False
    if settled.what == "how_it_stands" and settled.request is not None:
        hold(dataclasses.replace(asked, request_id=settled.request.id))
        _recorded(said, {"how_it_stands": settled.request.account(), **_as_it_goes(settled.request)}, request=settled.request)
        return True
    if asked.effect not in carrying_out.carriers() or (by_the_turn and meant is None):
        return False
    request = settled.request
    # What they gave with it; for a document, the one last given, and for the rest, what came with the turn before.
    materials = attachments or ledger.given(session_id, with_words=None if asked.effect == "document_read" else before)
    if asked.effect == "document_read" and request is None and not await _is_long(materials, said):
        return False  # it is whole in the turn already, or there is none: the turn answers
    if request is None:
        request = ledger.asked(said, effect=asked.effect, conversation=session_id, materials=materials)
        _means(request, meant, his=his)
    else:
        _given_more(request, said, materials)
        if asked.effect == "program_changed":
            request.effect = "program_changed"
    hold(dataclasses.replace(asked, request_id=request.id))
    await ledger.keep()
    if carrying_out.is_under_way(request):
        work = get_workbench().get(request.id)
        if work is not None and asked.effect != "status":
            work.say(said)
        _recorded(said, {"under_way": request.account(), "given_more": said, **_as_it_goes(request)}, request=request)
        return True
    from core.skills.screen_pursuit import _tell

    begun = carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them)
    if begun:  # before its work has run at all: it runs once this turn next waits on anything
        carrying_out.a_reply_comes(request.id)
    _recorded(said, {"status": "started" if begun else "not_started", "working_on": _what_is_met(request),
                     "for": request.what, "where": "in the background, after this reply",
                     "when_done": "what it came to is said here, in the conversation",
                     **({"how_it_stood": request.account()} if request.tries else {})}, ok=begun, request=request)
    logger.info("Request %s (%s) %s.", request.id, request.effect, "begun" if begun else "not begun")
    return True


def _what_is_met(request: Request) -> str:
    """What is so once a request is met: of its kind, or of it where what she offered is of no kind of its own."""
    return BY_NAME[request.effect].met if request.effect in BY_NAME else request.what


def _means(request: Request, meant: Meant | None, *, his: bool) -> None:
    """What a request just opened goes on from, where its own words do not say what is wanted, and whose it is."""
    from core.understanding.requests_of_her import Step

    request.his = his
    if meant is not None:
        request.steps = [Step(act, [at - 1] if at else []) for at, act in enumerate(meant.acts)]
        request.theirs = list(meant.theirs)


def _offers_wait(requests: Sequence[Request], *, taken: Request | None) -> None:
    """A turn after each offer of hers that still waits for a yes. One this turn takes up has its yes. One that has waited
    through all she can see of the conversation is set aside, since what it was offered for is no longer there to be
    said yes to."""
    from core.conversation.delivered_history import VISIBLE_CONVERSATION_EXCHANGES

    for request in requests:
        ask = request.waits_on()
        if request.stands != ASKED or ask is None or ask.about != OFFERED:
            continue
        request.waited += 1
        if request is not taken and request.waited > VISIBLE_CONVERSATION_EXCHANGES:
            ask.answer, request.stands = "it was not taken up", SET_ASIDE


def _short(words: str, most: int = 160) -> str:
    words = " ".join(str(words).split()).rstrip(".!?")
    return words if len(words) <= most else words[:most].rsplit(" ", 1)[0] + "..."


def _answered(request: Request, asked: Asked, said: str) -> None:
    """The turn after she asked something of a request: what they said of it is its answer, and talk of something else is not."""
    ask = request.waits_on()
    if ask is None:
        return
    if asked.acts or asked.decision == "ask_first":
        ask.answer = said
    elif ask.about == "wanted" and request.stands == ASKED:
        # Told of something else, or no: it was not asked for.
        ask.answer, request.stands = said, SET_ASIDE


def her_question_is_asked(reply: str, said: str, *, session_id: str) -> None:
    """After a reply is given: where she was to ask first, the question, sent after it where the reply does not ask one."""
    from core.utils.task_tracker import get_task_tracker

    asked = this_turn()
    request = get_requests_of_her().get(asked.request_id) if asked is not None and asked.request_id else None
    ask = request.waits_on() if request is not None else None
    if request is None or ask is None or ask.about != "wanted" or request.stands != ASKED:
        return
    question = _the_question_in(reply)
    if question:
        ask.words = question
        return
    get_task_tracker().create_task(ask_them(request, ask), name=f"request.asks.{request.id}")


def _the_question_in(reply: str) -> str:
    """The last question a reply asks, or none."""
    import re

    found = re.findall(r"[^.!?\n]*\?", str(reply or ""))
    return " ".join(found[-1].split()) if found else ""


async def ask_them(request: Request, ask: Ask) -> None:
    """Ask them something of a request in the conversation, as a message of hers of its own: in her words where they ask it,
    and as it stands where they do not."""
    words = await _her_words(request, {"asking_them": ask.words, **({"going_on_until_they_say_with": ask.goes_with} if ask.goes_with else {})})
    if not _the_question_in(words):
        plain = ask.words if ask.words.rstrip().endswith("?") else f"{ask.words.rstrip('.')}?"
        words = plain + (f" Until you say, I'm going on with {ask.goes_with.rstrip('.')}." if ask.goes_with else "")
    ask.words = _the_question_in(words) or ask.words
    _shown(words, request)
    from core.conversation.said_unasked import she_said_unasked

    await she_said_unasked(words, origin=ORIGIN)
    await get_requests_of_her().keep()
    logger.info("She asked of request %s: %s", request.id, ask.words[:160])


def her_word_on_the_request(reply: str, said: str, *, session_id: str) -> str:
    """Her reply, kept on the request this turn began as what she told them of it, which its work holds to; and the work let
    go on. Every reply passes here (interface/routes/chat_delivery.py), whichever way it came. The request's id, or ""."""
    from core.understanding import carrying_out

    asked = this_turn()
    if asked is None or not asked.request_id:
        asked = _the_request_this_turn_began(said, session_id) or asked
    begun = get_requests_of_her().get(asked.request_id) if asked is not None and asked.request_id else None
    if begun is None:
        return ""
    if not begun.tries and not begun.told and str(reply or "").strip():
        # What she says of work as she begins it is said before the work is thought out, so the work holds to it.
        begun.told = str(reply).strip()[:1600]
        logger.info("What she told them of request %s is what its work holds to.", begun.id)
    carrying_out.the_reply_came(begun.id)
    return begun.id


def typed_by_them(body: Any) -> str:
    """The part of a message that was typed, with what was pasted or quoted in it left out. Where its surface does not say
    what was pasted, or names a part the message does not have, what is quoted is all that can be told from it."""
    message, pasted = str(body.message or ""), body.pasted or ()
    if any(not 0 <= start < end <= len(message) for start, end in pasted):
        pasted = ()
    typed = list(message)
    for start, end in pasted:
        typed[start:end] = " " * (end - start)
    return "\n".join(line for line in "".join(typed).splitlines() if not line.lstrip().startswith(">")).strip()


def _given_more(request: Request, said: str, materials: Sequence[str]) -> None:
    """More words for a request, and what came with them, which answer what she offered. Where they are somebody else's, it
    is no longer the owner's alone."""
    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking

    ask = request.waits_on()
    if ask is not None and ask.about == OFFERED:
        ask.answer = said
    request.added.append(said)
    request.his = request.his and the_owner_is_speaking()
    request.materials = list(dict.fromkeys([*request.materials, *materials]))


#: The most a call of a turn can have done where what her reply says she will do is still to do: it looked something up,
#: or worked something out. Until 30 November 2026 any call at all was taken for her having done it, and most turns in
#: which she says she will look into something have one.
LOOKED = "sandboxed_compute"


def _only_looked(receipts: Iterable[Mapping[str, Any]]) -> bool:
    """Whether no call of a turn can have done anything she says she will do, by what each did with what it was given.
    "I'll remind you" is said of a reminder she has just set. A call that cannot be told can have done anything."""
    from core.cognition.invoking_herself import what_a_use_does
    from core.skills.action_scope import within_scope

    return all(within_scope(what_a_use_does(str(receipt.get("tool") or ""), (receipt.get("as_made") or {}).get("arguments")), LOOKED)
               for receipt in receipts)


def her_word_is_kept(reply: str, said: str, *, session_id: str, typed: str = "") -> None:
    """After a reply is given: what it says she is doing is begun, where nothing she did this turn can be that. Off the
    turn, so no reply waits for it. ``typed`` is what was typed of the turn's words: with nothing typed, and all of it pasted
    or quoted, it is somebody else's to ask."""
    from core.conversation.surface_disposition import turn_tool_receipts
    from core.utils.task_tracker import get_task_tracker

    # What the turn was read as asking for, and the request it began: held for the turn, and by its words where the turn's
    # own hold did not come this far. LIVE 28 November 2026 she said she would build a web app to open in a browser, nothing
    # she said reached the work, and it was designed as a command-line tool.
    if her_word_on_the_request(reply, said, session_id=session_id):
        return
    asked = this_turn()
    if not str(reply or "").strip() or asked is None:
        return
    if asked.request_id or not _only_looked(turn_tool_receipts()):
        return
    # Whose words they are is known while the turn is going.
    his = _his(typed)
    get_task_tracker().create_task(_keep_her_word(reply, said, asked, session_id=session_id, his=his), name="her_word_is_kept")


def _the_request_this_turn_began(said: str, session_id: str) -> Asked | None:
    """The reading of this turn that began a request, where the turn's own hold of it is not where her reply is given: by the
    turn's words, or as the request of this conversation begun lately that has neither been tried nor told anything."""
    ledger, line = get_requests_of_her(), line_of(session_id)

    def unbegun(one: Asked | None) -> bool:
        request = ledger.get(one.request_id) if one is not None and one.request_id else None
        # One held open until they say whether they want it is not begun: what she says meanwhile is not her word on it.
        return request is not None and request.conversation == line and request.stands != ASKED and not request.tries and not request.told

    by_words = held_for(said)
    found = next((one for one in (by_words, *held_with_requests()) if unbegun(one)), None)
    if found is not None:  # most turns begin nothing, and are not told of
        logger.info("This turn's request in %s, found %s: %s.", session_id, "by its words" if found is by_words else "among those begun lately", found.request_id)
    return found


async def _keep_her_word(reply: str, said: str, asked: Asked, *, session_id: str, his: bool = False) -> None:
    """Begin what her reply undertakes, as the likeliest thing this turn could have asked for that she can carry out.
    ``his`` is whether it is the owner she undertakes it for."""
    from core.understanding import carrying_out
    from core.understanding.what_she_says_she_does import (
        OFFERS,
        UNDERTAKES,
        get_what_she_says_she_does,
        get_what_she_undertakes,
    )
    from interface.routes.chat_what_is_asked import her_client

    try:
        await nobody_waiting()
        says = await get_what_she_says_she_does().read(reply, said, client=her_client())
        likeliest = max(says, key=lambda kind: says[kind]) if says else ""
        if likeliest == OFFERS:
            await _keep_her_offer(reply, said, session_id=session_id, his=his)
        if likeliest != UNDERTAKES:
            return
        # What she is doing is in what she said of it; where that is not read, in what they asked.
        hers = await get_what_she_undertakes().read(reply, said, client=her_client())
        kinds = hers if hers is not None else {kind: p for kind, p in asked.by_effect.items() if kind != "talk"}
        kind = max(kinds, key=lambda name: kinds[name], default="")
        sure = says[UNDERTAKES] * (kinds[kind] / (sum(kinds.values()) or 1.0)) if kind else 0.0
        # Begun where failing to keep her word would cost more than doing what she did not mean she was doing.
        likelier = sure > (1.0 - sure) * (BY_NAME[kind].unasked if kind in BY_NAME else 1.0)
        if kind not in carrying_out.carriers() or not likelier:
            logger.info("Her reply undertakes something (%.2f) that is not hers to begin from here (%s).", says[UNDERTAKES], kind)
            return
        ledger = get_requests_of_her()
        if kind == "document_read" and not ledger.given(session_id):
            return
        if kind == "program_changed" and not any(request.made.get("page") for request in ledger.of(session_id)):
            kind = "program"  # there is none of hers here to change
        request = ledger.asked(said, effect=kind, conversation=session_id,
                               materials=ledger.given(session_id, with_words=None if kind == "document_read" else [said]))
        # What she said she would do is what the work is.
        request.told = str(reply).strip()[:1600]
        request.his = his
        await ledger.keep()
        from core.skills.screen_pursuit import _tell

        begun = carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them)
        logger.info("Her reply said she was doing it (%.2f), so request %s (%s) is %s.", says[UNDERTAKES], request.id, kind,
                    "begun" if begun else "not begun")
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("carrying_out", exc, severity="warning", action="what a reply undertook was not begun")


async def _keep_her_offer(reply: str, said: str, *, session_id: str, his: bool) -> None:
    """Hold what her reply offers, as a request that waits for their yes, so that a yes is to it. LIVE 30 November 2026 an
    offer of hers was held nowhere, and a turn read at 0.26 as going on with something took up a program she had left
    unfinished in another. It takes the place of one that was waiting: their yes is to the last thing she offered."""
    from core.understanding import carrying_out
    from core.understanding.requests_of_her import Step
    from core.understanding.steps_of_a_promise import what_she_offers
    from core.understanding.what_she_says_she_does import get_what_she_undertakes
    from interface.routes.chat_what_is_asked import her_client

    offered = await asyncio.to_thread(what_she_offers, reply)
    kinds = await get_what_she_undertakes().read(reply, said, client=her_client()) if offered else None
    kind = max(kinds, key=lambda name: kinds[name]) if kinds else ""
    ledger = get_requests_of_her()
    # Offered to be done in words, as telling them something is, it is not work, and a program of hers is changed only
    # where there is one here.
    if kind not in carrying_out.carriers() or kind == "document_read" and not ledger.given(session_id) \
            or kind == "program_changed" and not any(request.made.get("page") for request in ledger.of(session_id)):
        return
    for before in ledger.of(session_id):
        ask = before.waits_on()
        if before.stands == ASKED and ask is not None and ask.about == OFFERED:
            ask.answer, before.stands = "something else was offered after it", SET_ASIDE
    request = ledger.asked(said, effect=kind, conversation=session_id,
                           materials=ledger.given(session_id, with_words=None if kind == "document_read" else [said]))
    request.stands, request.told, request.his = ASKED, str(reply).strip()[:1600], his
    # What carries out the rest works out its own steps.
    if carrying_out.carriers()[kind] is carrying_out.carriers()[HERS]:
        request.steps = [Step(act, [at - 1] if at else []) for at, act in enumerate(offered)]
    request.ask(_the_question_in(reply) or f"Should I {offered[-1][:1].lower()}{offered[-1][1:]}?", about=OFFERED)
    await ledger.keep()
    logger.info("Her reply offered something, held as request %s (%s) until they say.", request.id, kind)


async def _is_long(materials: Sequence[str], said: str) -> bool:
    """Whether what was given is more than the turn itself can hold whole (interface/routes/chat_preflight.py)."""
    from core.conversation.attachments import kept
    from core.conversation.chat_preflight import MAX_COMPOSED_PREFLIGHT_CHARS

    held = [item for item in await asyncio.gather(*(asyncio.to_thread(kept, m) for m in materials)) if item]
    return sum(len(text) for _note, text in held) > MAX_COMPOSED_PREFLIGHT_CHARS - len(said) - 4096


def _as_it_goes(request: Request) -> dict[str, Any]:
    """What she is doing on a request now, and the last of what happened in it, as facts for her to speak of."""
    work = get_workbench().get(request.id)
    if work is None or work.state not in {"going", "held"}:
        return {}
    seen = work.seen()
    last = [row for row in seen["happened"] if row["what"] in {"step", "says", "tried", "trouble"}][-5:]
    told = [row.get("title") or row.get("words") or row.get("why") or "" for row in last]
    for row in reversed(last):
        if row["what"] == "tried":
            told.append("failing now: " + "; ".join(r["name"] for r in row["results"] if not r["ok"])[:400])
            break
    return {"doing_now": seen["now"].get("what") or "", "waiting": seen["stalled"], "lately": [t for t in told if t]}


async def said_to_work(work_id: str, words: str) -> str:
    """Something said to a work: heard by it where it is going, and the request taken up again with it where it is not."""
    from core.skills.screen_pursuit import _tell
    from core.understanding import carrying_out

    ledger, work = get_requests_of_her(), get_workbench().get(work_id)
    request = ledger.get(work_id)
    if request is None:
        if work is None or work.state not in {"going", "held"}:
            return "no such request"
        work.say(words)
        return "heard"
    if request.removed_at:
        return "no such request"
    request.added.append(words)
    await ledger.keep()
    if request.removed_at:
        return "no such request"
    if work is not None and carrying_out.is_under_way(request):
        work.say(words)
        return "heard"
    if request.effect == "program" and request.made.get("page") and not request.experiment:
        request.effect = "program_changed"
    bench = get_workbench().begin(request.id, request.said, request.effect)
    bench.happened("said", words=words)
    return "taken up again" if carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them) else "not begun"


async def gone_on_with(work_id: str) -> str:
    """A request whose program does not hold all its checks yet, taken up again as it was, with no words added: what is made
    is mended, and nothing new is asked of it. Words said to a work are taken as more of what was asked, and became rules of
    the program; LIVE 28 November 2026 "could you finish it, so that everything in it works" was a rule of two programs, and
    the check written for it failed in both."""
    from core.skills.screen_pursuit import _tell
    from core.understanding import carrying_out

    ledger = get_requests_of_her()
    request = ledger.get(work_id)
    if request is None or request.removed_at:
        return "no such request"
    if carrying_out.is_under_way(request):
        return "under way"
    bench = get_workbench().begin(request.id, request.said, request.effect)
    bench.happened("said", words="Go on with it, until every check of it holds.")
    return "taken up again" if carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them) else "not begun"


async def tell_what_it_came_to(request: Request) -> None:
    """Say in the conversation what a request came to: her words on the facts of it, and what was found or made."""
    words = await _her_words(request)
    message = the_message(request, words)
    _shown(message, request)
    from core.conversation.said_unasked import she_said_unasked

    await she_said_unasked(message, origin=ORIGIN)


def the_message(request: Request, words: str) -> str:
    """Her words where they hold to the facts, the facts where they do not; and what was asked for, whole."""
    account = request.account()
    body = words if words and _holds_to(words, account, request) else "\n".join(account)
    deliverable = str(request.made.get("told") or "").strip()
    return f"{body}\n\n{deliverable}" if deliverable else body


def _holds_to(words: str, account: list[str], request: Request) -> bool:
    """Whether her words name no place or page that is not among what was made, found or done."""
    import re

    known = "\n".join([*account, str(request.made), request.whole])
    named = re.findall(r"https?://[^\s)\]>\"']+|(?:~|/Users|/Applications)/[^\s)\]>\"'`]+", words)
    strange = [name for name in named if name.rstrip(".,;:!?") not in known]
    if strange:
        logger.info("Her words on request %s name what was neither made nor found: %s", request.id, strange[:3])
    return not strange


async def _her_words(request: Request, beside: dict[str, Any] | None = None) -> str:
    from core.brain.her_unprompted_turn import (
        her_conversation_now_with,
        on_her_cortex,
        what_she_finished,
    )

    facts = json.dumps(beside if beside is not None else {"what_it_came_to": request.account(), **({"found": request.made["told"]} if request.made.get("told") else {})},
                       ensure_ascii=False)
    try:
        await nobody_waiting()
        messages = her_conversation_now_with("", facts, looked_with=(ORIGIN, {"request": request.said}))
        return what_she_finished(await on_her_cortex(messages, origin=ORIGIN, least_s=LEAST_S))
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError, TimeoutError) as exc:
        record_degradation(ORIGIN, exc, severity="info", action="what a request came to was told as its facts")
        return ""


def _shown(message: str, request: Request) -> None:
    """Put the message in the conversation window."""
    from core.runtime.service_access import resolve_orchestrator

    orchestrator = resolve_orchestrator()
    publish = getattr(orchestrator, "_publish_telemetry", None) if orchestrator else None
    if publish is None:
        logger.warning("What request %s came to could not be shown: no window to show it in.", request.id)
        return
    publish({"type": "aura_message", "message": message,
             "metadata": {"work_asked_for": request.id, "stands": request.stands}})
