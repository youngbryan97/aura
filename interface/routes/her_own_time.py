"""Her own time, joined to what does each thing she could do with it, and seen.

What she chooses among and what came of it is core/agency/her_own_time.py and core/agency/what_she_does_next.py. Here each
thing is given what does it: the engine that carries out a request, her search, and her word in a conversation.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from core.runtime.errors import record_degradation
from core.runtime.wall_clock import monotonic_time
from interface.auth import _require_internal

logger = logging.getLogger("Aura.HerOwnTime")
router = APIRouter(tags=["her own time"])

__all__ = ["begin_what_she_does_unasked", "router", "somebody_spoke"]

#: What names what she says and does on her own time.
ORIGIN = "her_own_time"
#: What each goal of hers was read to ask for, this start.
_READ: dict[str, str] = {}
#: How long since somebody last spoke counts as half as near, in seconds: the length of a pause in a conversation.
HALF_AS_NEAR_S = 600.0
#: What she can look with when she says something on her own time, all of it only read: what she has made, her library, and
#: her own source. LIVE 28 November 2026, a program of hers on her mind and nothing to look with, she told Bryan she could
#: not read its files.
SHE_LOOKS_WITH = ("what_she_made", "look_up", "read_source", "find_in_source")
#: How long her request of her own work is waited for, before what it has come to so far is what it came to, in seconds;
#: and how long work of her own that is put down then is given to keep the best of it. Both are within what an act is
#: given (core/agency/her_own_time.py AN_ACT_S).
CARRIED_S, PUT_DOWN_S = 1700.0, 80.0


async def _while_under_way(request: Any, for_s: float) -> bool:
    """Wait for a request as long as that; whether it is over."""
    from core.understanding import carrying_out

    ends = monotonic_time() + for_s
    while carrying_out.is_under_way(request) and monotonic_time() < ends:
        await asyncio.sleep(min(2.0, for_s))
    return not carrying_out.is_under_way(request)


async def _carry_on(request: Any) -> None:
    """Go on with a request, until it has come to what it comes to. It is somebody's, so what is left of it when her time
    for it is over goes on."""
    from core.skills.screen_pursuit import _tell
    from core.understanding import carrying_out
    from interface.routes.chat_carrying_out import ask_them, tell_what_it_came_to

    if carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them):
        await _while_under_way(request, CARRIED_S)


async def _make_her_own(request: Any) -> None:
    """Make a thing she set out to make for herself, as anybody's is made, or do one. Nobody is told as it goes, and nobody
    is asked: what it came to is something she found, hers to tell or not.

    When her time for it is over it is put down, with the best of it kept, and whether she goes on with it is the next
    thing she chooses. Until 30 November 2026 it was only waited for no longer. It went on, and nothing else she could
    have chosen was done until it ended."""
    from core.agency.her_own_time import get_her_own_time
    from core.understanding import carrying_out

    def as_it_goes(line: str, **_how: Any) -> None:
        logger.info("Making her own: %s", " ".join(str(line).split())[:200])

    async def made(request: Any) -> None:
        get_her_own_time().finds(f"what she made for herself, {request.said[:90]}", "; ".join(request.account()[1:5]), str(request.made.get("page") or ""))

    if not carrying_out.begin(request, tell=as_it_goes, told=made):
        return
    if not await _while_under_way(request, CARRIED_S) and carrying_out.put_down(request):
        logger.info("Her time for %s is over, so it is put down for now.", request.id)
        if not await _while_under_way(request, PUT_DOWN_S):
            logger.warning("%s was put down %.0f s ago and is still under way.", request.id, PUT_DOWN_S)


async def _imagines(facts: str) -> Any:
    """Her model's reading of whether there is something she wants made now, thought first and then written in its shape;
    None where her model is away or wrote nothing."""
    from core.agency.what_she_could_do import WhatSheWouldMake

    got = await _thinks(facts, "Is there something you would like to make for yourself now: a program, a tool, a game, an experiment, "
                        "something to practise on? You need not make anything. Is there anything you made for yourself that you no "
                        "longer want kept?", WhatSheWouldMake)
    return got[1] if got else None


def _what_her_thinking_takes() -> int:
    """What her cortex's private channel has been measured to take, in tokens (core/brain/llm/thinking_reserve.py)."""
    from core.brain.llm.thinking_reserve import reserve_tokens
    from core.runtime.service_access import resolve_inference_gate

    client = getattr(resolve_inference_gate(default=None), "_mlx_client", None)
    return int(reserve_tokens(str(getattr(client, "model_path", "") or "")))


async def _thinks(facts: str, question: str, shape: Any) -> Any:
    """Her cortex asked a question from some facts: what she wrote as she thought it, and then that written in ``shape``,
    where one is given; None where her model is away. Two asks, as her model reads where a fault lies
    (core/self_modification/where_a_fault_lies.py): held to a shape from the start, her model wrote the shape and skipped
    the thinking."""
    from core.agency.her_objectives import SHAPES, WRITES
    from core.rebuilding.her_model import HerModelIsAwayError
    from core.understanding.her_model_between_turns import ask, write

    try:
        # Room to think first, as much as her thinking has been measured to take, and in the mode that opens her thinking
        # channel: what is written between turns is asked for fast, and fast keeps the channel shut whatever room it is
        # given. LIVE 27 November 2026, 23:09, asked whether there was something she wanted to bring about over days, her
        # cortex wrote three tokens; at 23:35, given the room alone, 571, with her thinking shut.
        words = await write(question, WRITES, given=facts, cognitive_mode="reflective",
                            private_channel_budget=_what_her_thinking_takes() or None)
        if shape is None or not words.strip():
            return words, None
        return words, await ask(f"What you wrote of it:\n\n{words}\n\nWrite that in this shape.", shape, SHAPES, given=facts)
    except HerModelIsAwayError as away:
        logger.info("Her model was not asked: %s", away)
        return None


async def _reflects(facts: dict[str, Any]) -> Any:
    """What she makes of something she did on her own time, thought first and then written as a Thought; None where her
    model is away or wrote nothing."""
    from core.agency.her_own_time import Thought

    got = await _thinks(json.dumps(facts, ensure_ascii=False), "This is something you did on your own time, with nobody asking, and what "
                        "came of it. What do you make of it?", Thought)
    return got[1] if got else None


async def _search(words: str) -> dict[str, Any]:
    """Her search, through her capability engine, where her will decides on it as on any act of hers."""
    from core.capability_engine import live_capability_engine

    engine = live_capability_engine()
    if engine is None:
        return {"ok": False, "error": "there is no capability engine to search through"}
    result = await engine.execute("web_search", {"query": words},
                                  context={"origin": "curiosity", "source": ORIGIN, "objective": f"find out about {words}", "autonomous": True})
    return result if isinstance(result, dict) else {"ok": False, "error": "no answer"}


async def _pages(words: str) -> list[Any]:
    """The pages her search finds for some words, each read when it is come to."""
    from core.agency.her_inquiries import Page, page_from_her_library
    from core.understanding.carriers.finding import page_at

    result = await _search(words)
    held = next((result[name] for name in ("citations", "results", "sources") if isinstance(result.get(name), list) and result[name]), [])
    found = list(dict.fromkeys(str(c.get("url") or "") for c in held if isinstance(c, dict) and c.get("url")))
    # What her search answered from her library has no address on the web: it is read from her library.
    kept = {int(c["doc_id"]): str(c.get("title") or "") for c in held if isinstance(c, dict) and not c.get("url")
            and c.get("provenance") == "local_corpus" and isinstance(c.get("doc_id"), int)}

    async def read(url: str) -> Page | None:
        says, _why = await page_at(url)
        return Page(url, says.title, says.text) if says is not None else None

    return [*(lambda url=url: read(url) for url in found),
            *(lambda doc_id=doc_id, title=title: page_from_her_library(doc_id, title) for doc_id, title in kept.items())]


async def _looks(inquiry: Any, seen: Any) -> Any:
    """One pass at something she is finding out, with her model between people's turns."""
    from core.agency.her_inquiries import NotNowError, look_into_one
    from core.rebuilding.her_model import HerModelIsAwayError
    from core.understanding.her_model_between_turns import ask

    try:
        return await look_into_one(inquiry, ask=ask, pages=_pages, seen=seen)
    except HerModelIsAwayError as away:
        raise NotNowError(f"her model is away, {away}") from away


async def _asks(goal: str) -> str:
    """What a goal of hers asks to be brought about, read as a person's words are; "" where her model is not there to read it."""
    from core.understanding.what_is_asked import get_what_is_asked
    from interface.routes.chat_what_is_asked import her_client

    client, reads = her_client(), get_what_is_asked()
    if client is None or not reads.ready(client):
        return ""
    if goal not in _READ:
        asked = await reads.read(goal, (), client=client)
        if asked is None:
            return ""
        _READ[goal] = asked.effect
        logger.info("Her goal asks for %s (%.2f): %s", asked.effect, asked.sure, goal[:120])
    return _READ[goal]


def _here() -> float:
    """How near somebody is to talking with her: one as they speak, half after a pause, and less as it goes on."""
    from core.runtime.background_policy import _last_user_interaction_time

    last = _last_user_interaction_time(None)
    return 0.0 if last <= 0.0 else 0.5 ** (max(0.0, time.time() - last) / HALF_AS_NEAR_S)


async def _tell(find: dict[str, Any]) -> bool:
    """Say something she found to whoever is here, in her words, where her Will says it may be said; whether it was said."""
    from core.brain.her_unprompted_turn import her_turn_with_her_tools
    from core.conversation.said_unasked import she_said_unasked
    from core.runtime.service_access import resolve_orchestrator
    from core.understanding.her_model_between_turns import nobody_waiting

    orchestrator = resolve_orchestrator()
    if orchestrator is None:
        return False
    if find.get("thought"):
        # What she makes of something she did is hers, and is said as hers: it was not found anywhere.
        reading = json.dumps({"what_you_think_of_it": find["what"], "what_you_did": find["about"]}, ensure_ascii=False)
        looked_with: tuple[str, dict[str, Any]] = ("her_own_time", {"looked_back_at": find["about"]})
    else:
        reading = json.dumps({"what_she_found": find["what"], "about": find["about"], "where": find.get("where") or ""}, ensure_ascii=False)
        looked_with = ("web_search", {"query": find["about"]})
    await nobody_waiting()
    # What she says on her own time is said with what she can look with: what she made, her library, her own source.
    words = await her_turn_with_her_tools("", reading, tools=SHE_LOOKS_WITH, origin=ORIGIN, least_s=60.0, looked_with=looked_with)
    if not words:
        return False
    decision = await orchestrator.emit_spontaneous_message(words, origin=ORIGIN, urgency=0.6)
    if not isinstance(decision, dict) or not decision.get("ok"):
        logger.info("What she found was not said: %s", (decision or {}).get("reason") if isinstance(decision, dict) else decision)
        return False
    await she_said_unasked(words, origin=ORIGIN)
    return True


async def _her_will_says(option: Any) -> bool:
    """Whether what she chose may be done, as every act she begins herself is asked."""
    from core.constitution import get_constitutional_core
    from core.runtime.service_access import resolve_orchestrator

    try:
        allowed, reason, _decision = await get_constitutional_core(resolve_orchestrator()).approve_initiative(str(option.what)[:240], source=ORIGIN, urgency=0.6)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(ORIGIN, exc, severity="warning", action="what she chose was not done, for it could not be asked whether it may be")
        return False
    if not allowed:
        logger.info("Not let: %s (%s)", str(option.what)[:120], reason)
    return bool(allowed)


def somebody_spoke() -> None:
    """Somebody spoke to her: what that says of what she told them is learned."""
    from core.agency.her_own_time import get_her_own_time

    try:
        get_her_own_time().somebody_spoke()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(ORIGIN, exc, severity="debug", action="what somebody's answer says of what she told them was not learned")


def begin_what_she_does_unasked() -> None:
    """Join her own time to what does each thing, and go on with what she was in the middle of for somebody when she was closed."""
    from core.agency.her_own_time import get_her_own_time
    from core.agency.what_she_could_do import begin_her_own_time
    from core.skills.screen_pursuit import _tell as tell_them
    from core.understanding.carrying_out import take_up_what_was_left
    from core.utils.task_tracker import get_task_tracker
    from interface.routes.chat_carrying_out import ask_them, tell_what_it_came_to
    from interface.routes.chat_what_is_asked import her_client

    from core.container import ServiceContainer

    hers = begin_her_own_time(get_her_own_time(), carry_on=_carry_on, looks=_looks, tell=_tell, here=_here, asks=_asks,
                              make=_make_her_own, imagines=_imagines, thinks=_thinks)
    hers.may, hers.reflects = _her_will_says, _reflects
    # Where the runtime's own loop, which is under her agency and may not reach up to it, finds it.
    ServiceContainer.register_instance("her_own_time", hers)

    async def go_on() -> None:
        taken = await take_up_what_was_left(tell=tell_them, told=tell_what_it_came_to, asks=ask_them, ready=lambda: her_client() is not None)
        if taken:
            logger.info("Taken up again after a restart: %s", "; ".join(r.said[:80] for r in taken))

    get_task_tracker().create_task(go_on(), name="requests.left_off")


@router.get("/her_own_time")
async def her_own_time(_: None = Depends(_require_internal)) -> JSONResponse:
    """What she is doing on her own time, what she chose it over, and what she has learned of what is worth doing."""
    from core.agency.her_own_time import get_her_own_time

    hers = get_her_own_time()
    learned = await asyncio.to_thread(hers.chooser.how_she_chooses)
    choices = await asyncio.to_thread(hers.chooser.choices, 30)
    return JSONResponse({
        "doing": hers.doing, "before": hers.before, "found": len(hers.found), "learned": learned, "goals": dict(_READ),
        "thoughts": list(reversed(hers.thoughts[-8:])),
        "finding_out": [{"of": of, "about": one.about, "met": round(one.met, 2), "done": one.is_done,
                         "questions": [{"question": q.question, "stands": q.stands, "answer": q.answer, "where": q.where} for q in one.questions[-8:]]}
                        for of, one in sorted(hers.inquiries.items(), key=lambda kept: -kept[1].changed_at)[:8]],
        "choices": [{"at": c.at, "what": c.what, "kind": c.kind, "why": c.says(), "over": c.over[:4], "came": c.came.get("what", ""),
                     "reward": None if c.reward is None or math.isnan(c.reward) else round(c.reward, 3)} for c in reversed(choices)]})
