"""Her own time, joined to what does each thing she could do with it, and seen.

What she chooses among and what came of it is core/agency/her_own_time.py and core/agency/what_she_does_next.py. Here each
thing is given what does it: the engine that carries out a request, her search, and her word in a conversation.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from core.conversation.sitting import DeskConversation, bind_desk_conversation, current_desk_conversation
from core.epistemics.checked_answer import AnswerEvidence
from core.epistemics.checked_answer import checked_answer as _checked_answer
from core.runtime.errors import record_degradation
from core.runtime.foreground_guard import foreground_activity_reason
from core.runtime.wall_clock import monotonic_time
from interface.auth import _require_internal

logger = logging.getLogger("Aura.HerOwnTime")
router = APIRouter(tags=["her own time"])

__all__ = ["begin_what_she_does_unasked", "router", "somebody_spoke"]

#: What names what she says and does on her own time.
ORIGIN = "her_own_time"
_GOAL_READS: dict[str, str] = {}
#: How long since somebody last spoke counts as half as near, in seconds: the length of a pause in a conversation.
HALF_AS_NEAR_S = 600.0
#: How long her request of her own work is waited for, before what it has come to so far is what it came to, in seconds;
#: and how long work of her own that is put down then is given to keep the best of it. Both are within what an act is
#: given (core/agency/her_own_time.py AN_ACT_S).
CARRIED_S, PUT_DOWN_S, DRAIN_S = 1700.0, 80.0, 10.0
#: How many results a search of hers is asked for, to pick from them the pages that can settle what she asks.
RESULTS = 12


async def _while_under_way(request: Any, for_s: float, *, yield_when: Callable[[], bool] | None = None) -> bool:
    """Wait for a request as long as that; whether it is over."""
    from core.understanding import carrying_out

    ends = monotonic_time() + for_s
    while carrying_out.is_under_way(request) and monotonic_time() < ends:
        if yield_when is not None and yield_when():
            return False
        await asyncio.sleep(max(0.0, min(2.0, ends - monotonic_time())))
    return not carrying_out.is_under_way(request)


async def _carry_on(request: Any) -> None:
    """Go on with a request, until it has come to what it comes to. It is somebody's, so what is left of it when her time
    for it is over goes on. She took it up herself, so once they have been told what it came to it holds nothing else of
    hers back."""
    from core.skills.screen_pursuit import _tell
    from core.understanding import carrying_out
    from interface.routes.chat_carrying_out import ask_them, tell_what_it_came_to

    if carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them, by_them=False):
        await _while_under_way(request, CARRIED_S)


async def _make_her_own(request: Any) -> None:
    """Run an experiment until its slice ends or foreground work takes priority."""
    from core.runtime.foreground_guard import foreground_activity_reason
    from core.runtime.work_somebody_asked_for import under_way
    from core.understanding import carrying_out

    def foreground_waits() -> bool:
        return bool(foreground_activity_reason()) or under_way()

    if foreground_waits():
        return

    def as_it_goes(line: str, **_how: Any) -> None:
        logger.info("Making her own: %s", " ".join(str(line).split())[:200])

    async def made(request: Any) -> None:
        logger.info("Experiment work %s ended with state %s.", request.id, request.stands)

    if not carrying_out.begin(request, tell=as_it_goes, told=made):
        return
    try:
        await _while_under_way(request, CARRIED_S, yield_when=foreground_waits)
    finally:
        if not request.user_held and not request.retained_at and carrying_out.put_down(request):
            logger.info("Putting down experiment %s for %s.", request.id,
                        "foreground work" if foreground_waits() else "the end of its time slice")
            if (not await _while_under_way(request, PUT_DOWN_S)
                    and carrying_out.cancel_put_down_experiment(request)
                    and not await _while_under_way(request, DRAIN_S)):
                logger.warning("Experiment %s is still draining its last operation.", request.id)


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
    result = await engine.execute("web_search", {"query": words, "num_results": RESULTS},
                                  context={"origin": "curiosity", "source": ORIGIN, "objective": f"find out about {words}",
                                           "autonomous": True, "source_candidates_only": True})
    return result if isinstance(result, dict) else {"ok": False, "error": "no answer"}


async def _pages(words: str) -> list[Any]:
    """The pages her search finds for some words, each read when it is come to."""
    from core.agency.her_inquiries import NotNowError, Page, page_from_her_library
    from core.cognition.asking_her_sources import WEB, WITHIN_S
    from core.epistemics.what_she_has_verified import best_to_read_first, source_text_digest
    from core.search.pages_read_whole import pages_from_browser_results

    result = await _search(words)
    if result.get("ok") is not True:
        raise NotNowError("the source search did not complete")
    held = next((result[name] for name in ("citations", "results", "sources") if isinstance(result.get(name), list) and result[name]), [])
    found = best_to_read_first(list(dict.fromkeys(str(c.get("url") or "") for c in held if isinstance(c, dict) and c.get("url"))))
    # What her search answered from her library has no address on the web: it is read from her library.
    kept = {
        (c["doc_id"], c["document_digest"]): str(c.get("title") or "") for c in held
        if isinstance(c, dict) and not c.get("url") and c.get("provenance") == "local_corpus"
        and type(c.get("doc_id")) is int and isinstance(c.get("document_digest"), str) and c["document_digest"]
    }

    async def read(url: str) -> Page | None:
        try:
            # She is in no hurry on her own time, and a host that says when to come back is taken at its word.
            found = await pages_from_browser_results([(url, "", "")], patience_s=WITHIN_S[WEB] / 2)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            record_degradation(ORIGIN, exc, severity="info", action="the source page could not be read")
            return None
        if not found:
            return None
        page = found[0]
        read_on = time.strftime("%Y-%m-%d", time.localtime(page.fetched_at))
        address = page.resolved_url or page.url
        redirects = (url,) if url != address else ()
        return Page(address, page.title, page.text, source_text_digest(page.text), page.canonical_url, read_on, redirects)

    return [*(lambda url=url: read(url) for url in found),
            *(partial(page_from_her_library, doc_id, title, note_digest=digest) for (doc_id, digest), title in kept.items())]


async def _looks(
    inquiry: Any, seen: Any, *, checkpoint: Callable[[], Awaitable[None]] | None = None,
) -> Any:
    """Take one reading step within the resources available for the question."""
    from core.agency.her_inquiries import (
        PAGES,
        InquiryResource,
        NotNowError,
        Page,
        investigate_one,
        page_from_her_library,
    )
    from core.brain.tool_augmented_reasoning import read_equation_request
    from core.cognition.asking_her_sources import LIBRARY, MEMORY, WEB, WITHIN_S, read_local_source
    from core.cognition.floor_execution import FloorInputDeferred, read_floor_input, work_out_floor_problem
    from core.cognition.native_problem import (
        native_directive_input,
        work_out_directed_equation,
        work_out_native_directive,
    )
    from core.epistemics.checked_answer import answer_from_floor, answer_from_specialist, checked_passage_answer
    from core.epistemics.what_she_has_verified import SourceReading
    from core.security.search_query_privacy import has_private_search_address

    pending = inquiry.next()
    asked = pending.question if pending is not None else inquiry.about.strip()
    equation = read_equation_request(asked)
    if equation is not None or await asyncio.to_thread(native_directive_input, asked) is not None:
        async def solve(question: str) -> AnswerEvidence | None:
            if equation is None:
                result = await work_out_native_directive(question, within_s=6.0, activity_task=ORIGIN)
            else:
                result = await work_out_directed_equation(question, equation, within_s=6.0, activity_task=ORIGIN)
            if result is None or result.receipt["status"] == "deferred":
                raise NotNowError("the exact computation worker was unavailable")
            return answer_from_specialist(question, result.receipt)

        return await investigate_one(inquiry, resolve=solve, resources=(), seen=seen, checkpoint=checkpoint)

    try:
        floor_input = await read_floor_input(asked)
    except FloorInputDeferred as exc:
        raise NotNowError("the exact problem reader did not finish") from exc
    if floor_input is not None:
        async def calculate(question: str) -> AnswerEvidence | None:
            result = await work_out_floor_problem(question, floor_input, task=ORIGIN, origin="own-time-floor-request")
            if result is None or (result.status == "floor_unresolved" and (
                result.receipt is None or result.receipt.get("resource_admission") is not None
            )):
                raise NotNowError("the exact computation worker was unavailable")
            return answer_from_floor(question, result)

        return await investigate_one(
            inquiry, resolve=calculate, resources=(), seen=seen, checkpoint=checkpoint, verify_within_s=65.0,
        )

    async def resolve(question: str) -> AnswerEvidence | None:
        return await asyncio.to_thread(_checked_answer, question)

    async def assess(question: str, pages: Sequence[Page]) -> AnswerEvidence | None:
        readings = tuple(SourceReading(page.text, page.url, page.material_digest, page.canonical_url,
                                       page.read_at, page.related_urls, page.scope) for page in pages if page.read_at)
        return await asyncio.to_thread(checked_passage_answer, question, readings)

    async def web(question: str) -> tuple[Page, ...]:
        if has_private_search_address(question):
            raise NotNowError("the query is addressed to a local resource")
        candidates = (await _pages(question))[:PAGES]
        pages = tuple(page for page in await asyncio.gather(*(read() for read in candidates)) if page is not None)
        if candidates and not pages:
            raise NotNowError("the pages found for the question could not be read")
        return pages

    async def local(question: str, source: str) -> tuple[Page, ...]:
        result = await read_local_source(question, source)
        if not result.completed:
            raise NotNowError(f"{source} could not be read now")
        pages = []
        for piece in result.told:
            page = None
            if source == LIBRARY and piece.library_document_id is not None and piece.material_digest:
                page = await page_from_her_library(piece.library_document_id, piece.where,
                                                   note_digest=piece.material_digest)
            pages.append(page or Page(piece.address or f"{source}: {piece.where}", piece.where,
                                      piece.words, piece.material_digest))
        return tuple(pages)

    resources = [InquiryResource(source, partial(local, source=source), WITHIN_S[source]) for source in (LIBRARY, MEMORY)]
    if not has_private_search_address(inquiry.about):
        resources.append(InquiryResource(WEB, web, WITHIN_S[WEB]))
    return await investigate_one(
        inquiry, resolve=resolve, assess=assess, resources=resources, seen=seen, checkpoint=checkpoint,
    )


async def _asks(goal: str) -> str:
    """Route own-time goals from bound operations or independently read questions."""
    from core.brain.tool_augmented_reasoning import read_equation_request
    from core.cognition.floor_execution import FloorInputDeferred, read_floor_input
    from core.runtime.executors import run_interactive_cpu

    try:
        native = read_equation_request(goal) is not None or await read_floor_input(goal) is not None
        effect = "known" if native else await run_interactive_cpu(_read_goal_effect, goal, timeout_s=4.0)
    except (FloorInputDeferred, TimeoutError) as exc:
        record_degradation(ORIGIN, exc, severity="info", enforce_failure_policy=False,
                           action="kept the goal open after its reader reached its deadline")
        effect = ""
    _GOAL_READS.pop(goal, None)
    if effect:
        _GOAL_READS[goal] = effect
        if len(_GOAL_READS) > 64:
            del _GOAL_READS[next(iter(_GOAL_READS))]
    return effect


def _read_goal_effect(goal: str) -> str:
    from core.cognition.invoking_herself import discoverable_skills
    from core.cognition.native_problem import native_directive_input
    from core.conversation.computable_math import contains_arithmetic_notation
    from core.language.what_she_is_asked_to_do import grammatical_move, question_operator
    from interface.routes.chat_readings_compared import single_argument_reading
    from interface.routes.chat_registered_binding import _read_once

    if native_directive_input(goal) is not None or (contains_arithmetic_notation(goal) and _checked_answer(goal) is not None):
        return "known"
    readings = _read_once(goal, dict(discoverable_skills()), allow_excerpt=False)
    binding = single_argument_reading(readings)
    if (binding is not None and binding.arguments is not None and binding.pending is None
            and binding.effect_scope is not None):
        return {"pure_compute": "computed", "read_only": "document_read"}.get(binding.effect_scope, "on_machine")
    if not any(readings) and grammatical_move(goal) == "question" and question_operator(goal):
        return "known"
    return ""


def _here() -> float:
    """How near somebody is to talking with her: one as they speak, half after a pause, and less as it goes on."""
    from core.runtime.background_policy import _last_user_interaction_time

    last = _last_user_interaction_time(None)
    return 0.0 if last <= 0.0 else 0.5 ** (max(0.0, time.time() - last) / HALF_AS_NEAR_S)


def _finding_for(find: dict[str, Any], conversation: DeskConversation) -> AnswerEvidence | None:
    """Match new inquiry evidence to the question that the owner actually put in chat."""
    if find.get("thought") or conversation.work_subject_id or not conversation.user_message:
        return None
    outcome = find.get("outcome")
    if not isinstance(outcome, dict) or not isinstance(outcome.get("inquiry_evidence"), dict):
        return None
    try:
        checked = AnswerEvidence.of(outcome["inquiry_evidence"])
        delivery_key = conversation.inquiry_delivery_key(checked.question)
        if (delivery_key and delivery_key == outcome.get("inquiry_reply_target")
                and float(find["at"]) > conversation.delivered_at
                and " ".join(checked.question.split())[:600] == find["about"]):
            return checked
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return None
    return None


def _fits_conversation(find: dict[str, Any]) -> bool:
    conversation = current_desk_conversation()
    return bool(conversation is not None and not foreground_activity_reason() and _finding_for(find, conversation))


async def _tell(find: dict[str, Any]) -> str | None:
    """Bring a new checked result back to the exchange that asked its question."""
    from core.conversation.said_unasked import primary_remark_delivered
    from core.runtime.service_access import resolve_orchestrator

    conversation = current_desk_conversation()
    if conversation is None or foreground_activity_reason():
        return None
    checked = _finding_for(find, conversation)
    if checked is None:
        return None
    try:
        current = await asyncio.to_thread(checked.matches, checked.question)
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return None
    if not current or current_desk_conversation() != conversation or foreground_activity_reason():
        return None
    orchestrator = resolve_orchestrator()
    if orchestrator is None:
        return None
    words = f"I checked this after we spoke. {checked.answer}"
    remark_id = hashlib.sha256(words.encode("utf-8")).hexdigest()[:32]
    with bind_desk_conversation(conversation):
        decision = await orchestrator.emit_spontaneous_message(
            words, origin=ORIGIN, urgency=0.6,
            metadata={"keep_in_transcript": True, "transcript_exchange_id": conversation.exchange_id,
                      "transcript_remark_id": remark_id},
        )
    if not primary_remark_delivered(decision):
        logger.info("The checked follow-up did not reach its exchange: %s",
                    decision.get("reason") if isinstance(decision, dict) else decision)
        return None
    return decision["output_receipt_id"]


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
    """Register the new turn for appraisal of anything currently under way."""
    from core.agency.her_own_time import get_her_own_time

    try:
        get_her_own_time().somebody_spoke()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(ORIGIN, exc, severity="debug", action="the turn was not registered for activity appraisal")


def begin_what_she_does_unasked() -> None:
    """Join her own time to her faculties and restore her own activity."""
    from core.agency.her_own_time import get_her_own_time
    from core.agency.what_she_could_do import begin_her_own_time
    from core.utils.task_tracker import get_task_tracker

    from core.container import ServiceContainer

    hers = get_her_own_time()
    begin_her_own_time(hers, carry_on=_carry_on, looks=partial(_looks, checkpoint=hers.keep),
                      tell=_tell, here=_here, asks=_asks, make=_make_her_own, fits=_fits_conversation)
    hers.may, hers.reflects = _her_will_says, _reflects
    # Where the runtime's own loop, which is under her agency and may not reach up to it, finds it.
    ServiceContainer.register_instance("her_own_time", hers)

    get_task_tracker().create_task(hers.restore(), name="her_own_time.restore")


def _current_inquiry_view(one: Any) -> dict[str, Any]:
    """Read the answer's present evidence, including any observation date."""
    from core.agency.her_inquiries import ANSWERED, OPEN

    questions = []
    for question in tuple(one.questions):
        stands = question.stands
        evidence = question.evidence if stands == ANSWERED and question.verified else None
        questions.append({
            "question": question.question,
            "stands": OPEN if stands == ANSWERED and evidence is None else stands,
            "answer": evidence.answer if evidence is not None else "",
            "where": evidence.readings[0].address if evidence is not None else "",
        })
    count = len(questions)
    answered = sum(row["stands"] == ANSWERED for row in questions)
    return {"about": one.about, "met": round(answered / count, 2) if count else 0.0,
            "done": bool(count) and answered == count, "questions": questions[-8:]}


def _current_inquiry_views(inquiries: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    recent = sorted(inquiries, key=lambda entry: entry[1].changed_at, reverse=True)[:8]
    return [{"of": identity, **_current_inquiry_view(inquiry)} for identity, inquiry in recent]


@router.get("/her_own_time")
async def her_own_time(_: None = Depends(_require_internal)) -> JSONResponse:
    """What she is doing on her own time, what she chose it over, and what she has learned of what is worth doing."""
    from core.agency.her_own_time import get_her_own_time, recorded_action_account
    from core.container import ServiceContainer

    hers = get_her_own_time()
    if not await hers.restore():
        return JSONResponse({"status": "unavailable", "reason": "the own-time journal could not be read"}, status_code=503)
    learned = await asyncio.to_thread(hers.chooser.how_she_chooses)
    choices = await asyncio.to_thread(hers.chooser.choices, 30)
    inquiry_views = await asyncio.to_thread(_current_inquiry_views, list(hers.inquiries.items()))
    hierarchy = ServiceContainer.peek("goal_hierarchy", default=None)
    priorities = await asyncio.to_thread(hierarchy.get_summary) if hierarchy is not None else None
    return JSONResponse({
        "doing": hers.doing, "before": hers.before, "found": len(hers.found), "learned": learned, "goals": dict(_GOAL_READS),
        "thoughts": [{**thought, "account": recorded_action_account(thought)}
                     for thought in reversed(hers.thoughts[-8:])],
        "finding_out": inquiry_views, "priorities": priorities,
        "choices": [{"at": c.at, "what": c.what, "kind": c.kind, "why": c.says(), "over": c.over[:4], "came": c.came.get("what", ""),
                     "reward": None if c.reward is None or math.isnan(c.reward) else round(c.reward, 3)} for c in reversed(choices)]})
