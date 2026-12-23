"""Carrying a request out: tried, checked, tried again for what is missing, and told as it came out.

A carrier does one kind of thing (core/understanding/carriers) and answers with the parts the request came to and whether
each is so, as the world shows it. What stands is decided from those parts here and never from a carrier's returning: met
when every part is, partly when some are, unmet when none is. After an initial retry, another try needs new verified
progress on the same obligations or a recorded trial of another capability in the same plan. A settled attempt stays
settled on the tested inputs.

It runs on her own time after the turn that asked is answered, so the conversation goes on beside it, and a person's turn
comes before any part of it. What it comes to is told in the conversation when it is known.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from core.runtime import work_somebody_asked_for
from core.runtime.errors import record_degradation
from core.runtime.foreground_guard import foreground_activity_reason
from core.runtime.matched_progress import CHECK_PROGRESS_SOURCE, MatchedProgress, matched_completion_fraction
from core.runtime.shutdown_coordinator import is_shutdown_requested
from core.runtime.wall_clock import monotonic_time
from core.understanding.requests_of_her import (
    ASKED,
    CUT_SHORT,
    HERSELF,
    LEFT_OFF,
    MET,
    OPEN,
    PARTLY,
    PUT_DOWN,
    SET_ASIDE,
    UNMET,
    WORKING,
    Part,
    Request,
    RequestsOfHer,
    Try,
    get_requests_of_her,
)
from core.understanding.workbench import PutDown, get_workbench, this_work, working_on

if TYPE_CHECKING:
    from core.interiority.service import Arbitrated, InteriorityService
    from core.runtime.chat_delivery_journal import DeliveryIdentity, DeliveryRecord

logger = logging.getLogger("Aura.Understanding")

__all__ = ["BY_THE_TURN", "CameTo", "Carrier", "begin", "cancel_put_down_experiment", "carriers", "carry_out", "is_under_way", "put_down",
           "told_what_it_came_to"]

#: The kinds a turn does for itself where its own words say what is wanted. One whose words do not, as "do it" does not,
#: is carried out as work, from what it goes on from. Until 30 November 2026 nothing carried these out. The turn had one
#: try at it by its own words, and nothing went on after it.
BY_THE_TURN = frozenset({"on_machine", "sent"})


@dataclass
class CameTo:
    """What one try came to."""

    how: str
    parts: list[Part] = field(default_factory=list)
    made: dict[str, Any] = field(default_factory=dict)
    came_to: str = ""
    #: Whether trying again could change anything.
    again: bool = True
    #: Whether what its parts are can be somebody's words, which are kept with the request and told to nobody else.
    private: bool = False
    sandbox_progress: MatchedProgress | None = None
    #: Seconds offered by the admission controller, or zero when it gave no retry time.
    retry_after_s: float | None = None
    deferred_capacity: dict[str, Any] | None = None
    waiting_for_answer: bool = False


Tell = Callable[[str], Any]
Carrier = Callable[[Request, Tell], Awaitable[CameTo]]


def carriers() -> dict[str, Carrier]:
    """What does each kind of thing. A kind not here is done in the turn, by the turn, as one in ``BY_THE_TURN`` can be."""
    from core.understanding.carriers.building import build, change
    from core.understanding.carriers.finding import find
    from core.understanding.carriers.reading_whole import read_whole
    from core.understanding.carriers.turning_to_herself import do_what_she_said
    from core.understanding.what_she_says_she_does import HERS

    # Nobody asks for the last: it is what she said she would do that is none of the rest. What is done on the machine or
    # sent is done by whatever in her does it, as that is.
    return {"program": build, "program_changed": change, "found": find, "document_read": read_whole,
            **dict.fromkeys(BY_THE_TURN, do_what_she_said), HERS: do_what_she_said}


_UNDER_WAY: dict[str, asyncio.Task[Any]] = {}
#: Each launch owns its delivery receipt. A result of None is a sealed reply;
#: a string records why work cannot start.
_REPLY: dict[str, asyncio.Future[str | None]] = {}
REPLY_S = 180.0


def reply_for(request_id: str) -> asyncio.Future[str | None] | None:
    """Read the reply barrier belonging to the current launch of this request."""
    return _REPLY.get(request_id)


async def _the_reply(reply: asyncio.Future[str | None]) -> str | None:
    try:
        return await asyncio.wait_for(reply, timeout=REPLY_S)
    except TimeoutError:
        return "The initiating turn did not deliver a sealed reply within its work admission budget."


def is_under_way(request: Request) -> bool:
    task = _UNDER_WAY.get(request.id)
    return task is not None and not task.done()


async def wait_for_attempt(request: Request) -> None:
    """Allow the owning Work attempt to finish recording the step it held."""
    task = _UNDER_WAY.get(request.id)
    if task is not None and task is not asyncio.current_task():
        await asyncio.gather(asyncio.shield(task), return_exceptions=True)


def is_held(request: Request) -> bool:
    """Use the request control when present and the saved Work state for older records."""
    if request.user_held is not None:
        return request.user_held
    work = get_workbench().get(request.id)
    return work is not None and work.state == "held"


def stands_by(parts: list[Part]) -> str:
    """How a request stands, by its parts."""
    if not parts:
        return UNMET
    met = sum(1 for part in parts if part.stands == "met")
    return MET if met == len(parts) else PARTLY if met else UNMET


def _tried_capabilities(request: Request) -> frozenset[tuple[int, str, tuple[int, ...], str]]:
    return frozenset(
        (position, step.do, tuple(step.goes_on_from), capability)
        for position, step in enumerate(request.steps)
        for capability in step.tried
        if capability
    )


def retry_basis(request: Request) -> str:
    """Bind a settled build to the version of the engine that tried it."""
    basis = request.retry_basis()
    if request.effect in {"program", "program_changed"}:
        from core.making.maker import engine

        return f"{basis}:{engine()}"
    return basis


def part_outcomes(parts: list[Part]) -> tuple[tuple[str, bool], ...]:
    """Compare only requirements with an established disposition."""
    return tuple((part.what, part.stands == MET) for part in parts if part.stands in {MET, UNMET})


async def carry_out(request: Request, carrier: Carrier, *, tell: Tell, ledger: RequestsOfHer | None = None) -> Request:
    """Try, check, and try again for what is missing while that gains anything; what it came to is on the request."""
    from core.rebuilding.her_model import HerModelIsAwayError, WorkGenerationExhausted

    ledger = ledger or get_requests_of_her()
    prior_checks: tuple[tuple[str, bool], ...] | None = None
    prior_basis = ""
    away = 0
    while not request.removed_at:
        began = time.time()
        try:
            request.chat_admission = None
            await ledger.changed(request, stands=WORKING, now="")
            basis = await asyncio.to_thread(retry_basis, request)
        except asyncio.CancelledError:
            await _record_interruption(ledger, request, began, this_work())
            raise
        tried_before = _tried_capabilities(request)
        try:
            came = await carrier(request, tell)
        except asyncio.CancelledError:
            await _record_interruption(ledger, request, began, this_work())
            raise
        except WorkGenerationExhausted as exc:
            came = CameTo(how="the draft exhausted its generation budget", came_to=str(exc), again=False)
        except HerModelIsAwayError as exc:
            # Her model gone is not the work having come to an end. Where she is being closed it is left off, to be gone on
            # with; where she is not, her model comes back. LIVE 24 November 2026 she was closed as a program was being
            # mended, and it was reported finished, for her model had given an empty answer on its way out.
            if await _closing() or away >= AWAY_TRIES:
                request.tries.append(Try(at=began, how=LEFT_OFF if is_shutdown_requested() else f"her model was away: {exc}"[:200], came_to="cut short"))
                await ledger.changed(request, stands=CUT_SHORT)
                return request
            away += 1
            logger.info("Request %s waits for her model (%s).", request.id, exc)
            await asyncio.sleep(AWAY_S * away)
            continue
        except PutDown:
            work = this_work()
            if work is not None and work.for_later:
                request.tries.append(Try(at=began, how=PUT_DOWN, came_to="cut short"))
                await ledger.changed(request, stands=CUT_SHORT)
                return request
            request.tries.append(Try(at=began, how="it was stopped by them", came_to="set aside"))
            await ledger.changed(request, stands=SET_ASIDE)
            return request
        except Exception as exc:  # noqa: BLE001 - a try that breaks is a try that failed, and is named as one
            record_degradation("carrying_out", exc, severity="warning", action=f"a try at request {request.id} broke off")
            came = CameTo(how="it broke off", came_to=f"{type(exc).__name__}: {exc}"[:400])
        # Keep confirmed partial progress, but a complete prior result cannot
        # settle a later attempt that returned no checks of its own.
        prior_complete = not came.parts and stands_by(request.parts) == MET
        if came.parts:
            request.parts = came.parts
        elif not request.parts or prior_complete:
            request.parts = [Part(_the_whole(request), UNMET, came.came_to)]
        if request.effect in {"found", "document_read"}:
            from core.understanding.inquiry_work_result import INQUIRY_RESULT

            for field in ("told", "links"):
                if prior_complete or field in came.made:
                    request.made.pop(field, None)
            request.made.pop(INQUIRY_RESULT, None)
        request.made.update({key: value for key, value in came.made.items() if value})
        missing = request.missing()
        request.tries.append(Try(at=began, how=came.how, came_to=came.came_to, missing=[part.what for part in missing]))
        stands = stands_by(request.parts)
        logger.info("Request %s (%s): %s; %d of %d parts are so.%s", request.id, request.effect, stands,
                    len(request.parts) - len(missing), len(request.parts), f" {came.came_to}" if came.came_to else "")
        request.deferred_until = None
        request.deferred_capacity = came.deferred_capacity
        if came.waiting_for_answer and request.waits_on() is not None:
            await ledger.changed(request, stands=ASKED, now="")
            return request
        if came.retry_after_s is not None:
            request.deferred_until = time.time() + came.retry_after_s if came.retry_after_s > 0 else 0.0
            request.exhausted_basis = ""
            await ledger.changed(request, stands=stands, now="")
            if (bench := this_work()) is not None:
                bench.says("The runtime deferred this work. I saved its progress.")
            return request
        checks = part_outcomes(request.parts)
        advanced = (
            prior_checks is None or basis != prior_basis
            or bool(matched_completion_fraction(prior_checks, checks))
            or tried_before < _tried_capabilities(request)
        )
        terminal = not missing or not came.again or not advanced
        if terminal:
            request.exhausted_basis = basis if missing else ""
        if came.sandbox_progress is None:
            await ledger.changed(request, stands=stands, now="")
        else:
            progress = await ledger.keep_sandbox_result(request, came.sandbox_progress, stands=stands)
            if progress is not None:
                from core.cognition.a_decision_asked_of_her_mind import _publish as offer_activity

                offer_activity(CHECK_PROGRESS_SOURCE, progress.workspace_payload(), "Observed progress under the same checks")
                await _appraise_sandbox_progress(request.id, progress)
        if terminal:
            return request
        prior_checks = checks
        prior_basis = basis
        tell("Trying again for what is missing." if came.private
             else f"Trying again for what is missing: {'; '.join(part.what for part in missing[:6])}.")

    return request


async def _appraise_sandbox_progress(project: str, progress: MatchedProgress) -> None:
    if progress.gain <= 0 or progress.lost or foreground_activity_reason():
        return
    try:
        from core.interiority.event import EventKind, InteriorEvent
        from core.interiority.service import get_interiority

        def appraise() -> tuple[InteriorityService, Arbitrated] | None:
            if foreground_activity_reason():
                return None
            service = get_interiority()
            state = service.tick(InteriorEvent(
                EventKind.OWN_ACTION, object=project, source="sandbox_trial",
                event_id=progress.receipt, sandbox_progress=progress,
            ))
            return service, state

        appraisal = await asyncio.to_thread(appraise)
        if appraisal is not None and not foreground_activity_reason():
            service, state = appraisal
            if not service.apply_soon(state):
                raise RuntimeError("sandbox progress did not enter the affect queue")
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        record_degradation("carrying_out.sandbox_progress", exc, action="kept the work without an affect update")


#: How often, and how long each time, her model is waited for where it is away, in seconds.
AWAY_TRIES, AWAY_S = 8, 15.0


async def _closing(within_s: float = 3.0) -> bool:
    """Whether she is being closed: her model goes before she has been told, so a little is waited to see."""
    ends = monotonic_time() + within_s
    while not is_shutdown_requested() and monotonic_time() < ends:
        await asyncio.sleep(0.2)
    return is_shutdown_requested()


def _the_whole(request: Request) -> str:
    from core.understanding.effects import BY_NAME

    effect = BY_NAME.get(request.effect)
    return effect.met if effect is not None else "what was asked"


def _title(request: Request) -> str:
    words = " ".join(request.what.split())
    return words if len(words) <= 70 else words[:70].rsplit(" ", 1)[0] + " …"


def _asked_of_them(request: Request, words: str, goes_with: str, asks: Callable[[Request, Any], Awaitable[None]] | None,
                   *, about: str = "which") -> None:
    """Something she asks of a request while she works on it: held with it, and taken to them."""
    from core.utils.task_tracker import get_task_tracker

    ask = request.ask(words, goes_with=goes_with, about=about)
    if asks is not None:
        get_task_tracker().create_task(asks(request, ask), name=f"request.asks.{request.id}")


async def take_up_what_was_left(*, tell: Tell, told: Callable[[Request], Awaitable[None]], asks: Callable[[Request, Any], Awaitable[None]] | None = None,
                                ready: Callable[[], bool] = lambda: True, ledger: RequestsOfHer | None = None,
                                waits_s: float = 5.0,
                                read_delivery: Callable[[DeliveryIdentity], Awaitable[DeliveryRecord | None]] | None = None) -> list[Request]:
    """Recover interrupted work and exact sealed admissions that never started."""
    from core.runtime.chat_delivery_journal import ChatDeliveryJournalError, get_chat_delivery_journal

    ledger, taken = ledger or get_requests_of_her(), []
    interrupted = {request.id for request in ledger.left_off()}
    for request in ledger.all():
        admission = request.chat_admission
        continuation = request.held_act_continuation
        sealed_reply = ""
        sealed_payload: dict[str, Any] = {}
        if request.removed_at or request.conversation == HERSELF or is_held(request):
            continue
        if admission is not None:
            if admission.basis != request.admission_basis():
                continue
            try:
                lookup = read_delivery or get_chat_delivery_journal().get
                delivery = await lookup(admission.identity)
            except ChatDeliveryJournalError as exc:
                record_degradation("carrying_out.admission", exc, action="left the saved work admission unresolved")
                continue
            if delivery is None or not admission.is_sealed(delivery, request.id):
                continue
            sealed_payload = delivery.response or {}
            sealed_reply = str(sealed_payload["response"])
        elif request.id not in interrupted and not continuation:
            continue
        # Keep restored owner work serial. A private experiment uses its own
        # admission and cannot indefinitely occupy the owner's recovery queue.
        while (not ready() or work_somebody_asked_for.under_way()
               or (taken and is_under_way(taken[-1]))):
            if is_shutdown_requested():
                return taken
            await asyncio.sleep(waits_s)
        if request.chat_admission != admission or request.removed_at or is_held(request):
            continue
        if admission is None:
            if request.stands != CUT_SHORT and (
                not continuation or request.held_act_continuation != continuation or request.stands != PARTLY
            ):
                continue
        else:
            if admission.basis != request.admission_basis():
                continue
            request.chat_anchor = admission.chat_anchor(sealed_payload)
            if not request.tries and not request.told:
                request.told = sealed_reply[:1600]
        if begin(request, tell=tell, told=told, asks=asks, ledger=ledger, by_them=False):
            taken.append(request)
            work = get_workbench().get(request.id)
            if work is not None:
                if admission is not None:
                    work.says("I’m starting this from its saved acknowledgement.")
                elif continuation:
                    work.says("I’m continuing from the recorded result of the action you approved.")
                else:
                    work.says("I was closed in the middle of this, so I'm going on with it.")
    return taken


#: How often what happens in the works is written down while one is going, in seconds.
BENCH_KEPT_S = 20.0


async def _keeps_the_bench() -> None:
    """Write down what happens in the works as it goes, so that it is there after she has been closed."""
    while True:
        await asyncio.sleep(BENCH_KEPT_S)
        await _bench_kept()


async def _bench_kept() -> None:
    from core.runtime.task_ownership import drain_owned_awaitable

    try:
        completion = await drain_owned_awaitable(
            asyncio.to_thread(get_workbench().keep), name="WorkbenchWrite",
            owner="understanding.carrying_out", allow_during_shutdown=True,
        )
        completion.task.result()
        if completion.cancellation is not None:
            raise completion.cancellation
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("carrying_out", exc, severity="info", action="what happened in a work was not written down")


def put_down(request: Request) -> bool:
    """Put down for now something of hers that is under way, keeping the best of it; whether there was any to put down. It
    ends where it next looks, and is gone on with from there when she chooses to."""
    work = get_workbench().get(request.id) if is_under_way(request) else None
    if work is None:
        return False
    work.put_down()
    return True


def cancel_put_down_experiment(request: Request) -> bool:
    """Interrupt an autonomous experiment that has not reached its requested yield point."""
    if (request.conversation != HERSELF or not request.experiment or request.retained_at
            or request.removed_at or is_held(request)):
        return False
    work = get_workbench().get(request.id)
    task = _UNDER_WAY.get(request.id)
    return bool(work is not None and work.for_later and task is not None and not task.cancelling()
                and task.cancel())


async def _record_interruption(
    ledger: RequestsOfHer, request: Request, began: float, work: Any,
) -> None:
    if work is not None and work.stopped and not work.for_later:
        how, status = "it was stopped by them", SET_ASIDE
    elif is_shutdown_requested():
        how, status = LEFT_OFF, CUT_SHORT
    elif work is not None and work.for_later:
        how, status = PUT_DOWN, CUT_SHORT
    else:
        how, status = "it was stopped", CUT_SHORT
    request.tries.append(Try(at=began, how=how, came_to="set aside" if status == SET_ASIDE else "cut short"))
    await ledger.changed(request, stands=status, now="")


async def told_what_it_came_to(request: Request) -> bool:
    """Check whether the owner's exchange has a saved result for this Work."""
    from core.runtime.executors import run_blocking_io
    from core.runtime.service_access import optional_service

    anchor = request.chat_anchor
    if anchor is None:
        # Older Work has no exchange to verify. Keep its existing priority.
        return any(one.came_to not in {"cut short", "set aside"} and one.how not in {LEFT_OFF, PUT_DOWN}
                   for one in request.tries)
    try:
        read = getattr(optional_service("persistence"), "has_work_result", None)
        if not callable(read):
            return False
        return await run_blocking_io(
            read, session_id=anchor.session_id, exchange_id=anchor.exchange_id,
            principal_digest=anchor.principal_digest, work_id=request.id, label="work_result_notice",
        )
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        record_degradation("carrying_out.work_notice", exc, action="left Work result delivery unconfirmed")
        return False


def begin(request: Request, *, tell: Tell, told: Callable[[Request], Awaitable[None]],
          carrier: Carrier | None = None, ledger: RequestsOfHer | None = None,
          asks: Callable[[Request, Any], Awaitable[None]] | None = None, by_them: bool = True,
          wait_for_reply: bool = False) -> bool:
    """Start carrying a request out on her own time; False where nothing does this kind of thing or it is under way.

    ``by_them`` is whether whoever asked for it began it now, by asking or by telling it to go on. Begun by them, it is
    work somebody waits for, and what she does of her own waits for it. Taken up by her, it is that only while they wait
    for the first of what it comes to. LIVE 4 December 2026 she went on, by her own choice, with a game asked for weeks
    before and told 16 of 17 parts were so, and her preparing for the game Bryan had asked her to play that evening
    waited for it. Bryan: "Absolutely should not take precedence over this. Especially since this was asked for."
    """
    from core.utils.task_tracker import get_task_tracker
    from core.understanding.project_lifecycle import project_edit_is_active, removal_is_preparing

    carrier = carrier or carriers().get(request.effect)
    if (is_shutdown_requested() or carrier is None or request.removed_at
            or removal_is_preparing(request) or project_edit_is_active(request)
            or not request.can_resume_admission(explicit=by_them)
            or request.legacy_model_offer or is_under_way(request) or is_held(request)):
        return False

    bench = get_workbench().begin(request.id, _title(request), request.effect)
    bench.when_asked = lambda words, goes_with, **given: _asked_of_them(request, words, goes_with, asks, **given)
    reply = asyncio.get_running_loop().create_future() if wait_for_reply else None
    if reply is not None:
        _REPLY[request.id] = reply

    async def work() -> None:
        keeper = get_task_tracker().create_task(_keeps_the_bench(), name=f"request.bench.{request.id}")
        held_back = None
        carrying = False
        try:
            # Keep older requests she has already reported out of the foreground queue.
            if request.conversation != HERSELF and (by_them or not await told_what_it_came_to(request)):
                work_somebody_asked_for.begun(request.id)
            if reply is not None:
                bench.waits("confirmation from the initiating turn")
                try:
                    held_back = await _the_reply(reply)
                finally:
                    if _REPLY.get(request.id) is reply:
                        del _REPLY[request.id]
            if held_back is not None:
                bench.says(held_back)
                stands = SET_ASIDE if request.stands in {OPEN, ASKED} else None
                request.chat_admission = None
                await (ledger or get_requests_of_her()).changed(request, stands=stands, now=held_back)
                return
            with working_on(bench):
                await bench.may_go_on()
                # Model calls yield at their own admission boundary. A proved
                # source read or computation can run while another turn speaks.
                bench.waits("")
                carrying = True
                await carry_out(request, carrier, tell=tell, ledger=ledger)
        except asyncio.CancelledError:
            if not carrying or request.stands == WORKING:
                await _record_interruption(ledger or get_requests_of_her(), request, bench.began, bench)
            raise
        except PutDown:
            await (ledger or get_requests_of_her()).changed(request, stands=SET_ASIDE)
        finally:
            work_somebody_asked_for.ended(request.id)
            if request.user_held and not bench.stopped:
                bench.hold()
            else:
                bench.finished("stopped" if held_back or bench.stopped or request.stands in {CUT_SHORT, SET_ASIDE} else "done")
            keeper.cancel()
            await asyncio.gather(keeper, return_exceptions=True)
            await _bench_kept()
        if request.stands not in {OPEN, SET_ASIDE, CUT_SHORT}:
            await told(request)

    task = get_task_tracker().create_task(work(), name=f"request.{request.effect}.{request.id}")
    _UNDER_WAY[request.id] = task

    def retire(completed: asyncio.Task[Any]) -> None:
        if _UNDER_WAY.get(request.id) is completed:
            del _UNDER_WAY[request.id]
        if reply is not None and _REPLY.get(request.id) is reply:
            del _REPLY[request.id]

    task.add_done_callback(retire)
    return True
