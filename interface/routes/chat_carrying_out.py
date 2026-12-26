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
import time
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from fastapi.responses import JSONResponse

from core.conversation.our_shared_past import current_shared_past_scope
from core.runtime.errors import record_degradation
from core.runtime.response_policy import how_long_the_asker_waits
from core.runtime.what_this_turn_asks import Asked, hold, this_turn
from core.understanding.effects import BY_NAME
from core.understanding.examples import Turn
from core.understanding.her_model_between_turns import ORIGIN
from core.understanding.requests_of_her import (
    ASKED,
    HERSELF,
    MET,
    OFFERED,
    PARTLY,
    SET_ASIDE,
    Ask,
    Request,
    WorkAdmission,
    get_requests_of_her,
    line_of,
)
from core.understanding.what_is_meant import Meant
from core.understanding.workbench import get_workbench
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS

if TYPE_CHECKING:
    from core.understanding.work_awareness import WorkAwareness

logger = logging.getLogger("Aura.Chat")

__all__ = ["ORIGIN", "ask_them", "said_to_work", "take_up_what_is_asked", "tell_what_it_came_to", "the_message",
           "work_delivery_commit"]

def _recorded(
    said: str, returned: dict[str, Any], *, ok: bool = True, request: Request | None = None,
    read_only: bool = False,
) -> None:
    """Her call, and what it came back with, where her turn reads its calls; with ``request``, each part of it that is not
    so yet, so that what she says of the work is held to it. LIVE 28 November 2026 she told somebody the one thing broken in
    a program of hers was "fixed and verified", and its record had that part not done in every try."""
    from core.conversation.surface_disposition import record_tool_receipt
    from core.conversation.turn_evidence_custody import record_turn_grounding

    text = json.dumps(returned, ensure_ascii=False)
    # What this turn did is what it records, and that is seen where it is done: the work begun is under way, the question is
    # held, the account is read from the ledger. What the work comes to is its own, told when it ends. Recorded as only
    # asserted, every turn that began a work ended "requested_effect_observed_but_unconfirmed", a fault (LIVE 28 November 2026).
    not_so = [part.what for part in request.parts if part.stands == "unmet"] if request is not None else []
    record_tool_receipt(
        ORIGIN, ok=ok, effect_observed=ok and not read_only, mirror_to_turn=not read_only,
        action="read_work_record" if read_only else ORIGIN,
        verification=("work_record_read" if read_only else "taken_up_as_work") if ok else "",
        evidence=text[:1000], observed_content=text,
        as_made={"arguments": {"request": said}, "returned": text}, not_so=not_so,
    )
    record_turn_grounding(text)


def read_from_her_record(said: str, found: dict[str, Any]) -> None:
    """What her own records say of what a turn asks about, beside the turn, where she reads what she looked up."""
    _recorded(said, found, read_only=True)


async def _the_exchange_before(session_id: str, said: str) -> dict[str, Any] | None:
    from interface.routes import chat_memory_state

    recent = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message=said, session_id=session_id, limit=1, allow_cross_session=False,
    )
    return recent[-1] if recent else None


def _when(stamp: object) -> float:
    """Seconds since the epoch of a time kept as a number or in ISO form; nought where it is neither."""
    from datetime import datetime

    try:
        return float(stamp)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


async def _what_it_is_about(said: str, session_id: str, exchange: dict[str, Any] | None) -> tuple[list[Request], frozenset[str]]:
    """The work this turn is about by her records, and the conversation's work it has left for something else since.

    The subject comes from this turn's resolved reference. An earlier exchange can provide evidence that the conversation
    moved away from a project, through ``left_since``."""
    from core.conversation.turn_evidence_custody import turn_work_subjects
    from core.understanding.taking_up import left_since

    ledger = get_requests_of_her()
    subjects = turn_work_subjects()
    scope = {line_of(session_id), HERSELF}

    def owned(subject: str) -> Request | None:
        request = ledger.get(subject)
        if request is None or request.removed_at or request.legacy_model_offer or request.conversation not in scope:
            return None
        return request

    about = [request for subject in subjects if (request := owned(subject)) is not None]
    if subjects or not exchange:
        return about, frozenset()
    waiting = owned(str(exchange.get("work_subject_id") or ""))
    if waiting is not None and _delivered_clarification(waiting, exchange) is not None:
        return [waiting], frozenset()
    words = [str(exchange.get("user") or ""), str(exchange.get("aura") or "")]
    held = [request for request in ledger.of(session_id) if not request.legacy_model_offer]
    return about, await asyncio.to_thread(left_since, said, _when(exchange.get("timestamp")), words, held)


def _delivered_clarification(request: Request | None, exchange: dict[str, Any] | None) -> Ask | None:
    if request is None or not exchange or request.id != exchange.get("work_subject_id"):
        return None
    question = request.waits_on()
    delivered = [exchange.get("aura"), *list(exchange.get("work_notices") or [])]
    return question if question is not None and _clarification_text(question) in delivered else None


def _is_about(request: Request) -> None:
    """Keep with this exchange the work it was taken up as, so that a turn that follows on from it is about that work."""
    from core.conversation.turn_evidence_custody import record_turn_work_subjects

    record_turn_work_subjects((request.id,))


async def _the_turns_before(session_id: str, said: str) -> list[Turn]:
    """What was said in this conversation before this turn, as far back as a turn of hers sees, the latest last."""
    from core.conversation.delivered_history import VISIBLE_CONVERSATION_EXCHANGES
    from interface.routes import chat_memory_state

    recent = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message=said, session_id=session_id, limit=VISIBLE_CONVERSATION_EXCHANGES, allow_cross_session=False,
    )
    return [Turn(role, words) for exchange in recent for role, key in (("user", "user"), ("assistant", "aura"))
            if (words := str(exchange.get(key) or "").strip())]


async def owner_work_awareness(said: str, *, session_id: str) -> WorkAwareness | None:
    """Read the local Work catalogue only for its admitted owner."""
    from core.conversation.turn_evidence_custody import record_turn_work_subjects
    from core.runtime.begun_early import begin, begun
    from core.understanding.work_awareness import (
        WorkAwareness,
        asks_about_a_singular_referent,
        observe_work,
        previous_work_subject,
    )
    from interface.routes import chat_memory_state

    scope = current_shared_past_scope()
    if scope is None or scope.session_id != session_id or scope.principal_surface != "owner" or not scope.principal_id:
        return None

    def read(message: str, project_id: str = "") -> WorkAwareness:
        return observe_work(
            message, conversation=session_id, ledger=get_requests_of_her(), bench=get_workbench(), project_id=project_id,
            include_desktop_catalogue=scope.desktop_host is not None,
        )

    async def read_current() -> WorkAwareness:
        current = await asyncio.to_thread(read, said)
        if current.named or not await asyncio.to_thread(asks_about_a_singular_referent, said):
            return current
        recent = await chat_memory_state._recent_completed_conversation_exchanges(
            current_user_message=said, session_id=session_id, limit=8, allow_cross_session=scope.desktop_host is not None,
        )
        if recent:
            antecedent = recent[-1]
            project_id = str(antecedent.get("work_subject_id") or "")
            prior = await asyncio.to_thread(read, str(antecedent.get("user") or ""), project_id)
            if not prior.named and not project_id:
                subject = await asyncio.to_thread(previous_work_subject, said, recent)
                if subject:
                    prior = await asyncio.to_thread(read, "", subject)
            if len(prior.named) == 1:
                return WorkAwareness(prior.named, current.active, previous_exchange=True)
        return current

    key = (scope.principal_id, session_id, said)
    begin("work catalogue", key, read_current)
    current = await begun("work catalogue", key, read_current)
    record_turn_work_subjects(tuple(project.request.id for project in current.named), observed=True)
    return current


@dataclasses.dataclass(frozen=True, slots=True)
class NamedWorkRead:
    summary: str
    complete: bool

    @property
    def status(self) -> str:
        return "verified_named_work_record" if self.complete else "observed_named_work_gap"


async def read_named_work_record(said: str, *, session_id: str, keep_support: bool = False) -> NamedWorkRead | None:
    """Read the saved project and retain evidence for the part of the request it covers."""
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import record_turn_work_status, turn_work_status_summary
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.understanding.work_awareness import WorkRecordMatch, recorded_work_question_coverage

    work = await owner_work_awareness(said, session_id=session_id)
    if work is None or len(work.named) != 1:
        return None
    observation = work.named[0]
    allow_support = keep_support and not work.previous_exchange
    coverage = await asyncio.to_thread(
        recorded_work_question_coverage, said, observed_name=observation.name, allow_support=allow_support,
    )
    if not coverage or not all(match.exact for match in coverage):
        if allow_support and any(match is not WorkRecordMatch.UNCOVERED for match in coverage):
            record_supporting_reply_evidence(
                said, producer="work_record", source=observation.name, observed=observation.runtime_summary(),
                scope="These are saved design and check records. The remaining requested details need their own evidence.",
                evidence_roots=(canonical_request_hash(observation.evidence(details=True)),),
            )
        return None
    request = observation.request
    summary = observation.runtime_summary()
    design_missing = WorkRecordMatch.DESIGN in coverage and not observation.description
    checks_missing = WorkRecordMatch.CHECK_COUNT in coverage and observation.saved_checks is None
    if design_missing:
        summary += "\nI found no saved description of how this project was designed."
    if checks_missing and request.effect not in {"program", "program_changed"}:
        summary += "\nI found no saved program checks for this project."
    record_turn_work_status(request.id, said, summary)
    if not (summary := turn_work_status_summary(said)):
        return None
    _recorded(said, {"named_work": [observation.evidence(details=True)]}, request=request, read_only=True)
    return NamedWorkRead(summary, complete=not (design_missing or checks_missing))


async def _read_previous_work_finding(said: str, session_id: str) -> NamedWorkRead | None:
    """Answer an outcome follow-up from the immediately preceding authenticated subject."""
    from core.conversation.turn_evidence_custody import record_turn_work_status, record_turn_work_subjects, turn_work_status_summary
    from core.understanding.inquiry_work_result import asks_for_retrieved_work, recorded_inquiry_result
    from core.understanding.requests_of_her import CUT_SHORT, OPEN, UNMET, WORKING
    from core.utils.injected_blocks import is_stamped_runtime_payload

    if not await asyncio.to_thread(asks_for_retrieved_work, said):
        return None
    previous = await _the_exchange_before(session_id, said)
    if (not previous or not is_stamped_runtime_payload(previous)
            or previous.get("session_id") != session_id or not (subject := previous.get("work_subject_id"))):
        return None

    def observed() -> tuple[Request, str, bool] | None:
        request = get_requests_of_her().get(subject)
        if (request is None or not request.his or request.removed_at or request.legacy_model_offer
                or request.conversation != line_of(session_id) or request.effect != "found"):
            return None
        if finding := recorded_inquiry_result(request):
            return request, *finding
        if request.user_held:
            return request, "The inquiry is paused. The Work record has no confirmed finding yet.", False
        if request.waiting_for_admission:
            return request, "The inquiry is waiting for runtime admission. There is no confirmed finding yet.", False
        if request.stands in (OPEN, WORKING):
            return request, "The inquiry is still open in Work. There is no confirmed finding yet.", False
        if request.stands in (MET, PARTLY, UNMET, CUT_SHORT, SET_ASIDE):
            return request, "The Work record has no verified inquiry result to read back.", False
        return None

    seen = await asyncio.to_thread(observed)
    if seen is None:
        return None
    request, summary, complete = seen
    record_turn_work_subjects((subject,), observed=True)
    record_turn_work_status(subject, said, summary)
    if not (summary := turn_work_status_summary(said)):
        return None
    _recorded(said, {"work_id": subject, "stand": request.stands, "result": summary}, request=request, read_only=True)
    return NamedWorkRead(summary, complete)


async def run_bound_work_read(said: str) -> JSONResponse | None:
    """Answer from the owner's retained Work before reading model activations."""
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody, turn_work_subjects
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_questions_put_to_her
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight

    scope, custody = current_shared_past_scope(), current_turn_evidence_custody()
    if (scope is None or scope.principal_surface != "owner" or not scope.principal_id
            or custody is None or custody.session_id != scope.session_id or not custody.admits_current_execution()):
        return None

    def asks_a_question() -> bool:
        return bool(the_questions_put_to_her(said)) and the_acts_asked_of_her(said) == []

    if not await asyncio.to_thread(asks_a_question):
        return None
    answer = await _read_previous_work_finding(said, scope.session_id)
    if answer is None:
        answer = await read_named_work_record(said, session_id=scope.session_id, keep_support=True)
    if not answer or len(subjects := turn_work_subjects()) != 1:
        return None
    status = answer.status
    record_response_path(status, model_generation=False)
    await chat_preflight._log_exchange(
        said, answer.summary, session_id=scope.session_id,
        exchange_metadata={"work_subject_id": subjects[0]}, record_experience=False,
    )
    return JSONResponse({
        "response": answer.summary, "status": status, "response_confidence": "observed" if answer.complete else "scoped",
        "live_turn_contract": {
            "response_authority_kind": "work_record_serialization",
            "response_authority_proven": True,
            "semantic_completion_satisfied": answer.complete,
            "model_generation_used": False,
        },
    })


async def take_up_what_is_asked(
    said: str, *, session_id: str, typed: str, attachments: Sequence[str] = (),
    on_admitted: Callable[[str], None] | None = None,
) -> bool:
    """Take up work only where the current turn contains words supplied as the speaker's own."""
    if not typed.strip():
        return False
    if _his(typed):
        from interface.routes.chat_work_beside import end_if_asked

        if stopped := await end_if_asked(typed):
            _recorded(said, {"stopped_now": stopped, "because": "they asked for it"})
            return True
    from core.language.action_authority import action_source

    if not action_source(typed).allows(0, len(typed)):
        return False
    asked = this_turn()
    if asked is None or asked.said != said or asked.effect == "retained_board":
        return False
    try:
        return await _take_up(
            asked, said, session_id=session_id, attachments=[str(a) for a in attachments],
            his=_his(typed), typed=typed, on_admitted=on_admitted,
        )
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("carrying_out", exc, severity="warning", action="what this turn asked for was not begun")
        return False


def _his(typed: str) -> bool:
    """Whether what was typed of this turn is the owner's. With nothing typed, and all of it pasted or quoted, it is
    somebody else's to ask."""
    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking

    return bool(typed.strip()) and the_owner_is_speaking()


async def _take_up(
    asked: Asked, said: str, *, session_id: str, attachments: list[str], his: bool,
    typed: str = "", on_admitted: Callable[[str], None] | None = None,
) -> bool:
    from core.runtime.watched_goal import read_named_continuation

    if await asyncio.to_thread(read_named_continuation, said) is not None:
        # The recognized undertaking owns continuation even when the work classifier reads this turn as talk.
        return False
    from core.understanding import carrying_out
    from core.understanding.taking_up import settle
    from core.understanding.what_is_meant import confirms_the_previous_act, what_it_goes_on_from

    reading = typed or said
    amendment = ""
    previous_effect = asked.effect
    if asked.effect == "program_changed":
        from core.language.what_she_is_asked_to_do import the_acts_asked_of_her

        acts = await asyncio.to_thread(the_acts_asked_of_her, reading)
        if not acts:
            return False
        if len(acts) == 1:
            amendment, = acts
    work = await owner_work_awareness(amendment or reading, session_id=session_id) if (
        asked.effect == "status" or asked.decision != "talk"
    ) else None
    if asked.effect == "status":
        if work is not None and work.named:
            request = work.named[0].request if len(work.named) == 1 else None
            if request is not None:
                hold(dataclasses.replace(asked, request_id=request.id))
                if reading.strip() == said.strip():
                    # Resolve coverage through the same reader as owner ingress.
                    # A status classification and a project name do not prove
                    # that the aggregate record answers every requested detail.
                    return await read_named_work_record(said, session_id=session_id, keep_support=True) is not None
            _recorded(said, {"named_work": [item.evidence(details=True) for item in work.named[:4]],
                             "matched_records": len(work.named), "complete_answer": False},
                      request=request, read_only=True)
            return False
    ledger = get_requests_of_her()
    exchange = await _the_exchange_before(session_id, said)
    before = [str(exchange.get("user") or "")] if exchange else []
    about, left = await _what_it_is_about(said, session_id, exchange)
    stopped_at = await asyncio.to_thread(_hers_stopped_at)
    elsewhere = asked.effect == "resume" and asked.decision != "talk" and await asyncio.to_thread(_stands_in_a_program_here, reading)
    settled = settle(asked, ledger, conversation=session_id, before=before, hers_stopped_at=stopped_at, about=about, left=left,
                     in_a_program_here=elsewhere)
    asked = settled.asked
    hold(asked)
    if settled.what == "ambiguous":
        _recorded(said, {"work_subject_ambiguous": [item.evidence(details=True) for item in work.named[:4]]
                         if work is not None else [],
                         "matched_records": len(about)}, read_only=True)
        return True
    if previous_effect == "resume" and settled.request is not None and settled.request not in about:
        return False
    if (settled.what == "unbound_change" or (asked.effect == "program_changed" and previous_effect != "resume"
            and (not amendment or work is None or len(work.named) != 1
                 or work.named[0].request is not settled.request))):
        _recorded(said, {"work_change_pending": "Which project should I change, and what change should I make?"},
                  read_only=True)
        return True
    ledger.gave(session_id, said, attachments)
    _offers_wait(ledger.of(session_id), taken=settled.request)
    clarification = _delivered_clarification(settled.request, exchange) if previous_effect == "resume" else None
    # What a turn does for itself is carried out as work only where its own words do not say what is wanted.
    meant, by_the_turn = None, settled.request is None and asked.effect in carrying_out.BY_THE_TURN
    if settled.request is None and not by_the_turn and how_long_the_asker_waits() is not None:
        # They wait for this reply. Work done after it is told where they are not looking, so the turn answers.
        return False
    if by_the_turn:
        meant = await asyncio.to_thread(what_it_goes_on_from, said, await _the_turns_before(session_id, said))
        if asked.acts and (meant is None or not await asyncio.to_thread(confirms_the_previous_act, typed, meant)):
            return False
    if asked.decision == "ask_first" and asked.effect in carrying_out.carriers() and clarification is None and (meant is not None or not by_the_turn):
        # Not sure it was asked for: asked, and held open, so that a yes begins it.
        request = settled.request if settled.request is not None and settled.request.stands == ASKED else ledger.asked(
            said, effect=asked.effect, conversation=session_id, materials=attachments or ledger.given(session_id, with_words=before))
        request.stands = ASKED
        _means(request, meant, his=his)
        ask = request.ask(f"Should I go ahead with that: {_short(request.what)}?", about="wanted")
        hold(dataclasses.replace(asked, request_id=request.id))
        _is_about(request)
        await ledger.keep()
        if on_admitted is not None:
            on_admitted(request.id)
        _recorded(said, {"begun": False, "held_open_until_they_answer": ask.words, "could_be_asked_for": BY_NAME[asked.effect].met,
                         "sure_it_was_asked_for": round(asked.asking, 2)})
        return True
    if clarification is not None and asked.acts:
        clarification.answer = reading
    if not asked.acts:
        return False
    if settled.what == "how_it_stands" and settled.request is not None:
        hold(dataclasses.replace(asked, request_id=settled.request.id))
        _is_about(settled.request)
        _recorded(said, {"how_it_stands": the_message(settled.request), **_as_it_goes(settled.request)},
                  request=settled.request, read_only=True)
        return True
    if asked.effect not in carrying_out.carriers() or (by_the_turn and meant is None):
        return False
    request = settled.request
    # What they gave with it; for a document, the one last given, and for the rest, what came with the turn before.
    materials = attachments or ledger.given(session_id, with_words=None if asked.effect == "document_read" else before)
    if asked.effect == "document_read" and request is None and not await _is_long(materials, said):
        return False  # it is whole in the turn already, or there is none: the turn answers
    more = ""
    if request is None:
        request = ledger.asked(said, effect=asked.effect, conversation=session_id, materials=materials)
        _means(request, meant, his=his)
    else:
        if amendment and asked.effect == "program_changed":
            more = amendment
        elif ((clarification is not None and clarification.about != "wanted")
              or (previous_effect != "resume" and request in about)):
            more = reading
        if more:
            _given_more(request, more, attachments)
        if asked.effect == "program_changed":
            request.effect = "program_changed"
    hold(dataclasses.replace(asked, request_id=request.id))
    _is_about(request)
    await ledger.keep()
    if carrying_out.is_under_way(request):
        work = get_workbench().get(request.id)
        if work is not None and more:
            work.say(more)
        _recorded(said, {"under_way": the_message(request), **_as_it_goes(request)}, request=request)
        return True
    from core.skills.screen_pursuit import _tell

    begun = carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them, wait_for_reply=True)
    if begun and his:
        from core.runtime.chat_delivery_progress import current_chat_delivery_record

        scope = current_shared_past_scope()
        delivery = current_chat_delivery_record()
        if scope is not None and scope.principal_surface == "owner" and scope.session_id == session_id and delivery is not None:
            request.chat_admission = WorkAdmission(
                delivery.identity, delivery.turn_id, delivery.generation, request.admission_basis(),
            )
            await ledger.keep()
    if begun and on_admitted is not None:
        on_admitted(request.id)
    _recorded(said, {"status": "queued" if begun else "not_started", "working_on": _what_is_met(request),
                     "for": request.what, "request_id": request.id,
                     **({"where": "in Work, after this reply", "outcome": "recorded in Work"} if begun else {}),
                     **({"how_it_stood": the_message(request)} if request.tries else {})}, ok=begun, request=request)
    logger.info("Request %s (%s) %s.", request.id, request.effect, "queued" if begun else "not queued")
    return True


def _hers_stopped_at() -> float:
    """When work she was doing last stopped for the person and has not gone on since, or nought: for someone at the
    machine, or to ask them something (interface/routes/chat_desktop_objective.py WAITS_ON_THEM). A turn going on with
    work then goes on with that, not with something asked for days before."""
    from core.state.stopping_and_starting_again import WhyItStopped, latest_resumable

    from core.memory.what_she_was_asked_to_keep import the_owner_is_speaking
    from interface.routes.chat_desktop_objective import _desktop_question_waiting

    board = latest_resumable(WhyItStopped.SOMEONE_CAME) if the_owner_is_speaking() else None
    stopped = (board, _desktop_question_waiting())
    return max((one.at for one in stopped if one is not None), default=0.0)


def _stands_in_a_program_here(said: str) -> bool:
    """Whether what ``said`` asks to go on with is put by it in a program on this machine, read by meaning
    (core/epistemics/where_a_request_is_done.py). Not while she waits on an answer to a question of her own about work at
    the screen: what is said then is most likely that answer, and may name a program."""
    from core.epistemics.where_a_request_is_done import program_it_names
    from interface.routes.chat_desktop_objective import _desktop_question_waiting

    return _desktop_question_waiting() is None and bool(program_it_names(said))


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


def work_delivery_commit(request_id: str) -> Callable[[Mapping[str, Any]], None]:
    """Bind the terminal delivery to the launch or clarification that requested it."""
    from core.runtime.chat_delivery_journal import DeliveryState
    from core.understanding import carrying_out
    from core.utils.task_tracker import get_task_tracker

    ledger = get_requests_of_her()
    request = ledger.get(request_id)
    launch = carrying_out.reply_for(request_id)
    admission = request.chat_admission if request is not None else None
    clarification = request.waits_on() if request is not None else None

    def commit(payload: Mapping[str, Any]) -> None:
        if request is None or request.removed_at or ledger.get(request_id) is not request:
            return
        reply = str(payload.get("response") or "").strip()
        cancelled = payload.get("status") == "cancelled_by_user"
        delivered = bool(reply) and not cancelled and payload.get("delivery_state") == DeliveryState.COMPLETED.value
        held_back = ("The person cancelled the initiating turn before this work started."
                     if cancelled else "The initiating turn ended without a sealed reply.")
        if launch is not None:
            if carrying_out.reply_for(request_id) is not launch or launch.done():
                return
            if admission is not None:
                delivered = (admission == request.chat_admission and request.admission_basis() == admission.basis
                             and admission.accepts_payload(payload, request_id))
                if delivered:
                    request.chat_anchor = admission.chat_anchor(payload)
            if delivered and not request.tries and not request.told:
                request.told = reply[:1600]
            launch.set_result(None if delivered else held_back)
            return

        if (request.stands != ASKED or clarification is None or clarification.about != "wanted"
                or request.waits_on() is not clarification):
            return
        if not delivered:
            request.stands, request.now, request.changed_at = SET_ASIDE, held_back, time.time()
            get_task_tracker().create_task(ledger.keep(), name=f"request.held.{request.id}")
        elif _clarification_text(clarification) != reply:
            get_task_tracker().create_task(ask_them(request, clarification), name=f"request.asks.{request.id}")

    return commit


def work_admission_for_reply(request_id: str) -> dict[str, str] | None:
    """Project an admitted Work record from the same delivery generation."""
    from core.runtime.chat_delivery_progress import current_chat_delivery_record
    from core.understanding.carrying_out import reply_for

    delivery = current_chat_delivery_record()
    request = get_requests_of_her().get(request_id)
    launch = reply_for(request_id)
    if delivery is None or request is None or request.removed_at or launch is None or launch.done():
        return None
    admission = request.chat_admission
    if (admission is None or admission.identity != delivery.identity or admission.turn_id != delivery.turn_id
            or admission.generation != delivery.generation or admission.basis != request.admission_basis()):
        return None
    return admission.marker(request_id)


async def ask_them(request: Request, ask: Ask) -> None:
    """Deliver the work owner's pending clarification without changing its terms."""
    if request.removed_at or request.waits_on() is not ask:
        return
    await get_requests_of_her().keep()
    await _show_in_its_conversation(_clarification_text(ask), request)
    logger.info("She asked of request %s: %s", request.id, ask.words[:160])


def _clarification_text(ask: Ask) -> str:
    words = ask.words if ask.words.endswith("?") else f"{ask.words.rstrip('.')}?"
    if ask.goes_with:
        words += f" Until you say, I'm going on with {ask.goes_with.rstrip('.')}."
    return words


def typed_by_them(body: Any) -> str:
    """Project the speaker's own text using the reported paste spans and blockquotes."""
    message = str(body.message or "")
    pasted = getattr(body, "pasted", None) or ()
    if any(not 0 <= start < end <= len(message) for start, end in pasted):
        return ""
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
    last = [row for row in seen["happened"] if row["what"] in {"step", "says", "tried", "trouble", "investigated"}][-5:]
    told = [row.get("title") or row.get("words") or row.get("why") or (f"{row.get('asked', '')} {row.get('found', '')}".strip()) for row in last]
    for row in reversed(last):
        if row["what"] == "tried":
            failing = [r["name"] for r in row["results"] if r["ok"] is False and r.get("measured") is not False]
            unchecked = [r["name"] for r in row["results"] if r.get("measured") is False]
            if failing:
                told.append("failing now: " + "; ".join(failing)[:400])
            if unchecked:
                told.append("still unchecked: " + "; ".join(unchecked)[:400])
            break
    return {"doing_now": seen["now"].get("what") or "", "waiting": seen["stalled"], "lately": [t for t in told if t]}


async def said_to_work(work_id: str, words: str) -> str:
    """Something said to a work: heard by it where it is going, and the request taken up again with it where it is not."""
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
    from core.making.which_kind import PROGRAM_TYPE, program_type_answer

    if (question := request.waits_on()) is not None and question.about == PROGRAM_TYPE and request.effect == "program":
        kind = program_type_answer(words, preview=request.experiment)
        if kind is None:
            return "program_type_required"
        question.answer = words
    request.added.append(words)
    await ledger.keep()
    if request.removed_at:
        return "no such request"
    if work is not None and carrying_out.is_under_way(request):
        work.say(words)
        return "heard"
    if request.user_held or (work is not None and work.state == "held"):
        return "kept while held"
    if request.effect == "program" and request.made.get("page") and not request.experiment:
        request.effect = "program_changed"
    return _start_from_work_panel(request, words)


async def gone_on_with(work_id: str) -> str:
    """A request whose program does not hold all its checks yet, taken up again as it was, with no words added: what is made
    is mended, and nothing new is asked of it. Words said to a work are taken as more of what was asked, and became rules of
    the program; LIVE 28 November 2026 "could you finish it, so that everything in it works" was a rule of two programs, and
    the check written for it failed in both."""
    from core.making.which_kind import PROGRAM_TYPE
    from core.understanding import carrying_out

    ledger = get_requests_of_her()
    request = ledger.get(work_id)
    if request is None or request.removed_at:
        return "no such request"
    if carrying_out.is_under_way(request):
        return "under way"
    if request.user_held or ((work := get_workbench().get(work_id)) is not None and work.state == "held"):
        return "held"
    if not request.can_resume_admission(explicit=True):
        return "waiting for the runtime"
    if (question := request.waits_on()) is not None and question.about == PROGRAM_TYPE:
        return question.words
    words = "Resume this work." if request.deferred_until is not None else "Go on with it, until every check of it holds."
    return _start_from_work_panel(request, words)


def _start_from_work_panel(request: Request, words: str) -> str:
    from core.skills.screen_pursuit import _tell
    from core.understanding import carrying_out

    if not carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them):
        return "not begun"
    if (work := get_workbench().get(request.id)) is not None:
        work.happened("said", words=words)
    return "taken up again"


def resume_held_work(request: Request) -> bool:
    """Resume the same saved request after the owner releases its hold."""
    from core.skills.screen_pursuit import _tell
    from core.understanding import carrying_out

    return carrying_out.begin(request, tell=_tell, told=tell_what_it_came_to, asks=ask_them)


async def tell_what_it_came_to(request: Request) -> None:
    """Deliver the recorded result to a conversation currently about the work."""
    from core.conversation.generated_images import image_metadata
    from core.runtime.tool_result_contracts import literal_tool_output
    from core.understanding.carriers.turning_to_herself import SAYS
    from core.understanding.steps_of_a_promise import completed_steps

    if request.deferred_until is not None:
        return
    message = the_message(request)
    steps = tuple(completed_steps(request.steps)) if (
        request.his and request.conversation != HERSELF and request.stands in {MET, PARTLY}
    ) else ()
    if steps and not request.made.get("told"):
        # Only the owner can receive the checked steps, and only in the
        # matching Work exchange. Keep the text out of general grounding.
        outputs = "\n\n".join(step.says for step in steps if step.says)
        if outputs:
            literal = outputs if len(outputs) <= SAYS else f"{outputs[:SAYS]}…"
            message += f"\n\n{literal_tool_output(literal)}"
    attempt = request.tries[-1] if request.tries else None
    remark_id = ""
    pictures = {}
    if attempt is not None:
        if request.chat_anchor:
            pictures = image_metadata([step.generated_image for step in steps if step.way == "image_gen"])
        # Preserve historical text-only occurrence IDs.
        parts = [request.id, dataclasses.asdict(attempt), message]
        if pictures:
            parts.append(pictures)
        occurrence = json.dumps(parts, ensure_ascii=False, sort_keys=True)
        remark_id = sha256(occurrence.encode()).hexdigest()[:32]
    await _show_in_its_conversation(message, request, completion_id=remark_id, **pictures)


def the_message(request: Request) -> str:
    """Project the work outcome without repeating its input or diagnostic history."""
    deliverable = str(request.made.get("told") or "").strip()
    matches = sum(part.stands == "met" for part in request.parts)
    if request.effect == "found":
        noun = "match" if matches == 1 else "matches"
        if request.stands == MET:
            body = f"I found {matches} {noun}."
        elif request.stands == PARTLY:
            body = f"I found {matches} {noun}. I couldn’t confirm the rest."
        else:
            body = "I couldn’t confirm a match that meets every requirement."
        return f"{body}\n\n{deliverable}" if deliverable else body
    title = _short(request.project_name or request.said)
    status = {MET: "Completed and checked.", PARTLY: "Partly complete."}.get(request.stands, "Still unresolved.")
    lines = [f"**{title}**", status]
    if request.parts:
        lines.append(f"{matches} of {len(request.parts)} requirements met.")
    if request.effect in {"program", "program_changed"}:
        artifact = next((request.made[key] for key in ("in Desktop", "app", "page") if request.made.get(key)), "")
        if artifact:
            lines.append(f"Saved at `{artifact}`.")
    if deliverable:
        lines.append(deliverable)
    return "\n\n".join(lines)


async def _show_in_its_conversation(
    message: str, request: Request, *, completion_id: str = "", generated_images: list[str] | None = None,
) -> None:
    """Keep Work in its own record when the desktop conversation has another subject."""
    from core.conversation.said_unasked import desk_remark_is_current, new_remark_id, prepare_desk_remark, she_said_unasked
    from core.conversation.sitting import bind_desk_conversation, current_desk_conversation
    from core.runtime.service_access import resolve_orchestrator

    conversation = current_desk_conversation()
    if request.removed_at:
        return
    message = prepare_desk_remark(message)
    if not message:
        return
    anchor = request.chat_anchor if completion_id else None
    pictures = {}
    at_work = (conversation is not None and conversation.work_subject_id == request.id
               and request.conversation in {line_of(conversation.session_id), HERSELF})
    if anchor is not None:
        from core.conversation.generated_images import image_metadata
        from interface.routes.chat_unasked import keep_work_result

        pictures = image_metadata(generated_images)
        if not await keep_work_result(anchor, request.id, message, completion_id, **pictures):
            return
        if (not at_work or conversation is None or anchor.session_id != conversation.session_id
                or anchor.exchange_id != conversation.exchange_id or not anchor.belongs_to(conversation.principal)):
            return
    elif not at_work or conversation is None:
        return
    orchestrator = resolve_orchestrator()
    publish = getattr(orchestrator, "_publish_telemetry", None) if orchestrator else None
    remark_id = completion_id or new_remark_id()
    with bind_desk_conversation(conversation):
        if not completion_id and (publish is None or not desk_remark_is_current(
            conversation.exchange_id, work_subject_id=request.id,
        )):
            return
        kept = anchor is not None or await she_said_unasked(message, origin=ORIGIN, remark_id=remark_id)
        if (not kept or publish is None or request.removed_at
                or not desk_remark_is_current(conversation.exchange_id, work_subject_id=request.id)):
            return
        publish({"type": "aura_message", "message": message,
                 "metadata": {"work_asked_for": request.id, "stands": request.stands, **pictures,
                              "transcript_remark_id": remark_id, "transcript_exchange_id": conversation.exchange_id}})
