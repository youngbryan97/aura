from __future__ import annotations

import asyncio
import json
import logging
import time
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from core.conversation.runtime_notice import is_the_runtimes_notice
from core.kernel.bridge import Phase
from core.phases.dialogue_policy import validate_dialogue_response
from core.phases.response_contract import ResponseContract
from core.runtime.background_policy import background_activity_allowed
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.runtime_settings import get_runtime_setting
from core.runtime.service_access import resolve_orchestrator
from core.state.aura_state import AuraState
from core.verify.turn_receipt import timed_as

if TYPE_CHECKING:
    from core.conversation.our_shared_past import SharedPastScope
    from core.kernel.aura_kernel import AuraKernel

logger = logging.getLogger("Aura.LearningPhase")

_LEARNING_RECOVERABLE_ERRORS = (ImportError, AttributeError, RuntimeError, TypeError, ValueError)


def _ensure_response_modifiers(state: AuraState) -> dict[str, Any]:
    modifiers = getattr(state, "response_modifiers", None)
    if modifiers is None:
        state.response_modifiers = {}
        modifiers = state.response_modifiers
    return modifiers


def _mark_learning_degraded(
    state: AuraState,
    *,
    stage: str,
    error: BaseException,
    action: str,
) -> None:
    modifiers = _ensure_response_modifiers(state)
    marker = modifiers.setdefault(
        "learning_phase",
        {
            "status": "degraded",
            "failures": [],
        },
    )
    marker["status"] = "degraded"
    failures = marker.setdefault("failures", [])
    failures.append(
        {
            "stage": stage,
            "error_type": type(error).__name__,
            "action": action,
            "at": time.time(),
        }
    )
    del failures[:-8]
    modifiers["learning_phase_degraded"] = True

    health = getattr(state, "health", None)
    if isinstance(health, dict):
        health["learning_phase"] = {
            "status": "degraded",
            "stage": stage,
            "last_error_type": type(error).__name__,
            "action": action,
            "at": time.time(),
        }


def _record_learning_degradation(
    error: BaseException,
    *,
    stage: str,
    action: str,
    state: AuraState | None = None,
    severity: Severity = "warning",
) -> None:
    record_degradation(
        "learning_phase",
        error,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        extra={
            "stage": stage,
            "repair_requested": True,
        },
    )
    if state is not None:
        _mark_learning_degraded(state, stage=stage, error=error, action=action)


def _recall_her_talk() -> int:
    """Give her record of what she has met the conversations she already had.

    A subject stands out against what she has talked about before, and on the
    day that record is first kept it has nothing behind it. Her stored turns
    are that history. Read once, off the loop, when the record has none.
    """
    import sqlite3

    from core.conation.what_she_wants import get_what_she_wants
    from core.conversation.persistence import get_persistence

    talk = get_what_she_wants().talk
    if talk.talked_before():
        return 0
    try:
        stored = get_persistence().get_recent_history(limit=4096, include_work_notices=False, for_recall=True)
    except (sqlite3.Error, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        _record_learning_degradation(
            exc,
            stage="recall_her_talk",
            action="left her record without her earlier conversations; new subjects stand out only against later ones",
        )
        return 0
    # Adjacent rows may belong to different sessions, or to requests whose
    # replies completed out of order. Use the transcript's exchange identity.
    pairs: dict[tuple[str, str], list[tuple[int, str, str]]] = {}
    for position, turn in enumerate(stored):
        role = str(turn.get("role") or "")
        cid, _, slot = str(turn.get("cid") or "").rpartition(":")
        session = str(turn.get("session_id") or "")
        if session and cid and role == slot and role in {"user", "aura"}:
            pairs.setdefault((session, cid), []).append((position, role, str(turn.get("content") or "")))
    completed: list[tuple[int, str, str]] = []
    for pair in pairs.values():
        if len(pair) != 2:
            continue
        (_, first, heard), (position, last, answered) = pair
        if first == "user" and last == "aura" and heard and answered and not is_the_runtimes_notice(answered):
            completed.append((position, heard, answered))
    exchanges = [(heard, answered) for _, heard, answered in sorted(completed)]
    return talk.remember_talk(exchanges, only_if_empty=True)


#: The exchange handed over last, so that none is handed over twice.
_HANDED_OVER: dict[str, tuple[Any, ...] | None] = {"exchange": None}


def _said_this_turn(state: AuraState) -> list[str]:
    """What the last person to speak said and what she answered, once each.

    A turn is read every tick, and the same exchange is still the newest one
    on the ticks after it. It is handed over on the first of them only, so an
    exchange is counted once in what her later ones are set against.
    """
    cognition = getattr(state, "cognition", None)
    heard = answered = ""
    question_at = reply_at = None
    # The newest thing somebody said, and what she said after it. Her answer
    # is in working memory before it is committed as her last response.
    for entry in list(getattr(cognition, "working_memory", []) or []):
        if not isinstance(entry, dict):
            continue
        content = str(entry.get("content", "") or "")
        role = str(entry.get("role", "")).lower()
        if role == "user":
            heard, answered = content, ""
            question_at, reply_at = entry.get("timestamp"), None
        elif role in {"assistant", "aura"} and heard and content and not is_the_runtimes_notice(content):
            answered = content
            reply_at = entry.get("timestamp")
    exchange = (question_at, reply_at, heard, answered)
    if not heard or exchange == _HANDED_OVER["exchange"]:
        return []
    _HANDED_OVER["exchange"] = exchange
    return [heard, answered]


def _with_the_person(about: list[str], person: str, sent_from: str) -> list[str]:
    """A turn somebody sent has that person in it, named or not.

    The loop that serves chat does not pass through the door that names her
    partner, so a turn a person sent read as time she spent alone and nobody
    could come to matter to her. Somebody who was not identified is whoever
    writes to her from that place.
    """
    if not sent_from:
        return about
    who = f"person:{person.strip() or 'someone at ' + sent_from}"
    kept = [key for key in about if key != "self" and not key.startswith("person:")]
    return [who, *kept]


#: Her last read of each person's distress, to set the next against.
_THEIR_DISTRESS: dict[tuple[str, str], tuple[float, float]] = {}


async def _how_they_are_reaches_her(who: str) -> None:
    """Her read of the person's distress against her last read of it is how they are faring.

    Falling distress is them doing better and rising is worse; the read is a
    posterior from the channels she has of them, never a word list
    (core/interiority/other_minds.py). What she feels of it is her stake in
    them, and with no stake it is news (core/conation/what_she_cares_about.py).
    """
    from core.conation.what_she_wants import load_what_she_wants
    from core.container import ServiceContainer
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    if scope is None:
        return
    key = (scope.session_id, scope.principal_id, scope.principal_surface, scope.exchange_id)
    if not all(key) or who != f"person:{scope.principal_id}":
        return
    read = getattr(ServiceContainer.peek("interiority", default=None), "appraisal_of_exchange", None)
    other = read(key) if callable(read) else None
    distress = getattr(other, "distress", None)
    if distress is None or not distress.present:
        return
    now = max(0.0, min(1.0, float(distress.value) * float(distress.confidence)))
    person = (scope.principal_surface, who)
    before = _THEIR_DISTRESS.get(person)
    if before is not None and other.at <= before[0]:
        return
    _THEIR_DISTRESS[person] = other.at, now
    if before is not None and now != before[1]:
        record = await load_what_she_wants()
        await asyncio.to_thread(record.care.fared, who, before[1] - now)


@timed_as("turn_learning")
async def read_what_the_turn_was_worth(
    state: AuraState, *, person: str = "", sent_from: str = "", exchange: tuple[str, ...] | None = None,
) -> None:
    """Read the turn that just ended against what she expected, and teach by it.

    Its own function because the rest of this phase waits for a background
    tick and this cannot. The phase is skipped on every tick somebody is
    waiting on, so while the reading lived inside it no turn she spent with a
    person was ever read: live, 10 to 13 October, 22 of her 500 choices were
    appraised. The kernel calls this on those ticks in the phase's place
    (core/kernel/aura_kernel_lifecycle.py).
    """
    try:
        from core.affect.what_it_was_worth import (
            broadcast,
            disabled,
            read_turn,
            teach_connections,
        )

        if not disabled():
            started = time.monotonic()
            reading = read_turn(state)
            direction = broadcast(reading)
            lessons = await asyncio.to_thread(teach_connections, reading)
            # And what she holds in mind settles on what the turn was worth.
            # See memory_retrieval.settle_on_what_it_was_worth.
            from core.phases.memory_retrieval import settle_on_what_it_was_worth

            settle_on_what_it_was_worth(state, reading=reading)
            # And what it leaves her to work on. See core/soma/reserve.py.
            from core.affect.what_it_was_worth import dose
            from core.soma.reserve import get_reserve_ledger

            if reading.measured:
                get_reserve_ledger().charge(dose(reading))
            _ensure_response_modifiers(state)["worth"] = {
                **reading.as_dict(),
                "sent": direction,
                "taught": sorted(lessons),
            }
            # And what it was worth is what the things in it were worth:
            # her likes, dislikes and wants are read off this record.
            # See core/conation/what_she_wants.py.
            from core.conation.what_she_wants import load_what_she_wants
            taught_at = time.monotonic()
            record = await load_what_she_wants()
            await asyncio.to_thread(_recall_her_talk)
            loaded_at = time.monotonic()
            from core.conversation.our_shared_past import current_shared_past_scope

            scope = current_shared_past_scope()
            conversation = None
            if scope is not None and all((scope.session_id, scope.principal_id, scope.principal_surface, scope.exchange_id)):
                identity = json.dumps((scope.session_id, scope.principal_id, scope.principal_surface))
                conversation = sha256(identity.encode()).hexdigest(), scope.admitted_at
            interlocutor = scope.principal_id if scope is not None and scope.principal_id else person
            markers = getattr(getattr(state, "affect", None), "markers", None) or {}
            # The phase's unscoped affect markers can include another activity.
            # A bound exchange gets its people from admission and its subjects from its text.
            present = list((markers.get("feelings_about") or {}).get("present") or []) if conversation is None else []
            about = _with_the_person(present, interlocutor, sent_from)
            if sent_from and about:
                # She is in a conversation with them from here until she is
                # free again; the turns between their messages are part of it.
                who = about[0]
                await asyncio.to_thread(
                    record.started, who, "conversation", label=who.split(":", 1)[1],
                    defer_persistence=True,
                )
            said = _said_this_turn(state) if exchange is None else list(exchange)
            if conversation is not None and scope.delivered_appraisal and said:
                from core.conversation.turn_evidence_custody import current_turn_evidence_custody

                custody = current_turn_evidence_custody()
                if custody is not None and custody.record_exchange_appraisal({
                    "admitted_at": scope.admitted_at,
                    "reply_sha256": sha256((said[1] if len(said) > 1 else "").encode()).hexdigest(),
                    "reading": reading.as_dict(),
                }):
                    if about and len(said) > 1:
                        await _how_they_are_reaches_her(about[0])
                    return
            relationship_at = await _read_the_exchange(record, about, reading, said, conversation,
                                                       defer_persistence=bool(sent_from))
            finished = time.monotonic()
            if sent_from and finished - started >= 1:
                logger.info(
                    "Foreground turn learning timing: teaching=%.3fs history=%.3fs relationship=%.3fs exchange=%.3fs",
                    taught_at - started, loaded_at - taught_at, relationship_at - loaded_at,
                    finished - relationship_at,
                )
    except _LEARNING_RECOVERABLE_ERRORS as e:
        _record_learning_degradation(
            e,
            stage="worth",
            action="left this turn's payoff unread; her chemistry and connections were not taught by it",
            state=state,
        )


async def _read_the_exchange(
    record: Any, about: list[str], reading: Any, said: list[str], conversation: tuple[str, float] | None,
    *, defer_persistence: bool = False, operation_id: str = "", delivered_at: float | None = None,
) -> float:
    from core.conation.what_she_wants import read_turn as met_this_turn

    # Whoever the turn was with, named by the door it came through or
    # by her own reading of who was in it. A turn through the kernel
    # arrives with no place on it.
    who = next((key for key in about if key.startswith("person:")), "")
    if who and len(said) > 1 and (not operation_id or not record.read_exchange_already(operation_id)):
        if not operation_id:
            await _how_they_are_reaches_her(who)
        # Her turn in whatever she and they are doing together.
        from core.together.taking_it_up import get_taking_it_up

        if not operation_id:
            await asyncio.to_thread(get_taking_it_up().she_said, said[1], who=who)
        elif conversation is not None and delivered_at is not None:
            await asyncio.to_thread(
                get_taking_it_up().she_said, said[1], who=who, admitted_at=conversation[1], at=delivered_at,
            )
    relationship_at = time.monotonic()
    # Off the loop, as her other reads of this record are: it held her loop 225 ms under its lock, live
    # 13 November 2026 (lockdep).
    await asyncio.to_thread(
        met_this_turn, about, reading, record, said=said, conversation=conversation,
        defer_persistence=defer_persistence, operation_id=operation_id,
    )
    return relationship_at


async def read_delivered_exchange(
    scope: SharedPastScope, operation_id: str, words: tuple[str, str], appraisal: dict[str, Any],
) -> None:
    """Associate the turn's payoff with the transcript revision delivered to its principal."""
    from core.affect.what_it_was_worth import Worth
    from core.conation.what_she_wants import load_what_she_wants

    identity = json.dumps((scope.session_id, scope.principal_id, scope.principal_surface))
    conversation = sha256(identity.encode()).hexdigest(), float(appraisal["admitted_at"])
    record = await load_what_she_wants()
    try:
        reading = Worth(**appraisal["reading"])
    except (TypeError, KeyError) as exc:
        record_degradation("learning_phase.appraisal", exc, action="read the delivered words without a payoff")
        reading = None
    delivered_at = appraisal.get("delivered_at")
    if (reading is not None and reading.measured is True and type(delivered_at) in (int, float)
            and scope.session_id and scope.principal_id and scope.principal_surface and scope.exchange_id
            and appraisal.get("reply_sha256") == sha256(words[1].encode()).hexdigest()):
        from core.consciousness.closed_loop import notify_closed_loop_delivery

        notify_closed_loop_delivery(operation_id, delivered_at, reading.worth)
    about = [f"person:{scope.principal_id}"]
    await _read_the_exchange(
        record, about, reading, list(words), conversation, operation_id=operation_id,
        delivered_at=delivered_at,
    )


class LearningPhase(Phase):
    """
    Post-response learning phase.

    Detects follow-up and confusion signals from working memory,
    then records the interaction into LiveLearner for quality scoring.
    """

    def __init__(self, kernel: AuraKernel):
        super().__init__(kernel)
        self._learner = None  # Lazy-loaded

    def _get_learner(self):
        if self._learner is None:
            try:
                from core.learning.live_learner import get_live_learner

                self._learner = get_live_learner()
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_learning_degradation(
                    e,
                    stage="learner_load",
                    action="disabled live learner for this tick; lazy load will retry on next learning phase",
                )
                logger.debug("LearningPhase: could not load learner: %s", e)
        return self._learner

    async def execute(self, state: AuraState, objective: str | None = None, **kwargs) -> AuraState:
        # What the turn was worth to her against what she expected, read before
        # anything below can return early: a turn with no reply still paid or
        # cost her something. See core/affect/what_it_was_worth.py.
        await read_what_the_turn_was_worth(state)

        # ISSUE-88: Self-Modification Awareness
        has_mod = False
        if hasattr(state.cognition, "modifiers") and state.cognition.modifiers:
            if "self_modification" in state.cognition.modifiers:
                has_mod = True
                logger.info(
                    "SelfModification: Awareness triggered. Preserving modification context."
                )

        # Memory Consolidation Logic
        # Skip if response is too short and no modification occurred
        if not has_mod and len(state.cognition.last_response or "") < 10:
            return state

        # Run standard learning + cross-domain synthesis
        try:
            state = await self._perform_standard_learning(state, objective or "")
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            _record_learning_degradation(
                e,
                stage="standard_learning",
                action="preserved response state and continued to cross-domain/follow-up learning",
                state=state,
            )
            logger.debug("LearningPhase: standard learning failed: %s", e)

        try:
            state = await self._map_cross_domain(state, objective or "")
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            _record_learning_degradation(
                e,
                stage="cross_domain_mapping",
                action="skipped cross-domain synthesis for this tick; foreground response state preserved",
                state=state,
            )
            logger.debug("LearningPhase: cross-domain mapping failed: %s", e)

        try:
            await self._wire_conversation_learning(state, objective or "")
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            _record_learning_degradation(
                e,
                stage="conversation_learning",
                action="skipped conversation enrichment/distillation for this tick after response delivery",
                state=state,
            )
            logger.debug("LearningPhase: follow-up wiring failed: %s", e)

        return state

    async def _perform_standard_learning(self, state: AuraState, objective: str) -> AuraState:
        learner = self._get_learner()
        if learner is None:
            return state
        response = state.cognition.last_response
        # The runtime's notice is not a reply of hers to learn from (core/conversation/runtime_notice.py).
        if not response or is_the_runtimes_notice(response):
            return state

        try:
            # ISSUE-94: Affective Memory synchronization
            affect_data = {
                "valence": state.affect.valence,
                "arousal": state.affect.arousal,
                "dominant": state.affect.dominant_emotion,
            }
            score = learner.record_tick(
                state=state,
                user_input=objective,
                response=response,
                affect=affect_data,  # Sync emotional context
                origin=str(getattr(state.cognition, "current_origin", "") or ""),
            )
            if score:
                if not hasattr(state, "response_modifiers") or state.response_modifiers is None:
                    state.response_modifiers = {}
                state.response_modifiers["learning_score"] = round(score.raw_score, 3)
                state.response_modifiers["affective_sync"] = True
        except (RuntimeError, AttributeError, TypeError) as e:
            _record_learning_degradation(
                e,
                stage="learner_record_tick",
                action="kept response state and left learning_score unchanged for this tick",
                state=state,
            )
            logger.debug("LearningPhase: record failed: %s", e)
        return state

    async def _map_cross_domain(self, state: AuraState, objective: str) -> AuraState:
        """[AGI Seed] Relates current objective to distant knowledge domains."""
        curiosity = getattr(state.affect, "curiosity", 0.5)
        if curiosity > 0.8:
            try:

                orch = resolve_orchestrator()
            except (ImportError, AttributeError, RuntimeError) as exc:
                _record_learning_degradation(
                    exc,
                    stage="cross_domain_orchestrator_lookup",
                    action="evaluated curiosity without orchestrator context; background synthesis remains disabled",
                    state=state,
                )
                orch = None
            try:
                allowed = background_activity_allowed(
                    orch,
                    min_idle_seconds=1200.0,
                    max_memory_percent=78.0,
                    max_failure_pressure=0.08,
                    require_conversation_ready=False,
                )
            except _LEARNING_RECOVERABLE_ERRORS as exc:
                _record_learning_degradation(
                    exc,
                    stage="cross_domain_background_gate",
                    action="blocked cross-domain synthesis because background safety gate failed closed",
                    state=state,
                )
                return state
            if not allowed:
                return state
            logger.info("[AGI] High curiosity: Generating cross-domain synthesis...")
            state.cognition.pending_intents.append(
                {
                    "type": "cross_domain_synthesis",
                    "trigger": objective,
                    "curiosity_level": curiosity,
                }
            )
        return state

    async def _trigger_autotelic_curiosity(self, state: AuraState) -> AuraState:
        """[AGI Seed] Generates a new internal objective based on idle curiosity."""
        logger.info("[AGI] Idle detected. Triggering autotelic exploration.")
        state.cognition.pending_intents.append(
            {
                "type": "autotelic_objective",
                "domain": "UNKNOWN",  # To be filled by ResearchCycle
                "curiosity_vector": state.affect.curiosity,
            }
        )
        return state

    @staticmethod
    def _recent_learning_messages(state: AuraState, limit: int = 8):
        messages = []
        for msg in list(getattr(state.cognition, "working_memory", []) or [])[-limit:]:
            if not isinstance(msg, dict):
                continue
            content = str(msg.get("content", "") or "").strip()
            metadata = msg.get("metadata", {}) or {}
            if not content or msg.get("ephemeral"):
                continue
            if msg.get("role") == "system" and metadata.get("type") != "skill_result":
                continue
            messages.append(dict(msg))
        return messages

    async def _wire_conversation_learning(self, state: AuraState, objective: str) -> None:
        response = str(getattr(state.cognition, "last_response", "") or "").strip()
        if not objective or not response or is_the_runtimes_notice(response):
            return

        from core.container import ServiceContainer

        contract = (
            dict(getattr(state, "response_modifiers", {}) or {}).get("response_contract", {}) or {}
        )
        dialogue_validation = (
            dict(getattr(state, "response_modifiers", {}) or {}).get("dialogue_validation", {})
            or {}
        )
        learning_score = float((state.response_modifiers or {}).get("learning_score", 0.0) or 0.0)
        recent_messages = self._recent_learning_messages(state)
        affect_signature = (
            state.affect.get_cognitive_signature()
            if hasattr(state.affect, "get_cognitive_signature")
            else {}
        )

        auto_enrichment_enabled = bool(
            get_runtime_setting("learning.auto_enrichment_enabled", True)
        )
        if recent_messages and auto_enrichment_enabled:
            try:
                from core.cognition.knowledge_enrichment import get_enricher
                from core.utils.task_tracker import get_task_tracker

                enricher = get_enricher(
                    knowledge_graph=ServiceContainer.get("knowledge_graph", default=None),
                    brain=ServiceContainer.get("cognitive_engine", default=None),
                )
                force = bool(
                    contract.get("requires_search") or contract.get("tool_evidence_available")
                )
                task = get_task_tracker().create_task(
                    enricher.enrich_from_conversation(recent_messages, force=force),
                    name="learning_phase.knowledge_enrichment",
                )
                get_task_tracker().track_task(task)
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_learning_degradation(
                    e,
                    stage="knowledge_enrichment_schedule",
                    action="skipped async knowledge enrichment scheduling; foreground learning continues",
                    state=state,
                )
                logger.debug("LearningPhase: knowledge enrichment scheduling failed: %s", e)
        elif recent_messages:
            _ensure_response_modifiers(state)["knowledge_enrichment"] = {
                "status": "disabled_by_runtime_setting",
                "setting": "learning.auto_enrichment_enabled",
            }

        should_distill = bool(contract.get("requires_search") and not contract.get("tool_evidence_available"))
        if not should_distill and contract:
            try:
                dialogue_contract = ResponseContract(**contract)
                should_distill = not validate_dialogue_response(response, dialogue_contract).ok
            except (RuntimeError, AttributeError, TypeError, ValueError) as _exc:
                _record_learning_degradation(
                    _exc,
                    stage="dialogue_contract_validation",
                    action="left the response unqueued because the dialogue contract could not be evaluated",
                    state=state,
                )
                logger.debug("Suppressed Exception: %s", _exc)
        if should_distill:
            try:
                from core.adaptation.distillation_pipe import get_distillation_pipe

                confidence = max(0.05, min(0.99, learning_score or 0.45))
                await get_distillation_pipe().flag_for_distillation(
                    prompt=objective,
                    local_response=response,
                    confidence=confidence,
                    context={
                        "origin": str(getattr(state.cognition, "current_origin", "") or ""),
                        "learning_score": learning_score,
                        "response_contract": contract,
                        "dialogue_validation": dialogue_validation,
                        "affect_signature": affect_signature,
                    },
                )
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_learning_degradation(
                    e,
                    stage="distillation_flagging",
                    action="left failed sample unqueued for this tick; future failures remain visible in state",
                    state=state,
                )
                logger.debug("LearningPhase: distillation flagging failed: %s", e)
