"""What a turn does to the state on the way in and on the way out, whichever path runs it.

A turn in the desktop runtime enters through `KernelInterface.process`, which
puts the message into working memory and tells the body somebody is there, and
runs through `AuraKernel.tick`, which clears the last turn's leftovers before
the phases and stamps who acted after them. The subject-core campaign runs the
same phases from `core/subject/driver.py` and ran nothing around them. So in
every campaign the partner's message never reached working memory: every
organ that reads the conversation read an empty one, and 109 of 315 columns
stayed constant for all 2,400 turns of the 21 September run, most of them the
readings the song organs write. The last action's source was never stamped, so
four columns of deliberation were constant too.

Each step here was lifted out of the path that already ran it, unchanged, and
that path now calls it. The campaign calls the same functions, so the two
cannot drift apart again. Nothing here writes to disk: persistence, the vault
commit and the trace stay in the tick, because a write that lands in one arm of
a paired intervention and not the other is a difference nothing thought.

Names from `aura_kernel` and `kernel_interface` are imported at call time. Both
modules import this one, and a test that patches a name on either has to reach
the code that reads it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from core.runtime.capability_turn import begin_capability_turn

_APPRAISED = "interior_appraisal"

__all__ = [
    "USER_ORIGINS",
    "admit_message",
    "appraise_beside_the_reply",
    "appraise_the_turn",
    "bind_objective",
    "clear_last_turn",
    "exchange_before",
    "finish_foreground",
    "note_presence",
    "objective_to_bind",
    "stamp_closure",
    "what_they_expressed",
]

#: Origins that mean a person sent the message. Moved here from
#: kernel_interface, which reads it from here.
USER_ORIGINS = frozenset(
    {"user", "voice", "admin", "api", "gui", "ws", "websocket", "direct", "external", "test"}
)


def note_presence(message: str, origin: str, *, conversation_id: str) -> None:
    """Somebody is here: the idle clock, the subcortical stimulus and the taste loop.

    Only for a message a person sent. Each step failing is recorded and the
    turn goes on, as it did in `KernelInterface.process`.
    """
    from core.kernel.kernel_interface import _emit_kernel_fault, resolve_orchestrator

    if origin not in USER_ORIGINS:
        return
    # Update the orchestrator's user-interaction timestamp so idle
    # detectors (substrate decay, sleep triggers, proactive presence)
    # know the user is present. Without this, the kernel path bypasses
    # the orchestrator entirely and the system thinks it's been idle
    # for the entire session.
    try:
        orch = resolve_orchestrator()
        if orch is not None:
            orch._last_user_interaction_time = time.time()
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _emit_kernel_fault(
            exc,
            action="continued kernel processing without orchestrator idle timestamp update",
            severity="warning",
            stage="process.touch_orchestrator",
        )
    # Signal the subcortical core that a stimulus has arrived.
    # This raises arousal, opens the thalamic gate, and restores
    # full mesh/substrate gain for the duration of user interaction.
    try:
        from core.consciousness.subcortical_core import get_subcortical_core

        get_subcortical_core().receive_stimulus(intensity=1.0, source=origin)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _emit_kernel_fault(
            exc,
            action="continued kernel processing without subcortical stimulus side-effect",
            severity="warning",
            stage="process.subcortical_stimulus",
        )
    # Taste loop: read this message as Bryan's reaction to the response we sent
    # last turn, and nudge the personalized TasteModel (inference-time alignment).
    try:
        from core.brain.conversation_outcome import register_reaction

        # Same key the amplifier recorded under, so a reaction is
        # matched to the response it is actually replying to.
        register_reaction(message, conversation_id=conversation_id)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _emit_kernel_fault(
            exc,
            action="continued kernel processing without taste-loop reaction update",
            severity="warning",
            stage="process.taste_reaction",
        )


def observe_the_person(state: Any, person: str, message: str, *, observed_at: float) -> dict[str, Any] | None:
    """What a person's turn tells her about them, before cognition reads it.

    The humour record, the model of the other person, who she is talking to,
    and the observer's note of the turn. Moved here from the orchestrator's
    incoming path, where only the desktop runtime reached it: the subject
    driver's turns came through this door without it, so in every campaign her
    model of the person never learned anyone and nothing keyed to a partner
    moved. Returns the social situation the model built, or None. Each step
    that fails is recorded and the turn goes on.
    """
    import hashlib

    from core.runtime.errors import record_degradation
    from core.runtime.service_access import optional_service

    digest = hashlib.sha256(f"{person}\n{observed_at:.9f}\n{message}".encode("utf-8", errors="replace")).hexdigest()
    humor = optional_service("humor_engine", default=None)
    if humor is not None and hasattr(humor, "record_reaction"):
        try:
            humor.record_reaction(person, message, observed_at)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("social_observation", exc, action="continued the turn without pairing the last joke's reaction")
    social: dict[str, Any] | None = None
    other = optional_service("other_agent_model", default=None)
    if other is not None and hasattr(other, "observe_message"):
        other.observe_message(
            person,
            message,
            hour=time.localtime(observed_at).tm_hour,
            now=observed_at,
            persist=False,
            evidence_digest=digest,
        )
        if hasattr(other, "cognitive_snapshot"):
            social = other.cognitive_snapshot(person, observed_at)
    cognition = getattr(state, "cognition", None)
    if cognition is not None and hasattr(cognition, "current_partner"):
        cognition.current_partner = person
    try:
        observer = optional_service("recursive_tom", default=None)
        if observer is not None:
            if hasattr(observer, "observe_agent"):
                observer.observe_agent(
                    person, kind="conversation_turn", strength=0.8, evidence_digest=digest, observed_at=observed_at
                )
            if isinstance(social, dict):
                social["evidence_digest"] = digest
                social["at"] = observed_at
                if hasattr(observer, "register_interaction"):
                    observer.register_interaction(person, social)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("social_observation", exc, action="continued the turn without the observer's note of it")
    return social


def _first_appraisal_of_this_turn() -> bool:
    """A chat turn that falls back to the orchestrator comes through this door twice. Only the first is a new event."""
    from core.runtime.turn_outcome import AlreadyFinalized, current_turn

    turn = current_turn()
    if turn is None:
        return True
    if any(row["kind"] == _APPRAISED for row in turn.receipts()):
        return False
    try:
        turn.record_receipt(_APPRAISED)
    except AlreadyFinalized:
        pass  # the reply went out first, and what was said still happened to her
    return True


async def appraise_the_turn(person: str, message: str, *, observed_at: float, history: list | None = None) -> None:
    """What a person's turn did, read and landed on the parts of her that feel it.

    Her reader says what they expressed and whether it was to her, that is
    noted in the ledger her appraisal is computed from, and the appraisal's
    effects are delivered. Every path calls this: the chat route and the
    orchestrator's incoming path beside the reply, the subject driver inside the turn. Until 22 December
    2026 the driver appraised a turn nothing had read, so in every campaign
    what somebody said could not matter to her. With no reader or no encoder
    the turn is appraised unread, as it is live.
    """
    from core.interiority.service import get_interiority
    from core.interiority.text_features import a_person_said
    from core.interiority.what_a_turn_did import (
        HER_LAST_ANSWER,
        TASK,
        her_turn_reader,
        note_what_it_did,
        note_who_they_are_to_her,
        read_turn,
    )
    from core.learning.examples_she_meets import a_person_answered
    from core.memory.embedding_runtime import her_query_vector

    if not _first_appraisal_of_this_turn():
        return
    service = get_interiority()
    event = a_person_said(person, message, at=observed_at)
    reader = her_turn_reader()
    if reader is not None:
        request, reply = exchange_before(history or [], message)
        corrected = bool(request and reply and a_person_answered(request, reply, message))
        if reply:
            # She made it, so how it is taken is at stake for her: thanks, blame and a correction are all pointed at it.
            service.ledger.making.work(HER_LAST_ANSWER, "the answer she last gave")
        # Read in a thread: an embedding is not work for the loop.
        reading = await asyncio.to_thread(
            read_turn, message, reader=reader, embed=lambda text: her_query_vector(text, TASK), corrected_her=corrected,
        )
        event = note_what_it_did(service.ledger, event, reading, person=person)
        note_who_they_are_to_her(service.ledger, event, reading, person=person)
    await service.apply(service.tick(event))


def appraise_beside_the_reply(
    person: str, message: str, *, earlier: Callable[..., Awaitable[list[dict[str, Any]]]],
) -> None:
    """Start the appraisal of a message that came over HTTP. It is not on the answering path: no reply waits for it.

    Until 22 December 2026 only the orchestrator's incoming path appraised, and
    her window does not use that path: after ten messages to a fresh copy of
    her, `/api/inner-state` counted no appraisal at all. ``earlier`` is the
    chat route's reader of the last finished exchanges of this conversation.
    """
    from core.runtime.errors import record_degradation
    from core.utils.task_tracker import get_task_tracker

    observed_at = time.time()

    async def appraise() -> None:
        try:
            history = []
            for exchange in await earlier(current_user_message=message, limit=1):
                history += [{"role": "user", "content": str(exchange.get("user") or "")},
                            {"role": "assistant", "content": str(exchange.get("aura") or "")}]
            await appraise_the_turn(person, message, observed_at=observed_at, history=history)
        except (ImportError, AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("interior_appraisal", exc, action="answered the turn without appraising it")

    if message.strip():
        get_task_tracker().track(appraise(), name="interior_turn_reading")


def _read_alone(text: str) -> Any:
    from core.interiority.what_a_turn_did import TASK, her_turn_reader, read_turn
    from core.memory.embedding_runtime import her_query_vector

    return read_turn(text, reader=her_turn_reader(), embed=lambda said: her_query_vector(said, TASK))


def what_they_expressed(message: str) -> dict[str, Any] | None:
    """What the person expressed, and what they said she is feeling. None when nothing read it. Blocking.

    A reading of them, for the parts of her that answer them: who is testifying
    from a low place (core/social/witness.py), whether somebody was warm to her,
    and what they claimed she feels (judged in core/self/recognition.py). What the turn did
    to her is `appraise_the_turn`'s to say.

    It is read by her own reader of a turn, a classifier over her encoder trained
    on 58,000 comments labelled by people. Until 22 December 2026 this was read
    from word lists and the operating system's own language framework. On 1,400
    held-out comments that people called only good or only bad, those had the
    direction right on 668 and read 629 as nothing at all; her reader has it
    right on 1,249.
    """
    from core.interiority.what_a_turn_did import claim_about_her

    reading = _read_alone(message)
    if not reading.read:
        return None
    return {
        "valence": reading.valence,
        "warmth": reading.warmth,
        "distress": reading.distress,
        "confidence": reading.confidence,
        "claimed_of_her": claim_about_her(message, lambda said: _read_alone(said).valence),
    }


def exchange_before(history: list, message: str) -> tuple[str, str]:
    """The request and her reply to it that came before ``message``; empty strings when there was none."""
    rows = [r for r in history if isinstance(r, dict)]
    if rows and str(rows[-1].get("content") or "") == message and rows[-1].get("role") == "user":
        rows = rows[:-1]
    reply = request = ""
    for index in range(len(rows) - 1, -1, -1):
        if rows[index].get("role") == "assistant" and not reply:
            reply = str(rows[index].get("content") or "")
            for earlier in range(index - 1, -1, -1):
                if rows[earlier].get("role") == "user":
                    request = str(rows[earlier].get("content") or "")
                    break
            break
    return request, reply


def admit_message(state: Any, message: str, origin: str) -> None:
    """Put the message into working memory as the person's turn, once.

    Raises what it met, as the inline version did, so the caller's handoff
    guard still decides what a broken state means.
    """
    cognition = getattr(state, "cognition", None)
    if cognition is None:
        raise AttributeError("kernel state has no cognition")
    wm = getattr(cognition, "working_memory", None)
    if wm is None:
        wm = []
        cognition.working_memory = wm
    if not isinstance(wm, list):
        raise TypeError("kernel working_memory must be a list")
    # Avoid duplicating if routing phase or upstream already added it.
    last = wm[-1] if wm else {}
    if not isinstance(last, dict):
        last = {}
    if last.get("role") != "user" or last.get("content") != message:
        wm.append(
            {
                "role": "user",
                "content": message,
                "timestamp": time.time(),
                "origin": origin,
            }
        )


def clear_last_turn(state: Any, objective: str, turn_origin: str) -> None:
    """Objective hygiene and the last turn's transient modifiers, before any phase.

    Objective/initiative hygiene is a tick-lifecycle operation. It must happen
    before phase provenance starts; doing it inside AuraState.derive() falsely
    attributed the cleanup to whichever phase happened to derive next. The
    per-turn prompt and runtime modifiers are cleared so stale tool results,
    open social-thread directives, recovery flags or proof contracts cannot
    leak into an unrelated turn.
    """
    from core.kernel.aura_kernel import _record_kernel_degradation

    state.prepare_tick_boundary()
    try:
        from core.runtime.proof_policy import (
            clear_transient_response_modifiers,
            is_proof_repair_prompt,
            proof_persistent_objective,
            proof_run_active,
        )

        proof_active = proof_run_active(origin=turn_origin)
        bound_proof_objective = proof_persistent_objective(
            objective,
            origin=turn_origin,
        )
        clear_transient_response_modifiers(
            state.response_modifiers,
            strict=proof_active,
        )
        if proof_active:
            state.response_modifiers["proof_turn_objective"] = bound_proof_objective
            if is_proof_repair_prompt(objective, origin=turn_origin):
                state.response_modifiers["proof_repair_turn"] = True
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _record_kernel_degradation(
            exc,
            action="continued tick after transient response-modifier scrub failed",
            severity="error",
        )
        for _stale_key in (
            "matched_skills",
            "intent_type",
            "last_task_outcome",
            "last_task_id",
            "auto_browse_urls",
            "conversational_dynamics",
            "conv_dynamics_state",
            "response_contract",
        ):
            state.response_modifiers.pop(_stale_key, None)
    begin_capability_turn(state.response_modifiers)


def objective_to_bind(objective: str, turn_origin: str) -> str:
    """The objective as the tick binds it: a proof run's persistent objective, or the one given."""
    from core.kernel.aura_kernel import _record_kernel_degradation

    try:
        from core.runtime.proof_policy import proof_persistent_objective

        return proof_persistent_objective(
            objective,
            origin=turn_origin,
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _record_kernel_degradation(
            exc,
            action="continued tick after proof objective binding normalization failed",
            severity="error",
        )
        return objective


def bind_objective(state: Any, bound_objective: str) -> None:
    """The turn's objective, recorded with the executive that owns bindings."""
    from core.kernel.aura_kernel import get_executive_authority

    state.cognition.current_objective = bound_objective
    get_executive_authority().record_objective_binding(
        state,
        bound_objective,
        source="aura_kernel.tick",
        mode="unitary_tick",
        reason="kernel_tick_bound",
    )


def stamp_closure(state: Any, tick_id: Any) -> None:
    """Who acted this turn and what the executive decided, stamped into the state.

    Every committed state is self-documenting about the decision chain. And
    what her organs have learned this tick is kept, behind the loop, so it is
    there after a restart. See core/self/what_came_before.py.
    """
    from core.kernel.aura_kernel import _record_kernel_degradation, logger
    from core.self.what_came_before import remember_what_came_before

    remember_what_came_before()

    try:
        state.cognition.last_kernel_cycle_id = tick_id
        state.cognition.last_action_source = state.cognition.current_origin or "kernel"

        from core.executive.executive_core import get_executive_core

        _exec = get_executive_core()
        if _exec is not None:
            _exec_stats = _exec.get_stats() if hasattr(_exec, "get_stats") else {}
            state.cognition.kernel_decision_count = int(_exec_stats.get("approved", 0) or 0)
            state.cognition.kernel_veto_count = int(_exec_stats.get("rejected", 0) or 0)
            _recent = _exec_stats.get("recent_decisions", []) or []
            state.cognition.last_veto_reasons = [
                str(d.get("reason", ""))
                for d in _recent
                if isinstance(d, dict) and d.get("outcome") == "rejected"
            ][-5:]
    except (ImportError, AttributeError, RuntimeError) as _cc_err:
        _record_kernel_degradation(
            _cc_err,
            action="continued tick without constitutional closure state stamp",
            severity="error",
        )
        logger.error("Constitutional closure stamp failed: %s", _cc_err, exc_info=True)


def finish_foreground(state: Any, *, objective: str, turn_origin: str) -> None:
    """Close a foreground objective as a live turn rather than a durable goal."""
    from core.goals.objective_lifecycle import finalize_foreground_turn_state
    from core.kernel.aura_kernel import ServiceContainer, logger

    receipt = finalize_foreground_turn_state(
        state,
        objective=objective,
        origin=turn_origin,
    )
    closure = ServiceContainer.get("executive_closure", default=None)
    if closure is not None and hasattr(closure, "complete_foreground_turn"):
        closure.complete_foreground_turn(objective, turn_origin)
    if receipt.get("preserved_background"):
        logger.debug(
            "Kernel: preserved a post-turn background objective after closing %s.",
            receipt.get("objective_digest") or "foreground turn",
        )
