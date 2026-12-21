"""Her turn when nobody asked: her recent conversation, a reading of what she noticed, and her cortex.

Two parts of her speak unprompted. Her remark on a fault she sees on the screen (core/perception/ambient_utterance.py)
gave her cortex the screen as a reading beside her conversation, and the sentence was hers. Her host monitor
(core/fictional/jarvis.py) wrote its sentences in code and sent them as hers, with a label in front: LIVE 15 November
2026, 16:11, "[Proactive/JARVIS] CPU usage is at 100% — something is running hot. Want me to check what's consuming
resources?" in her conversation (F06, canned answers out). Both now come here. What was noticed is a reading, and her
model puts what she says of it into words. When to speak is decided before this: of the screen, by her own record and by
whether her remarks are taken up (core/together/remarks.py); by her host monitor, by fixed conditions of its own, which
are to go. Her Will decides after.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.who_asks_her_model import an_ask_of_her_model

logger = logging.getLogger("Aura.Brain.HerUnpromptedTurn")

#: How much of her conversation her model reads before the reading: the last few turns.
CONVERSATION_TURNS = 6

#: Her unprompted turn is worked out in its own generation: nothing upstream has thought about what she noticed. Named,
#: her model's private channel is opened and bounded by the decoder, and a generation that ends mid-thought shows
#: nothing. Unnamed, the channel was the template's default, unbounded, and all of it was handed over as her remark.
#: LIVE 14 November 2026, 14:56, her first remark from her cortex in the bubble: "The user is asking what's on their
#: screen. I have the OCR/screen capture data from the tool result. Let me parse what's visible"
#: (core/brain/llm/chat_format.py, thinking_enabled_for_generation).
_HER_MODE = "reflective"


#: Her look at the screen, as the call of hers that reads it (core/skills/computer_use.py, read_screen_text).
A_LOOK_AT_THE_SCREEN: tuple[str, dict[str, Any]] = ("computer_use", {"action": "read_screen_text"})


def her_conversation_now_with(heading: str, reading: str, *,
                              looked_with: tuple[str, dict[str, Any]] | None = None,
                              runtime_evidence: bool = False) -> list[dict[str, Any]]:
    """The conversation of the sitting going on now, its last few turns, and ``reading`` after it.

    An earlier sitting is not the conversation in front of her (core/conversation/sitting.py): it reaches her as
    memory, with when it was. LIVE 16 November 2026, 08:32 local, keeping Bryan company at the desk, her remark was
    "I'm sorry - I wasn't able to highlight it just now ... Could you try asking again in a moment?": the last turns
    she was given were "Can you highlight the back button?" from 00:40, eight hours and a sitting before, and she
    answered them, and pointed at an arrow for them.

    While somebody's words wait for her, the reading stands beside them as runtime evidence. Otherwise, given
    ``looked_with``, it is the call of hers that read it and what came back, in her template's form for a call of
    hers, as her calls during a person's turn reach her (core/conversation/surface_disposition.her_calls_this_turn).
    Without it the reading went in as the person's turn, under a heading: LIVE 17 November 2026, 09:50 and 12:08
    local, her remarks were "Here's what I can see on your screen:" and "What can I help you with? Are you looking
    to: ...", the answers to a person who had shown her their screen. Her template takes no turn of hers before
    somebody's ("No user query found in messages"), so with no words of anyone's in the sitting the person's turn is
    there and empty: they are with her and have said nothing.

    A stored observation is passed as runtime evidence with its original attribution, without a synthetic tool call.
    """
    import time

    from core.conversation.sitting import (
        bind_desk_conversation,
        current_desk_conversation,
        desk_context,
        sitting_begins,
    )
    from core.together.remarks import said_since
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE, stamp_grounding

    if desk_context() is None:
        with bind_desk_conversation(current_desk_conversation()):
            said = said_since(0.0)
    else:
        said = said_since(0.0)
    now = said[sitting_begins([at for at, _role, _content in said], time.time()):][-CONVERSATION_TURNS:]
    messages = [{"role": role, "content": content} for _at, role, content in now]
    waiting = bool(messages) and messages[-1]["role"] == "user"
    if waiting or runtime_evidence or looked_with is None:
        if runtime_evidence and not any(message["role"] == "user" for message in messages):
            messages.insert(0, {"role": "user", "content": ""})
        messages.append(stamp_grounding({"role": RUNTIME_EVIDENCE_ROLE if waiting or runtime_evidence else "user",
                                         "content": f"## {heading}\n{reading}"}))
        return messages
    if not any(message["role"] == "user" for message in messages):
        messages.insert(0, {"role": "user", "content": ""})
    tool, arguments = looked_with
    messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": "her_look", "type": "function", "function": {"name": tool, "arguments": dict(arguments)}}]})
    messages.append({"role": "tool", "tool_call_id": "her_look", "name": tool, "content": reading})
    return messages


async def her_turn_on(heading: str, reading: str, *, origin: str, least_s: float, runtime_evidence: bool = False,
                      to_someone_here: bool = False, looked_with: tuple[str, dict[str, Any]] | None = None) -> str:
    """Her next turn in her conversation, with ``reading`` under ``heading`` beside it; "" when nothing formed.

    ``origin`` names the generation in her log and to the lane. ``least_s`` is the least time it may take; a longer
    prompt gets what it needs on this machine. ``to_someone_here``: what she says goes to the person in front of her
    (``_on_her_lane``). ``looked_with``: the call of hers that brought ``reading`` (``her_conversation_now_with``).
    """
    messages = her_conversation_now_with(heading, reading, runtime_evidence=runtime_evidence, looked_with=looked_with)
    try:
        text = await on_her_cortex(messages, origin=origin, least_s=least_s, to_someone_here=to_someone_here)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError, TimeoutError) as exc:
        record_degradation(
            origin, exc, severity="debug",
            action="stayed silent because her own voice was unavailable",
        )
        return ""
    return what_she_finished(str(text or ""))


def what_she_finished(text: str) -> str:
    """Her turn to its last finished sentence, its lines kept; "" when she finished none.

    It was cut at 400 characters. LIVE 14 November 2026, 15:03, her remark in the bubble ended "Both ran the same
    command:" and an opened code fence: her allowance ran out mid-sentence, and then the slice cut it again.

    What came before her private channel ended is not said, nor a call she wrote out as words, which nothing ran: it is
    cut where her replies are cut (core/conversation/response_reliability.strip_prompt_artifacts). LIVE 30 November to
    3 December 2026, her remarks on work asked of her reached the chat ending "<tool_call> <function=read_file> <path>
    .../hedgehog-hill/index.", and on 3 December one was her reasoning with a "</think>" in the middle of it.
    """
    from core.conversation.response_reliability import strip_prompt_artifacts
    from core.utils.an_answer import was_cut_off

    said = strip_prompt_artifacts(text.rpartition("</think>")[2]).strip()
    if said.count("```") % 2:
        said = said[: said.rfind("```")].rstrip()  # a code block she did not close is not said
    if not was_cut_off(said) and not said.endswith(":"):  # a colon at the end introduces what was not said
        return said
    for end in range(len(said) - 1, -1, -1):
        if said[end] in ".!?" and not was_cut_off(said[: end + 1]):
            return said[: end + 1]
    return ""


def _she_ended_it(client: Any, origin: str) -> bool:
    """Whether her model ended the generation that wrote her turn, not her time or a request to stop.

    Read off her worker's terminal event (core/brain/llm/mlx_worker_surface_quality.the_model_ended_its_turn), which
    her client keeps in the calling task's context, so it is asked inside the wait that ran the generation. Nobody asked
    for this turn, so nobody is owed what there was of it when it was stopped. LIVE 17 November 2026, 09:50, her
    remark was ended by its deadline in a table she was still writing, and its rows up to the last full stop went to
    the bubble and her conversation as what she had said.
    """
    from core.brain.llm.mlx_worker_surface_quality import the_model_ended_its_turn

    receipt = getattr(client, "get_last_surface_control_receipt", dict)() or {}
    ended = receipt.get("ended_by_the_model")
    if ended is None and receipt.get("generation_stop_reason"):
        # Her worker set this and did not send it until 5 December 2026, so on its own it was never False, and no cut
        # turn was ever held back. What ended the generation is sent, and says the same.
        ended = the_model_ended_its_turn(str(receipt["generation_stop_reason"]))
    if ended is False:
        logger.info("%s: her turn was ended by %s before she finished it; nothing is said", origin,
                    receipt.get("generation_stop_reason") or "the runtime")
        return False
    return True


@an_ask_of_her_model
async def on_her_cortex(messages: list[dict[str, Any]], *, origin: str, least_s: float,
                        to_someone_here: bool = False) -> str:
    """Her cortex's next turn on these messages, admitted as her goal pass is; "" when her model is not free for it.

    Asked of her router as background work, a remark never reached her cortex: the router sends background work to its
    tertiary tier. LIVE 14 November 2026, 14:22 to 14:28, a traceback on the screen and her in the bubble: eleven times
    "Tier Lock: Background task requested 'primary'; using the governed tertiary tier", then "no endpoints matched"
    (her brainstem was out), and nothing formed. Her goal pass reaches her cortex through its client under the
    generation lane's lease (core/agency/her_goal_at_work.py). The lease is a background one, so a person's turn asks
    it to yield, and it is not asked for while a person is waiting for her model. The time it may take is what this
    prompt needs on this machine, and at least ``least_s``.
    """
    import asyncio

    from core.runtime.structured_input import A_CLOSED_QUESTIONS_FLOOR

    async def said(client: Any, seconds: float) -> str:
        text = await client.generate_text_async(
            "", messages=messages, system_prompt="", origin=origin, is_background=True,
            cognitive_mode=_HER_MODE, max_tokens=A_CLOSED_QUESTIONS_FLOOR, timeout=seconds) or ""
        return text if _she_ended_it(client, origin) else ""

    async def generate(client: Any, seconds: float) -> str:
        return await asyncio.wait_for(said(client, seconds), timeout=seconds)

    return str(await _on_her_lane(messages, origin=origin, least_s=least_s, generations=1,
                                  needs="generate_text_async", work=generate, to_someone_here=to_someone_here) or "")


DESK_ORIGIN = "her_desk_company"


async def her_turn_at_the_desk(heading: str, reading: str, *, least_s: float) -> str:
    """Put a captured desktop observation into words under the usual speaking lease."""
    return await her_turn_on(heading, reading, origin=DESK_ORIGIN, least_s=least_s,
                             runtime_evidence=True, to_someone_here=True)


async def is_of_the_reading(words: str, heading: str, reading: str) -> bool:
    """Whether ``words`` are of what she noticed: nearer in meaning to the reading than to the conversation it was put
    beside. False where that cannot be told: nobody asked, so nobody is owed it, and what was noticed is still there.

    LIVE 21 December 2026, three minutes into a game somebody had asked her for, she was given her host's processor and
    memory, and what came back was "1. e4 King's pawn forward two squares", of a game going on and nothing she had
    read. MEASURED that day on 19 invented remarks on four readings beside three conversations: the 9 of the reading
    were all kept and 8 of the 10 that were not were held back; the other two were of neither ("What can I help you
    with?")."""
    import asyncio

    import numpy as np

    from core.language.learned_matcher import embed_sentences
    from core.memory.vector_memory_engine import EmbeddingWorkDeferredError

    beside = [str(one.get("content") or "") for one in her_conversation_now_with(heading, reading, runtime_evidence=True)]
    of_it = [f"{heading}\n{reading}", *(line for line in reading.splitlines() if line.strip())]
    others = [text for text in beside[:-1] if text.strip()]
    if not others:
        return True
    try:
        vectors = np.asarray(await asyncio.to_thread(embed_sentences, [words, *of_it, *others]), dtype=float)
    except (EmbeddingWorkDeferredError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("Whether a remark is of what she noticed could not be told, so it is not said: %s", exc)
        return False
    if vectors.ndim != 2 or len(vectors) != 1 + len(of_it) + len(others):
        logger.info("Whether a remark is of what she noticed could not be told, so it is not said: no encoder")
        return False
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    near = vectors[1:] @ vectors[0]
    return bool(near[:len(of_it)].max() > near[len(of_it):].max())


async def speak_reading(heading: str, reading: str, *, origin: str, least_s: float,
                        emit: Callable[..., Awaitable[Any]] | None,
                        urgency: float | None = None, metadata: dict[str, Any] | None = None,
                        still_current: Callable[[], bool] | None = None) -> bool:
    """Express an already selected observation within its authenticated exchange.

    It is of something other than what she was asked to do, so while that is under way it waits: the one who noticed it
    is told nothing was said, and raises it again. What is said is of what was noticed (``is_of_the_reading``)."""
    from core.conversation.said_unasked import primary_remark_delivered
    from core.conversation.sitting import bind_desk_conversation, current_desk_conversation
    from core.runtime.foreground_guard import foreground_activity_reason
    from core.runtime.work_somebody_asked_for import under_way as work_is_under_way

    conversation = current_desk_conversation()

    def admitted() -> bool:
        return (conversation is not None and current_desk_conversation() == conversation
                and not foreground_activity_reason() and not work_is_under_way() and (still_current is None or still_current()))

    if not admitted() or not callable(emit):
        return False
    with bind_desk_conversation(conversation):
        words = await her_turn_on(heading, reading, origin=origin, least_s=least_s,
                                  runtime_evidence=True, to_someone_here=True)
        if not words or not admitted():
            return False
        if not await is_of_the_reading(words, heading, reading):
            logger.info("%s: what came back was not of what she noticed; nothing is said", origin)
            return False
        if not admitted():
            return False
        decision = await emit(words, origin=origin, modality="chat", urgency=urgency,
                              metadata={**(metadata or {}), "keep_in_transcript": True, "visible_presence": True})
    return primary_remark_delivered(decision)


async def _on_her_lane(messages: list[dict[str, Any]], *, origin: str, least_s: float, generations: int, needs: str,
                       work: Any, to_someone_here: bool = False) -> Any:
    """``work(client, seconds)`` on her cortex's client under one generation-lane lease; None when it is not hers now.

    It waits for the lane as long as it may take to speak. LIVE 15 November 2026, 18:29 to 18:32, a traceback on the
    screen and her in the bubble: six times "her model is held for something else". Her goal pass held the lane for
    44, 46, 47, 56 and 80 s a step, back to back, and a remark that waited the 5 s other background work waits came in
    only if a step happened to end in those 5 s. Waiting, it is woken when the step in hand releases the lane.
    """
    from core.brain.llm.mlx_client import time_a_prompt_needs
    from core.brain.llm_health_router import (
        _BACKGROUND_GENERATION_GATE_WAIT_S,
        a_person_is_waiting_for_her_model,
        acquire_external_generation_gate_lease,
        release_external_generation_gate_lease,
    )
    from core.runtime.service_access import resolve_inference_gate
    from core.runtime.structured_input import A_CLOSED_QUESTIONS_FLOOR
    from core.runtime.work_somebody_asked_for import under_way as work_is_under_way

    from core.brain.llm_health_router_gate_owners import a_person_is_at_the_gate

    # Said to the person here of the work they asked for, it is part of their turn, which that work keeps open until
    # it ends: it waits at the gate as their turn's own generations do, and gives way only to their turn queued there.
    # LIVE 4 December 2026, 23:44 to 00:15 local, a game asked for in her chat: seven times she had something to say of
    # a turn, and seven times "her model is someone's now", her model idle while the game was played.
    part_of_their_turn = to_someone_here and work_is_under_way()
    if a_person_is_at_the_gate() if part_of_their_turn else a_person_is_waiting_for_her_model():
        logger.info("%s: her model is someone's now", origin)
        return None
    client = getattr(resolve_inference_gate(default=None), "_mlx_client", None)
    if client is None or not hasattr(client, needs):
        return None
    prompt_chars = sum(len(str(message.get("content") or "")) for message in messages)
    seconds = generations * max(least_s, time_a_prompt_needs(prompt_chars, A_CLOSED_QUESTIONS_FLOOR))
    waits = contextlib.nullcontext()
    # What they asked her for is theirs: a remark of hers comes between two steps of it, and stops none. LIVE 24 November
    # 2026 a remark worth 0.033 stopped a mend of a program at 1,222 tokens.
    if to_someone_here and not work_is_under_way():
        # What she has decided to say to the person in front of her comes before her own background work, as their
        # turn would: that work stands aside between its generations and the generation in hand is asked to stop,
        # and a pass of hers keeps what it had done. LIVE 16 November 2026, 08:31 local, keeping Bryan company, her
        # turn at the desk waited out its time behind her goal pass writing a history of quantum error correction,
        # "her model is held for something else", and nothing was said.
        from core.brain.llm_health_router_gate_owners import (
            _a_person_waits,
            _background_stands_aside,
        )

        waits = _a_person_waits()
        _background_stands_aside(f"{origin}: she has something to say to the person here")
    with waits:
        lease = await acquire_external_generation_gate_lease(
            owner=f"{origin}:her_own_turn", timeout_s=seconds, wait_s=max(seconds, _BACKGROUND_GENERATION_GATE_WAIT_S),
            stands_aside=not part_of_their_turn)
    if lease is None:
        logger.info("%s: her model is held for something else", origin)
        return None
    try:
        return await work(client, seconds)
    finally:
        release_external_generation_gate_lease(lease)


__all__ = ["A_LOOK_AT_THE_SCREEN", "CONVERSATION_TURNS", "DESK_ORIGIN", "her_conversation_now_with", "her_turn_at_the_desk", "her_turn_on",
           "on_her_cortex", "speak_reading", "what_she_finished"]
