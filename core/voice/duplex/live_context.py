"""Her voice mode's live context: one conversation her model reads once, keeps, and only ever adds to.

Each turn used to rebuild her prompt and her model read all of it before her first word: LIVE 11 November 2026, "What's
two plus two?" in voice mode read 2,354 tokens (10.9 s) to say "Four." Here a voice session keeps exactly the text her
model has read and said. When the person begins to speak, the turn's evidence is read into it (the read-ahead, which
runs while they talk); when they stop, only their words and the opening of her answer are new. On her cortex the first
token came 0.32 s after the words against 5.4 to 6.7 s with the prompt rebuilt (tools/voice/prove_a_live_context.py),
and the text tokenized back to exactly what she had read and generated on every turn, which is what lets her worker's
cache find it again.

The text is ChatML as her model was trained on it, with no system prompt (her identity is in her weights, F06): the
conversation so far, each turn's evidence at the head of the person's turn, then their words. Her reply goes in as she
produced it. A turn that asks her to act, or about what she can do or her runtime, goes to her governed chat route
instead, where her tools and instruments are; so does any turn when the context is not ready.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from core.conversation.unbacked_work_claims import unbacked_work_claims
from core.runtime.wall_clock import monotonic_time
from core.utils.text_after_removal import without_spans
from core.utils.words_not_markup import as_words

logger = logging.getLogger("Aura.Voice.LiveContext")

_ANSWER_OPENS = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_TURN_ENDS = "<|im_end|>\n"


def rendered(exchanges: Sequence[dict[str, Any]]) -> str:
    """The conversation so far as her model reads it."""
    turns = []
    for exchange in exchanges:
        said, answered = str(exchange.get("user") or "").strip(), str(exchange.get("aura") or "").strip()
        if said and answered:
            turns.append(f"<|im_start|>user\n{as_words(said)}{_TURN_ENDS}<|im_start|>assistant\n{as_words(answered)}{_TURN_ENDS}")
    return "".join(turns)


def what_she_reads_first(exchanges: Sequence[dict[str, Any]], now: float | None = None) -> list[dict[str, Any]]:
    """The conversation a voice session opens on: the sitting going on now while it is short enough to be read whole,
    and always the last exchange, which a new turn answers into.

    It is what her governed turns read of history before the request bears on anything (history_reach.measure_reach):
    earlier sittings reach her as memory, and what is read whole is bounded by A_SITTING_READ_WHOLE_CHARS. LIVE 11
    November 2026, opening on the forty most recent exchanges whole read 12,326 tokens and held her worker for the
    first minute of the session; her first spoken turn waited behind it and took 69 s.
    """
    from core.conversation.delivered_history import _attested_pairs
    from core.conversation.history_reach import (
        A_SITTING_READ_WHOLE_CHARS,
        _exchange_chars,
        _this_sitting,
    )

    pairs = _attested_pairs(exchanges)
    if not pairs:
        return []
    sitting = list(_this_sitting(pairs, now) or [])
    if sum(_exchange_chars(pairs[index]) for index in sitting) > A_SITTING_READ_WHOLE_CHARS:
        sitting = []
    return [pairs[index] for index in sorted({*sitting, len(pairs) - 1})]


def still_waking() -> str:
    """Her conversation lane's state while it is not yet serving her conversation (her runtime still starting); empty
    once it is, or when it cannot be read."""
    try:
        from core.runtime.service_access import resolve_inference_gate

        gate = resolve_inference_gate(default=None)
        if gate is None:
            return "not up yet"  # her inference gate is not registered yet, as her health pulse reads it
        status = gate.get_conversation_status()
    except (ImportError, AttributeError, RuntimeError, ValueError, OSError) as exc:
        logger.debug("her conversation lane could not be read: %s", exc)
        return ""
    if not isinstance(status, dict) or status.get("conversation_ready"):
        return ""
    return str(status.get("state") or "starting")


def the_turns_evidence(*, heard: bool = False, also: Sequence[str] = ()) -> str:
    """What is so at the moment the person begins: read while they speak, so it must not depend on their words.
    ``also``: readings the session holds for this turn, such as how her last reply was cut off.

    While her runtime is still starting, that is one of the readings. Bryan, 11 November 2026: "She should say she's
    still waking up (in her words) if she still is." A reading, not a line to say; what she makes of it is hers.

    ``heard`` is a turn that arrives as speech. LIVE 13 November 2026 he said "can you hear me?" aloud and she answered
    "my audio input is currently inactive": nothing she read said the words had come through her microphone. The
    reading is the channel's, in the same form as a camera read, and has no words in it because it is read before
    they are recognised; the words follow it.
    """
    try:
        from core.brain.present_moment import present_moment_block

        present = present_moment_block().strip()
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        logger.debug("the present moment could not be read for this turn: %s", exc)
        present = ""
    waking = still_waking()
    if waking:
        present = (present + "\n" if present else "") + (
            f"- Still starting: the conversation lane reads '{waking}', not yet serving; this turn reaches no memory "
            "search or tools.")
    if heard:
        from core.senses.turn_evidence import (
            build_microphone_turn_evidence,
            sensory_evidence_grounding_block,
        )

        microphone = sensory_evidence_grounding_block(build_microphone_turn_evidence(source="voice_live_context"))
        present = (present + "\n" if present else "") + microphone
    for reading in also:
        if str(reading or "").strip():
            present = (present + "\n" if present else "") + str(reading).strip()
    if not present:
        return ""
    return f"[GROUNDING EVIDENCE FOR THIS TURN]\n{present}\n[END GROUNDING EVIDENCE FOR THIS TURN]\n\n"


#: How many of her last words out loud the reading of a cut-off reply quotes: enough to place it, not the reply again.
_LAST_WORDS_HEARD = 12


def how_it_was_cut(said: str, reply: str = "") -> str:
    """The reading of a reply of hers that was cut off out loud, for the turn that follows; empty when all of it was
    heard. ``said`` is what was heard, ``reply`` what she produced, when it was whole."""
    said, whole = " ".join(str(said or "").split()), " ".join(str(reply or "").split())
    if whole and said and len(said) >= len(whole):
        return ""
    if not said:
        return "- Cut off: they began to speak before any of your last reply was heard."
    words = said.split()
    heard = " ".join(words[-_LAST_WORDS_HEARD:])
    return (f"- Cut off: they began to speak over your last reply, and it stopped out loud after "
            f"\"{'...' if len(words) > _LAST_WORDS_HEARD else ''}{heard}\"; the rest of it was not heard.")


def goes_to_her_governed_route(transcript: str) -> bool:
    """A turn that asks her to act, or about what she can do or her runtime, needs her tools and instruments."""
    try:
        from core.runtime.self_state_intent import (
            asked_to_act_in_a_capability_domain,
            asks_about_own_capabilities,
            asks_about_own_runtime,
        )
    except ImportError:
        return True
    return bool(asked_to_act_in_a_capability_domain(transcript) or asks_about_own_capabilities(transcript)
                or asks_about_own_runtime(transcript))


class HerLiveContext:
    """The text her model has read and said in this voice session, and the turn being read ahead."""

    def __init__(self, session_id: str, *, read: Callable[[str, str], Awaitable[dict[str, Any] | None]] | None = None,
                 generate: Callable[..., Awaitable[str | None]] | None = None,
                 record: Callable[[str, str], Awaitable[None]] | None = None,
                 prepare_generation: bool = True) -> None:
        self.scope = f"voice_live:{str(session_id or 'voice')[:40]}"
        self.text = ""
        self.ready = False
        self.opening = False
        self._opened = asyncio.Event()
        self._opening = ""
        self._reading: asyncio.Task | None = None
        self._speaking = False  # a person began a turn that has not been answered yet
        self._said_into = ""  # the text up to where her last reply begins, until her next turn
        self._replied = ""  # her last reply as she produced it, once it was whole; empty while it is being written
        self._stream: Any = None  # the stream her reply goes out on while she writes it
        self._cut = ""  # how her last reply was cut off out loud, read at the head of the next turn
        self._governed = ""  # the words of a turn her governed route is answering now
        self._exchanges: list[dict[str, Any]] | None = None  # what it opened on, kept to open again if the read failed
        self._unread: list[dict[str, Any]] = []  # turns answered while it was not open
        self._read = read or _read_ahead_on_her_cortex
        self._generate = generate or _generate_on_her_cortex
        self._record = record
        self._prepare_generation = prepare_generation

    async def open(self, exchanges: Sequence[dict[str, Any]] | Awaitable[Sequence[dict[str, Any]]]) -> None:
        """Read the conversation so far, once. A turn that ends while this is under way waits for it; one that
        comes after it failed takes her governed route."""
        self.opening = True
        self._opened.clear()
        try:
            if inspect.isawaitable(exchanges):
                exchanges = await exchanges
            self._exchanges = list(exchanges or [])
            self.text = rendered(what_she_reads_first(self._exchanges)) + rendered(self._unread)
            if self.text and self._prepare_generation:
                held = await self._read(self.text, self.scope)
                if not held or held.get("status") != "ok":
                    logger.info("her live context could not be read (%s); her governed route answers until it is "
                                "read when the person next speaks", held)
                    return
            self.ready, self._unread = True, []
        finally:
            self.opening = False
            self._opened.set()
        logger.info("her live context is open: %d characters of this conversation read once", len(self.text))
        if self._speaking:
            # They began before it opened (LIVE 11 November 2026, 0.45 s before): their turn's evidence is read now.
            self.a_person_began_to_speak()

    def a_person_began_to_speak(self) -> None:
        """Read the turn's evidence while they talk."""
        self._speaking = True
        if not self.ready:
            if not self.opening and self._exchanges is not None:
                # LIVE 11 November 2026, her cortex was still loading when her voice mode opened, the read failed, and
                # every turn of the session took her governed route. It is read again as the person speaks.
                from core.utils.task_tracker import get_task_tracker

                get_task_tracker().create_task(self.open(self._exchanges), name=f"VoiceLiveContext.reopen:{self.scope}")
            return
        opening = self._turn_opening()
        if not self._prepare_generation:
            self._opening = opening
            return
        if opening == self._opening and self._reading is not None and not self._reading.done():
            return  # a read of this turn is already under way
        self._opening = opening
        from core.utils.task_tracker import get_task_tracker

        self._reading = get_task_tracker().create_task(self._read(self.text + self._opening, self.scope),
                                                       name=f"VoiceLiveContext.read_ahead:{self.scope}")

    def _turn_opening(self) -> str:
        return f"<|im_start|>user\n{the_turns_evidence(heard=True, also=(self._cut,))}"

    async def text_before(self, transcript: str) -> str | None:
        """The text her model has read up to where these words go: her conversation and the turn's evidence.

        What her address reader reads the words after (address_reading.py). It does not need her cortex to have read
        it, so nothing here waits for her cortex's read-ahead: LIVE 14 November 2026, under memory pressure her
        worker read in 32-token chunks, and utterances waiting on it went unread. Until the conversation is known it
        is the turn alone.
        """
        if not (transcript or "").strip():
            return None
        if not self._opening:
            # Kept, so the answer that may follow continues exactly the text the words were read after.
            self._opening = self._turn_opening()
        return self.text + self._opening

    def answers(self, transcript: str) -> bool:
        """Whether this turn is hers to answer here. While her runtime is still starting, every turn is: her governed
        route cannot serve one yet. LIVE 11 November 2026, "Hey Aura, how are you doing?" 22 s after her app opened
        went there, waited for her cortex's deferred warm-up, and was heard 172.6 s after the words."""
        return (self._prepare_generation and (self.ready or self.opening) and bool((transcript or "").strip())
                and (bool(still_waking()) or not goes_to_her_governed_route(transcript)))

    async def answer(self, transcript: str, *, reply_stream: Any = None, timeout_s: float = 90.0) -> str | None:
        """Her answer on the live context, streamed into ``reply_stream`` as it forms; None when it did not form."""
        if not self._prepare_generation:
            return None
        words = " ".join(str(transcript or "").split())
        if not self.ready:
            # LIVE 11 November 2026: the person stopped while it was opening, and the governed route took 16 s.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._opened.wait(), timeout=timeout_s)
            if not self.ready:
                return None
        if self._reading is not None:
            try:
                await asyncio.wait_for(asyncio.shield(self._reading), timeout=timeout_s)
            except (TimeoutError, asyncio.CancelledError, RuntimeError):
                logger.debug("the read-ahead did not finish; the turn reads what is left itself")
        opening = self._opening or self._turn_opening()
        prompt = self.text + opening + as_words(words) + _ANSWER_OPENS
        self._said_into, self._governed, self._replied, self._cut = prompt, "", "", ""
        self._stream = reply_stream
        try:
            reply = await self._generate(prompt, scope=self.scope, words=words, reply_stream=reply_stream,
                                         timeout_s=timeout_s)
        finally:
            self._opening, self._reading, self._speaking = "", None, False
        if reply and (claims := await asyncio.to_thread(unbacked_work_claims, reply, user_message=words)):
            reply = without_spans(reply, ((claim.start, claim.end) for claim in claims))
        if not reply or not reply.strip():
            self._said_into = ""
            return None
        # Keep the same checked words for delivery, durable history, and the next prompt.
        self.text, self._replied = prompt + reply + _TURN_ENDS, reply
        if self._record is not None:
            await self._record(words, reply.strip())
        return reply.strip()


    def heard_elsewhere(self, words: str, reply: str) -> None:
        """A turn her governed route answered goes into the context too; the next read-ahead reads it."""
        said, answered = " ".join(str(words or "").split()), str(reply or "").strip()
        self._governed = ""
        if not self.ready and said and answered:
            self._unread.append({"user": said, "aura": answered})
        if self.ready and said and answered:
            self._said_into = self.text + f"<|im_start|>user\n{as_words(said)}{_TURN_ENDS}<|im_start|>assistant\n"
            self.text, self._replied = self._said_into + as_words(answered) + _TURN_ENDS, answered
        self._opening, self._reading, self._speaking = "", None, False

    def cut_off(self, said: str) -> None:
        """She was cut off. Her next turn reads how far her last reply was heard, and the reply stays in the
        conversation as she produced it if it was whole; one still being written goes in as far as she got out loud.

        LIVE 11 November 2026, a reply cut off while it was written never went in, and "Wait, stop. Just tell me in one
        sentence." reached her with nothing before it, and she answered "I am an AI assistant here to help you with any
        questions or tasks you have." So the reply went in as far as it was heard, whole or not, and nothing said it
        had been cut. LIVE 13 November 2026, her own voice through Bryan's speakers cut her off twice in a minute, and
        every reply after that was one word, "I" or "Hello": her model read its last turns as finished one-word
        answers and answered the same way. On her worker alone (her live context, the 16:40 session's turns), two
        replies cut to "Yes, I" and "I'm " gave "Yes", "Hi", "I", "Yes", "Yes"; the same turns with nothing cut gave
        whole replies, and so did the cut turns kept whole. Kept as heard with this reading after them, they still
        gave "Yes", so a reply still being written goes in as far as she had produced it: the sentences her stream
        carried, which hold what was heard.
        """
        said = str(said or "").strip()
        if self._said_into:
            if not self._replied:  # still being written: as far as she had produced it, or as heard
                produced = getattr(self._stream, "published_text", None)
                written = str(produced() if callable(produced) else "").strip()
                self.text = self._said_into + (written if len(written) >= len(said) else said) + _TURN_ENDS
            self._cut, self._said_into = how_it_was_cut(said, self._replied), ""
        elif self._governed and said:  # her governed route was answering; its reply never returned
            if self.ready:
                self.text += rendered([{"user": self._governed, "aura": said}])
            else:
                self._unread.append({"user": self._governed, "aura": said})
            self._cut = how_it_was_cut(said)
        self._governed = ""
        if self._cut and self._speaking and self.ready:
            self.a_person_began_to_speak()  # they are talking over her now: their turn is read again with it

    def governed_turn(self, words: str) -> str:
        """Her governed route takes this turn: if she is cut off before its reply returns, the turn still goes in."""
        self._governed, self._said_into = " ".join(str(words or "").split()), ""
        evidence, self._cut = self._cut, ""
        return evidence


def _her_cortex_client() -> Any:
    """Her inference gate's cortex client, or while her runtime is still starting, the cortex client already running.

    LIVE 11 November 2026, her cortex's worker was up 26 s after her app opened, but her gate takes its client only
    after its warm-up, which it defers during launch until memory settles: her live context found no client, and her
    voice turns waited 170 s on her governed route. A running cortex client is used; none is started here.
    """
    from core.runtime.service_access import resolve_inference_gate

    client = getattr(resolve_inference_gate(default=None), "_mlx_client", None)
    if client is not None:
        return client
    try:
        from core.brain.llm.mlx_client import clients_snapshot
    except ImportError as exc:
        logger.warning("No running cortex client can be found: her MLX client could not be imported (%s).", exc)
        return None
    for _path, running in clients_snapshot():
        assignment = getattr(running, "runtime_assignment", None)
        if getattr(assignment, "lane", "") == "cortex" and callable(getattr(running, "is_alive", None)) \
                and running.is_alive():
            return running
    return None


async def _her_cortex_client_when_up(timeout_s: float) -> Any:
    """Her cortex client; while her runtime is still starting, waited for within the turn's own time.

    Bryan, 11 November 2026, of her saying she is still waking up: "I can wait a few seconds." Her cortex's worker
    comes up about 26 s after her app opens, seconds after her voice does; her governed route, the alternative, took
    170 s for every turn spoken in that time.
    """
    client = _her_cortex_client()
    waited_until = monotonic_time() + max(0.0, float(timeout_s))
    while (client is None or not hasattr(client, "generate")) and still_waking() and monotonic_time() < waited_until:
        await asyncio.sleep(0.25)
        client = _her_cortex_client()
    return client


async def _read_ahead_on_her_cortex(text: str, scope: str) -> dict[str, Any] | None:
    """Read while the person speaks, as a person's turn: background work on her model stops for it now."""
    from core.brain.llm.her_live_context import read_ahead
    from core.brain.llm_health_router import (
        _a_person_waits,
        _lease_is_user_foreground,
        _oldest_generation_gate_lease,
    )

    with _a_person_waits():
        holder = _oldest_generation_gate_lease()
        if holder is not None and not _lease_is_user_foreground(holder[0], holder[2]):
            from core.brain.llm.mlx_client import soft_cancel_active_generations

            soft_cancel_active_generations(reason="voice_live:a person began to speak")
        return await asyncio.to_thread(read_ahead, _her_cortex_client(), text, scope)


async def _generate_on_her_cortex(prompt: str, *, scope: str, words: str, reply_stream: Any, timeout_s: float) -> str | None:
    """Her answer from her cortex on the raw live prompt, as a person's turn: background work stands aside for it."""
    from core.brain.llm_health_router import (
        _a_person_waits,
        acquire_external_generation_gate_lease,
        release_external_generation_gate_lease,
    )
    from core.brain.llm_health_router_gate_owners import _background_stands_aside
    from core.conversation.reply_stream import bind_reply_stream

    client = await _her_cortex_client_when_up(timeout_s)
    if client is None or not hasattr(client, "generate"):
        logger.info("her cortex has no running client (her conversation lane reads %r); her governed route answers",
                    still_waking() or "serving")
        return None
    lease = None
    deadline = monotonic_time() + max(0.0, float(timeout_s))
    with _a_person_waits():
        # What of her background work holds her model is asked to stop now, and again each second she waits: one
        # that took the gate after the turn began was never asked. LIVE 11 November 2026, her narrative on her CPU
        # model took it while its worker was still starting, the turn's one ask found nothing to cancel, and her
        # reply waited 84 s behind it.
        while lease is None and monotonic_time() < deadline:
            _background_stands_aside("voice_live: a person is waiting for her reply")
            lease = await acquire_external_generation_gate_lease(
                owner="voice_live:reply", timeout_s=timeout_s,
                wait_s=min(1.0, max(0.0, deadline - monotonic_time())), foreground=True)
    if lease is None:
        return None
    hold = pacing = None
    try:
        if reply_stream is not None and hasattr(reply_stream, "backlog"):
            from core.brain.llm.speech_hold import SpeechHold

            hold = SpeechHold()
            paced = {"holds": 0, "held_s": 0.0, "most_waiting": 0}
            pacing = asyncio.ensure_future(_her_thought_waits_for_her_voice(hold, reply_stream, paced))
        # The contracts a governed reply carries; with them her worker sends each checked sentence as it forms, and
        # her voice speaks it while the rest is still being made (core/brain/llm/reply_previews.py).
        kwargs = dict(foreground_request=True, stream_user_surface=reply_stream is not None, origin="voice_live",
                      purpose="reply", prompt_cache_scope=scope, clean_user_surface_contract=True,
                      semantic_completion_contract=True, user_surface_validation_prompt=words, max_tokens=1024,
                      timeout=timeout_s, speech_hold=hold.name if hold is not None else "")
        if reply_stream is None:
            return await _her_reply(client, prompt, kwargs, timeout_s)
        with bind_reply_stream(reply_stream):
            return await _her_reply(client, prompt, kwargs, timeout_s)
    finally:
        if pacing is not None:
            pacing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pacing
            logger.info("her thought waited for her voice %d time(s), %.1f s; at most %d waiting to be spoken",
                        paced["holds"], paced["held_s"], paced["most_waiting"])
        if hold is not None:
            hold.close()
        release_external_generation_gate_lease(lease)


async def _her_reply(client: Any, prompt: str, kwargs: dict[str, Any], timeout_s: float) -> str | None:
    """Her reply, its completion owned by its progress as her governed turns' is: held for her voice, a long reply
    outlasts any clock set before it began (inference_gate's foreground path does the same)."""
    complete = getattr(client, "generate_text_to_completion", None)
    if not callable(complete):
        return await client.generate(prompt, **kwargs)
    from core.utils.deadlines import Deadline

    return await complete(prompt=prompt, deadline=Deadline(timeout=timeout_s), **kwargs)


async def _her_thought_waits_for_her_voice(hold: Any, reply_stream: Any, paced: dict[str, Any] | None = None) -> None:
    """While a sentence of hers waits to be spoken, her model holds; when her voice takes it, her model goes on. The
    hold lapses by itself a second after this stops saying so. ``paced`` counts it for her log."""
    paced = paced if paced is not None else {"holds": 0, "held_s": 0.0, "most_waiting": 0}
    holding = False
    while True:
        waiting = reply_stream.backlog()
        paced["most_waiting"] = max(paced["most_waiting"], waiting)
        if waiting > 0:
            hold.hold_for(1.0)
            paced["holds"] += not holding
            paced["held_s"] += 0.1
        else:
            hold.release()
        holding = waiting > 0
        await asyncio.sleep(0.1)
