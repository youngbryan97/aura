"""Reading what a turn asks for, once, before any door acts on it.

The turn holds either a reading or its absence. Effect routes can distinguish a failed reading from a caller outside
the chat reading path.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
from collections.abc import Sequence
from typing import Any

from core.container import ServiceContainer
from core.runtime.errors import record_degradation
from core.runtime.what_this_turn_asks import Asked, clear, hold, hold_not_theirs
from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS

logger = logging.getLogger("Aura.Chat")

__all__ = ["OF_HERSELF", "REMEMBERED", "begin_reading_what_is_asked", "begin_what_talk_needs", "files_meant", "her_client", "names_of",
           "read_what_this_turn_asks", "what_is_remembered_of"]

#: The longest a turn waits to be read. One pass over the exchange takes well under a second on a warm lane; past this
#: the lane is busy with something else and the turn goes on unread.
READ_WITHIN_S = 12.0
#: How many exchanges before the turn it is read beside.
BESIDE = 1
_FILENAME_LITERAL = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,15}(?!\w|\.\w)")


def her_client() -> Any:
    """The client of the model she thinks with, as her turns hold it."""
    gate = ServiceContainer.get("inference_gate", default=None)
    return getattr(gate, "_mlx_client", None)


def begin_reading_what_is_asked() -> asyncio.Task[None]:
    """Fit the reading on the model that is running, while nobody is waiting; asked for again while it is not ready."""
    from core.brain.llm_health_router_gate_owners import a_person_is_waiting_for_her_model
    from core.understanding.what_is_asked import get_what_is_asked
    from core.understanding.what_of_hers import get_what_of_hers
    from core.utils.task_tracker import get_task_tracker

    async def learn() -> None:
        client = her_client()
        if client is not None and await get_what_is_asked().learn(client, waiting=a_person_is_waiting_for_her_model):
            await get_what_of_hers().learn(client, waiting=a_person_is_waiting_for_her_model)
        from core.conversation import left_unanswered
        from core.memory import bears_on_it

        for reading in (left_unanswered, bears_on_it):
            await asyncio.to_thread(reading.warm)

    return get_task_tracker().create_task(learn(), name="what_is_asked.learn")


def names_of(attachment_ids: Sequence[str]) -> list[str]:
    """What the files that came with a turn are called."""
    from core.conversation.attachments import kept

    names = []
    for attachment_id in list(attachment_ids)[:8]:
        held = kept(str(attachment_id))
        if held is not None:
            names.append(str(held[0].get("name") or "a file"))
    return names


async def _beside(said: str, session_id: str) -> list[Any]:
    """What was said before this turn, as turns."""
    from core.conversation.delivered_history import delivered_exchange_messages
    from core.understanding.examples import Turn
    from interface.routes import chat_memory_state

    recent = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message=said, session_id=session_id, limit=BESIDE, allow_cross_session=False,
    )
    return [Turn(message["role"], message["content"])
            for message in delivered_exchange_messages(recent[-BESIDE:])]


async def files_meant(
    asked: Asked | None, session_id: str, attachments: Sequence[str], *, typed: str = "",
) -> list[str]:
    """Resolve a named attachment against the exact authenticated conversation."""
    from core.conversation.our_shared_past import current_shared_past_scope

    given = [str(item) for item in attachments]
    scope = current_shared_past_scope()
    if given or scope is None or not scope.principal_id or scope.session_id != session_id:
        return given
    if typed and _FILENAME_LITERAL.search(typed):
        return await _named_delivered_files(typed, session_id)
    if asked is not None and asked.acts and asked.effect == "document_read":
        from core.understanding.requests_of_her import get_requests_of_her

        return await asyncio.to_thread(get_requests_of_her().given, session_id)
    return []


async def _named_delivered_files(typed: str, session_id: str) -> list[str]:
    from core.conversation.attachments import attachment_ids, attachment_note
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_questions_put_to_her
    from interface.routes import chat_memory_state

    history = await chat_memory_state._recent_completed_conversation_exchanges(
        current_user_message=typed, session_id=session_id, limit=8, allow_cross_session=False,
    )
    candidates = tuple(dict.fromkeys(
        identity for entry in history for identity in attachment_ids(entry.get("attached_source_ids"))
        if entry.get("session_id") == session_id
    ))

    def named_files() -> list[str]:
        folded = " ".join(typed.casefold().split())
        if not (the_questions_put_to_her(typed) or the_acts_asked_of_her(typed)):
            return []
        matches: dict[tuple[int, int], set[str]] = {}
        for identity in candidates:
            note = attachment_note(identity)
            if note is None or not isinstance(name := note.get("name"), str):
                continue
            label = " ".join(name.casefold().split())
            if len(label) > 3:
                for mention in re.finditer(rf"(?<![\w./]){re.escape(label)}(?![\w/]|\.\w)", folded):
                    matches.setdefault(mention.span(), set()).add(identity)
        # A shorter filename inside a longer one does not name a second
        # document. Multiple identities for the same literal stay ambiguous.
        selected: list[str] = []
        covered = 0
        for (start, end), identities in sorted(matches.items(), key=lambda item: (item[0][0], -item[0][1])):
            if end <= covered:
                continue
            if start < covered or len(identities) != 1:
                return []
            selected.extend(identities)
            covered = end
        return list(attachment_ids(selected))

    return await asyncio.to_thread(named_files) if candidates else []


async def read_what_this_turn_asks(said: str, *, session_id: str, attachments: Sequence[str] = (),
                                   skip: bool = False, closed_request: bool = False,
                                   typed: str | None = None) -> Asked | None:
    """Read request proposals only after the speaker's own clauses establish a directed act."""
    from core.self.how_she_does_it import hold_ways

    clear()
    hold_ways(None)
    if skip or not str(said or "").strip():
        return None
    from core.runtime.what_this_turn_asks import hold_what_is_due, not_read
    from core.understanding.what_of_hers import get_what_of_hers
    from interface.routes.her_own_time import somebody_spoke

    somebody_spoke()
    if closed_request:
        return None
    from core.conversation.supporting_evidence import question_after_bound_sources

    if question_after_bound_sources(said):
        reading = Asked(said, "talk", "talk")
        hold(reading)
        return reading
    asked: Asked | None = None
    try:
        from core.language.what_she_is_asked_to_do import says_what_is_due, the_acts_asked_of_her
        from core.making.which_kind import requested_program_types
        from core.understanding.examples import attached
        from core.understanding.fitted_on_her_model import share_transcript_observations
        from core.understanding.what_is_asked import get_what_is_asked

        with share_transcript_observations():
            async with asyncio.timeout(READ_WITHIN_S):
                own_words = said if typed is None else typed
                acts = await asyncio.to_thread(the_acts_asked_of_her, own_words)
                if await asyncio.to_thread(says_what_is_due, own_words):
                    hold_what_is_due(said)
                if not acts:
                    not_read(said)
                    if typed is not None and not typed.strip():
                        hold_not_theirs(await asyncio.to_thread(_what_words_not_theirs_ask, said))
                    return None
                if own_words == said.strip() and not attachments:
                    from interface.routes.chat_desktop_objective import _retained_board_for

                    board = await asyncio.to_thread(_retained_board_for, said, named_only=True)
                    if board is not None:
                        reading = Asked(said, "retained_board", "act", sure=1.0, asking=1.0)
                        hold(reading)
                        return reading
                if await asyncio.to_thread(requested_program_types, own_words, whole_request=True):
                    reading = Asked(said, "program", "act", sure=1.0, asking=1.0)
                    hold(reading)
                    return reading
                client = her_client()
                if client is None:
                    logger.info("A turn asking for something was not read for what it asks: her model has no client yet.")
                    not_read(said)
                    return None
                reads = get_what_is_asked()
                if not await asyncio.to_thread(reads.ready, client) and not await reads.ready_with_what_is_kept(
                        client, begin_reading_what_is_asked()):
                    logger.info("A turn asking for something was not read for what it asks: the reading is not fitted on the "
                                "model she runs (%s).", reads.model_of(client) or "it names none")
                    not_read(said)
                    return None
                names = await asyncio.to_thread(names_of, attachments) if attachments else []
                beside = await _beside(said, session_id)
                # Keep this reader's current request limited to its directed
                # clauses. User-authored remarks and quoted sources still
                # reach the conversational reply through the original text.
                words = attached("\n".join(acts), names)
                asked = await reads.read(words, beside, client=client)
                if asked is not None:
                    hold_ways(await get_what_of_hers().read(words, beside, client=client, observed_only=True))
    except TimeoutError:
        logger.info(
            "The %s reading did not finish within the %.0f s preparation budget.",
            "request" if asked is None else "self-context", READ_WITHIN_S,
        )
    except _CHAT_RECOVERABLE_ERRORS as exc:
        stage = "what_is_asked" if asked is None else "what_of_hers"
        record_degradation(stage, exc, severity="warning", action="continued the turn without this reading")
    if asked is None:
        not_read(said)
        return None
    if asked.effect == "on_machine":
        # A linguistic label is insufficient for opening the desktop door.
        # The existing local surface reader must find an objective in the
        # same directed clauses that the classifier was allowed to read.
        from core.runtime.desktop_objective_intent import looks_like_desktop_objective

        if not await asyncio.to_thread(looks_like_desktop_objective, "\n".join(acts)):
            not_read(said)
            return None
    # Held by the person's own words, which is what the doors ask by.
    asked = dataclasses.replace(asked, said=said)
    hold(asked)
    from interface.routes.chat_reply_as_it_forms import DOING, tell_the_window

    tell_the_window(doing=DOING.get(asked.effect if asked.acts else "talk", "Thinking"))
    return asked


def _what_words_not_theirs_ask(said: str) -> tuple[str, ...]:
    """The sentences that ask her for an act, in a turn none of whose words are the speaker's own and all of which is put
    to her; () where any of it is only talk, or none asks for an act. Read by her grammar alone: where the speaker directed
    nothing, no model is asked what it would be for. Nothing is taken up on it
    (core/runtime/what_this_turn_asks.hold_not_theirs). LIVE 20 December 2026 a request pasted whole went unread, and with
    nothing held to say so, her model told the person "I'll open En Croissant" and how it went, of a game nothing began."""
    from core.language.what_she_is_asked_to_do import sentences_of, the_acts_asked_of_her, the_sentences_that_ask_her

    sentences = [" ".join(sentence.split()) for sentence in sentences_of(said)]
    put_to_her = [" ".join(part.split()) for part in the_sentences_that_ask_her(said) or ()]
    if not sentences or not all(any(sentence in part for part in put_to_her) for sentence in sentences):
        return ()
    return tuple(sentence for sentence in sentences if the_acts_asked_of_her(sentence))


#: What she remembers that bears on the turn, and what of herself does, as they are begun with the turn and waited for where
#: they are used.
REMEMBERED, OF_HERSELF = "what she remembers of it", "what of herself bears on it"


def what_is_remembered_of(said: str) -> tuple[str, str, str]:
    """What a recall is about: whose memory may answer it, and the words."""
    from interface.routes.chat_memory_state import _chat_memory_identity

    return (*_chat_memory_identity(), " ".join(str(said or "").split()))


def begin_what_talk_needs(said: str, asked: Asked | None) -> None:
    """The slow readings of a turn that is talked through, begun together while it is prepared.

    A turn that asks for something to be done has her worker to itself: none of these is for it, and each is taken where it is
    used if the turn comes to be talked through after all.
    """
    if not str(said or "").strip() or (asked is not None and asked.acts):
        return
    from core.conversation.chat_preflight import inject_operational_self_context
    from core.runtime.begun_early import begin
    from core.together.taking_it_up import begin_hearing
    from interface.routes.chat_lane_bookkeeping import _fetch_deep_memory_context

    begin(OF_HERSELF, said, lambda: inject_operational_self_context(said))
    begin(REMEMBERED, what_is_remembered_of(said), lambda: _fetch_deep_memory_context(said))
    begin_hearing(said)
