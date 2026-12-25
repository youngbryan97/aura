"""Answering what Aura currently holds in memory.

A question about her own memory has a checkable answer, so it is
built from the live memory services rather than generated. This module
reads that state, decides whether a reply actually carries the evidence it
claims, and repairs one that does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal
from collections.abc import Callable, Sequence
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from fastapi import APIRouter, Depends, HTTPException, Request
from pathlib import Path
from core.memory.session_pin_cipher import (
    SESSION_PIN_ENVELOPE_SCHEMA,
    SESSION_PIN_INDEX_CONTENT,
    SessionPinCipher,
    SessionPinCipherError,
)
from core.memory.session_pin_ledger import (
    SESSION_PIN_LEDGER_FILENAME,
    SessionPinLedger,
    SessionPinLedgerError,
    SessionPinLedgerSnapshot,
)
from core.container import ServiceContainer
from datetime import UTC, datetime
import asyncio
from core.utils.task_tracker import get_task_tracker
import hashlib
import json
import logging
from functools import lru_cache, wraps
from core.utils.intent_normalization import normalize_memory_intent_text
from core.runtime import resource_psutil as psutil
import re
from core.runtime.errors import describe_error, record_degradation
from core.utils.injected_blocks import stamp_runtime_payload
from core.conversation.delivered_history import delivered_history_metadata
from core.conversation.generated_images import image_metadata, work_images
from core.conversation.said_unasked import is_remark_id
from core.conversation.said_unasked import keep_with_identity as _keep_with
import threading

from interface.routes.chat_common import (
    _CHAT_BLOCKING_PREFLIGHT_TIMEOUT_S,
    _CHAT_RECOVERABLE_ERRORS,
    _CHAT_REQUEST_PRINCIPAL,
    _CHAT_REQUEST_SURFACE,
    _MAX_CONVERSATION_LOG_EXCHANGES,
    _conversation_log,
    _locks,
    logger,
)
from core.runtime.lockdep import checked_async_lock
from core.runtime.shared_read import SharedRead, SharedReadBusy

_durable_history_reads = globals().get("_durable_history_reads") or SharedRead(capacity=16, retention_s=30.0)


def _get_convo_lock():
    return _locks.setdefault("convo", checked_async_lock("interface.routes.chat_memory_state"))


_session_memory_pins: list[dict] = globals().get("_session_memory_pins", [])

_DURABLE_CONVERSATION_CONTEXT_TIMEOUT_S = 1.5


_RECENT_CONVERSATION_USER_CHARS = 800

_RECENT_CONVERSATION_AURA_CHARS = 1200

_SESSION_MEMORY_PIN_LEDGER_LIMIT = 500

_CHAT_BLOCKING_MAX_ACTIVE = 8

_chat_blocking_tasks: set[asyncio.Task[Any]] = globals().get("_chat_blocking_tasks", set())

_chat_blocking_slots = globals().get("_chat_blocking_slots") or threading.BoundedSemaphore(_CHAT_BLOCKING_MAX_ACTIVE)


class _ChatBlockingBudgetSaturatedError(RuntimeError):
    pass


def _invoke_chat_blocking_with_slot(
    operation: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    if not _chat_blocking_slots.acquire(blocking=False):
        raise _ChatBlockingBudgetSaturatedError("chat blocking-work budget saturated")
    try:
        return operation(*args, **kwargs)
    finally:
        _chat_blocking_slots.release()


def _start_bounded_chat_blocking_task(
    operation: Callable[..., Any],
    /,
    *args: Any,
    operation_name: str,
    **kwargs: Any,
) -> asyncio.Task[Any]:
    """Start one owned blocking operation whose worker outlives waiter timeout."""
    task = get_task_tracker().track(
        asyncio.to_thread(
            _invoke_chat_blocking_with_slot,
            operation,
            args,
            kwargs,
        ),
        name=f"ChatBlocking:{operation_name}"[:120],
        owner="interface.routes.chat",
    )
    _chat_blocking_tasks.add(task)
    task.add_done_callback(_chat_blocking_tasks.discard)
    return task


async def _await_bounded_chat_blocking(
    operation: Callable[..., Any],
    /,
    *args: Any,
    timeout_s: float,
    operation_name: str,
    completion_grace_s: float = 0.0,
    **kwargs: Any,
) -> Any:
    """Run bounded synchronous chat work without orphaning a late result.

    Cancelling ``asyncio.to_thread`` does not stop its worker. The former
    ``wait_for(to_thread(...))`` therefore discarded a deterministic result
    while the operation kept consuming its slot. Keep one supervised task,
    allow explicitly recoverable callers a small in-turn completion window,
    and retain ownership until the worker actually exits even after a hard
    timeout or caller cancellation.
    """

    task = _start_bounded_chat_blocking_task(
        operation,
        *args,
        operation_name=operation_name,
        **kwargs,
    )
    try:
        primary_timeout = max(0.05, float(timeout_s))
        await asyncio.wait({task}, timeout=primary_timeout)
        if task.done():
            return task.result()

        completion_grace = max(0.0, float(completion_grace_s))
        if completion_grace:
            logger.info(
                "Bounded chat operation %s reached its %.2fs soft budget; "
                "waiting up to %.2fs for its already-running deterministic result.",
                operation_name,
                primary_timeout,
                completion_grace,
            )
            await asyncio.wait({task}, timeout=completion_grace)
            if task.done():
                logger.info(
                    "Recovered bounded chat operation %s during completion grace.",
                    operation_name,
                )
                return task.result()

        raise TimeoutError(
            f"{operation_name} exceeded {primary_timeout + completion_grace:.2f}s hard budget"
        )
    except _ChatBlockingBudgetSaturatedError as exc:
        record_degradation(
            "chat.event_loop_budget",
            exc,
            severity="warning",
            action=f"rejected saturated bounded chat operation {operation_name}",
            extra={"operation": operation_name},
        )
        raise
    except TimeoutError as exc:
        record_degradation(
            "chat.event_loop_budget",
            exc,
            severity="warning",
            action=f"stopped waiting for bounded chat operation {operation_name}",
            extra={"operation": operation_name, "timeout_s": float(timeout_s)},
        )
        raise


_SECOND_REQUEST_AFTER_PIN_RE = re.compile(
    r"[,;]\s*(?:and|then|also|but)\s+(?:please\s+)?"
    r"(?:tell|show|give|remind|explain|describe|answer|summarize|summarise|"
    r"walk)\s+me\b"
    r"|[.!?;]\s*(?:(?:also|then|and\s+then|separately|secondly|next)\b[\s,—–-]*)?"
    r"(?:tell|show|open|create|write|export|find|search|go|make|change|"
    r"summarize|summarise|explain|give|do|use|launch|click|describe|list|"
    r"compare|walk|think|answer)\b"
    r"|[.!?;]\s*(?:separately|on\s+another\s+note|aside\s+from\s+that|"
    r"unrelatedly|changing\s+topic)\b"
    r"|[.!?;]\s*(?:can|could|would|will|do|does|did|is|are|what|why|how|when|"
    r"where|which|who)\s+you?\b",
    re.IGNORECASE,
)


def _turn_has_substance_beyond_memory_request(user_message: str, *, pinned: str | None = None) -> bool:
    """Whether this turn asks for something the memory template cannot answer.

    The deterministic memory path ends the turn with one sentence. It may do
    that only when remembering IS the turn. A question, or an explicit pivot
    to a second subject, means there is more here than a pin confirmation.
    """
    text = " ".join(str(user_message or "").split())
    if not text:
        return False
    if pinned is None:
        pinned = _extract_session_memory_pin_request(user_message)
    if not pinned:
        return False
    # Only what comes AFTER the thing being remembered can be a second
    # request. A verbose preamble ("For this live reliability probe, remember…")
    # is still one turn about memory.
    index = text.find(pinned)
    if index < 0:
        return False
    tail = text[index + len(pinned) :]
    if "?" in tail:
        return True
    return bool(_SECOND_REQUEST_AFTER_PIN_RE.search(tail))


def _directed_pin_prefix(text: str, match: re.Match[str]) -> bool:
    from core.conversation.request_coverage import protected_reply_material
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans
    from core.language.what_she_is_asked_to_do import directed_predicates

    start, end = match.start(), match.start(1)
    line_start = text.rfind("\n", 0, start) + 1
    if (text[line_start:start].lstrip().startswith(">")
            or protected_reply_material(text, quote_overlap=True)(start, end)
            or any(low <= start < high for low, high in quotation_spans(text, include_unclosed=True))):
        return False
    document = parse(text)
    if document is None:
        return False
    for index in directed_predicates(document):
        verb = document[index]
        if verb.lemma_ != "remember" or not start <= verb.idx < end:
            continue
        # A declarative forecast with a modal can share the same
        # dependency relations as an inverted question.
        subjects = [child.i for child in verb.children if child.dep_ in ("nsubj", "nsubjpass")]
        modals = [child.i for child in verb.children if child.dep_ == "aux" and child.tag_ == "MD"]
        if not (subjects and modals and min(subjects) < min(modals)):
            return True
    return False


def _extract_session_memory_pin_request(
    user_message: str, *, pasted: Sequence[tuple[int, int]] = (),
) -> str | None:
    raw = str(user_message or "")
    text = raw.strip()
    if not text or any(not 0 <= low < high <= len(raw) for low, high in pasted):
        return None
    offset = len(raw) - len(raw.lstrip())

    def authored(start: int, end: int) -> bool:
        end = start + len(text[start:end].rstrip())
        return not any(low < end + offset and start + offset < high for low, high in pasted)
    original = " ".join(text.split())
    original_matching = original.replace("’", "'").replace("‘", "'")
    original_matching = re.sub(
        r"\bdont'?\b",
        "don't",
        original_matching,
        flags=re.IGNORECASE,
    )

    def _clean_pinned_memory(raw: str) -> str:
        pinned_text = str(raw or "").strip().strip("\"'“”")
        pinned_text = re.sub(
            r"(?:\s*[.!?]\s*|\s+)(?:just\s+)?"
            r"(?:confirm|acknowledge|say\s+ok|reply\s+ok)\b.*$",
            "",
            pinned_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        pinned_text = re.sub(
            r"\s*[.!?]\s+(?:(?:also|then|and\s+then)\s+)?"
            r"(?:tell|show|open|create|write|export|find|search|go|"
            r"make|change|summarize|explain|give|do|use|launch|click)\b.*$",
            "",
            pinned_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        pinned_text = re.sub(
            r"\s*[.!?]\s+(?:can|could|would|will)\s+you\b.*$",
            "",
            pinned_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        # A pivot into a second, unrelated request — "Separately —", "Now, on
        # another note," — ends the thing being remembered.
        #
        # LIVE DEFECT, 2026-07-27: "Remember this: my project codename is
        # HELIOTROPE, build 4471. Separately — do you think a system like you
        # can actually prefer one thing over another…" pinned the whole tail,
        # truncated mid-clause, and reported doing so as the entire reply.
        pinned_text = re.sub(
            r"\s*[.!?;]*\s+(?:separately|aside\s+from\s+that|on\s+another\s+note|"
            r"unrelatedly|secondly|changing\s+topic)\b[\s,—–-]*.*$",
            "",
            pinned_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        # A second request does not have to start a new sentence. "Please
        # remember my dog is called Pixel, and tell me a joke" pinned the joke
        # request as part of the dog's name — every trim above requires a
        # sentence terminator, and a comma is not one.
        pinned_text = re.sub(
            r"\s*[,;]\s*(?:and|then|also|but)\s+(?:please\s+)?"
            r"(?:tell|show|give|remind|explain|describe|answer|summarize|"
            r"summarise|walk)\s+me\b.*$",
            "",
            pinned_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        # …as does a following question of any shape.
        # The question may arrive behind a discourse marker and a comma —
        # "Remember: I prefer tea. Also, what do you make of the second law?"
        # — which is why the marker is matched here rather than only the
        # bare question word.
        pinned_text = re.sub(
            r"\s*[.!?]\s+"
            r"(?:(?:also|then|next|separately|secondly|and|but|now)\b[\s,—–-]*)?"
            r"(?:do|does|did|is|are|was|were|what|why|how|when|where|"
            r"which|who|should|shall|may|might|must)\b[^.!?]*\?.*$",
            "",
            pinned_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        pinned_text = re.sub(
            r"\s+for\s+(?:this\s+)?(?:conversation|chat|session|probe)[.!?]?\s*$",
            "",
            pinned_text,
            flags=re.IGNORECASE,
        )
        return pinned_text.rstrip(" .!?")

    head, sep, tail = text.partition(":")
    normalized = (
        f"{normalize_memory_intent_text(head)}{sep}{tail}"
        if sep
        else normalize_memory_intent_text(text)
    )

    pin_scope = (
        r"(?:\s+(?:for me|for later|for later in this session|"
        r"for later in this conversation|for later in this chat|"
        r"across restart|across restarts|after restart|after a restart|"
        r"across sessions|between sessions))?"
    )
    memory_object = r"(?:(?:this|the)\s+)?(?:phrase|codeword|word|token|detail|note|fact)?"
    # \s* not \s+: "Remember: I prefer tea" has no space before the colon, and
    # requiring one meant that turn pinned nothing at all — silently, because a
    # missing pin has no failure mode, it just never comes back later.
    patterns = (
        rf"^(?:please\s+)?remember\s*{memory_object}{pin_scope}\s*:\s*(.+)$",
        rf"^(?:please\s+)?remember\s+this{pin_scope}\s*:\s*(.+)$",
        rf"^don't forget(?:\s+this)?{pin_scope}\s*:\s*(.+)$",
        rf"^make note of this{pin_scope}\s*:\s*(.+)$",
    )
    for pattern in patterns:
        match = re.match(pattern, normalized, flags=re.IGNORECASE | re.DOTALL)
        if match and authored(0, len(head) + len(sep)):
            pinned = _clean_pinned_memory(match.group(1))
            return pinned[:240] if pinned else None

    # A discourse anchor such as "Remember the uncertainty you just named.
    # How would that change your decision?" asks the cognitive path to use
    # recent context; it is not a memory-write command. Explicit colon/object
    # forms above still pin, including multi-sentence facts.
    if re.search(
        r"[.!?]\s+(?:how|what|why|where|when|who|would|could|can|does|do|is|are)\b",
        original_matching,
        flags=re.IGNORECASE,
    ):
        return None

    prefixed_object = r"(?:(?:this|the)\s+)?(?:phrase|codeword|word|token|detail|note|fact)"
    prefixed_patterns = (
        rf"\b(?:please\s+)?remember\s+{prefixed_object}\s+(.+)$",
        rf"\b(?:please\s+)?remember\s+that{pin_scope}\s+(.+)$",
    )
    for pattern in prefixed_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if (not match or not authored(match.start(), match.start(1))
                or not _directed_pin_prefix(text, match)):
            continue
        payload = " ".join(match.group(1).split()).replace("’", "'").replace("‘", "'")
        pinned = _clean_pinned_memory(payload)
        if re.match(r"^(?:what|when|where|who|why|how)\b", pinned, flags=re.IGNORECASE):
            continue
        return pinned[:240] if pinned else None

    natural_patterns = (
        rf"^(?:please\s+)?remember\s+that{pin_scope}\s+(.+)$",
        r"^(?:please\s+)?remember\s+((?:my|the|our)\s+.+)$",
        rf"^don['’]?t forget\s+that{pin_scope}\s+(.+)$",
        rf"^make\s+(?:a\s+)?note\s+that{pin_scope}\s+(.+)$",
    )
    for pattern in natural_patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE | re.DOTALL)
        if not match or not authored(0, match.start(1)):
            continue
        payload = " ".join(match.group(1).split()).replace("’", "'").replace("‘", "'")
        pinned = _clean_pinned_memory(payload)
        if re.match(r"^(?:what|when|where|who|why|how)\b", pinned, flags=re.IGNORECASE):
            continue
        return pinned[:240] if pinned else None
    return None


def _is_anaphoric_session_memory_pin_request(user_message: str) -> bool:
    """True when the user asks Aura to hold the current thread without restating it."""

    text = normalize_memory_intent_text(_normalize_user_message(user_message)).rstrip(" .!?")
    if not text:
        return False
    if _extract_session_memory_pin_request(user_message):
        return False
    # Anaphoric writes require a command/request at the start of the utterance.
    # Substring matching used to turn capability questions such as "what are
    # you, and will you remember this tomorrow?" into silent writes of the
    # previous exchange. Accept polite request modals, but not predictive
    # questions beginning with "will/do/did you".
    command_text = re.sub(
        r"^(?:can|could|would)\s+you\s+(?:please\s+)?",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    command_text = re.sub(r"^please\s+", "", command_text, count=1, flags=re.IGNORECASE)
    markers = (
        "hold this thought",
        "hold that thought",
        "keep this thought",
        "keep that thought",
        "pin this thought",
        "pin that thought",
        "save this thought",
        "save that thought",
        "remember it",
        "remember this",
        "remember that",
        "dont forget it",
        "don't forget it",
        "dont forget this",
        "don't forget this",
        "dont forget that",
        "don't forget that",
    )

    def _marker_bounded(candidate: str, marker: str) -> bool:
        # The marker must end at a word boundary — a space OR sentence
        # punctuation ("Hold this thought. And remember it." was refused
        # because only "<marker> " matched, never "<marker>.").
        if not candidate.startswith(marker):
            return False
        rest = candidate[len(marker) :]
        return rest == "" or rest[0] in " .,!;:"

    if not any(_marker_bounded(command_text, marker) for marker in markers):
        return False
    # A follow-up question is a discourse anchor, not a memory-write command.
    if re.search(
        r"[.!?]\s+(?:how|what|why|where|when|who|would|could|can|does|do|is|are)\b",
        str(user_message or ""),
        flags=re.IGNORECASE,
    ):
        return False
    return True


def _is_session_memory_recall_request(user_message: str) -> bool:
    text = normalize_memory_intent_text(_normalize_user_message(user_message))
    if not text:
        return False
    markers = (
        "what codeword did i just give you",
        "what codeword did i give you",
        "what was the codeword i gave you",
        "what is the codeword i gave you",
        "what codeword did i ask you to remember",
        "what was the codeword",
        "what is the codeword",
        "what token did i just give you",
        "what token did i give you",
        "what token did i ask you to remember",
        "what phrase did i just ask you to remember",
        "what phrase did i ask you to remember",
        "what note did i ask you to remember",
        "what note did i tell you to remember",
        "what did i ask you to remember",
        "what did i ask you to remember in this conversation",
        "what did i ask you to remember in this chat",
        "what phrase did i tell you to remember",
        "what was the phrase from earlier",
        "what was the phrase from earlier in this probe",
        "what was the phrase from earlier in this conversation",
        "what phrase from earlier",
        "what did i tell you to remember",
        "what did you store for me earlier in this session",
        "what did you pin for later in this session",
    )
    return any(marker in text for marker in markers)


_RECALL_MATCH_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "my",
        "your",
        "our",
        "his",
        "her",
        "their",
        "its",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "was",
        "were",
        "is",
        "are",
        "did",
        "do",
        "does",
        "have",
        "has",
        "had",
        "i",
        "you",
        "we",
        "me",
        "gave",
        "give",
        "given",
        "told",
        "tell",
        "said",
        "say",
        "earlier",
        "before",
        "again",
        "that",
        "this",
        "it",
        "and",
        "or",
        "of",
        "to",
        "for",
        "in",
        "on",
        "at",
        "with",
        "about",
        "number",
        "remember",
        "quick",
        "check",
        "just",
        "back",
        "recall",
        "please",
        "thing",
    }
)


def _content_recall_matches_pin(user_message: str, pinned_content: str) -> bool:
    """Whether a durable pin is plausibly what this recall question is asking for.

    A pin about tea must not answer a question about a codename. Topic words
    shared between the question and the pin are the evidence; without at least
    one, the honest miss is still the right reply.
    """

    def _topic_words(text: str) -> set[str]:
        words = re.findall(r"[a-z0-9][a-z0-9'-]*", str(text or "").lower())
        return {word for word in words if len(word) > 2 and word not in _RECALL_MATCH_STOPWORDS}

    question_words = _topic_words(user_message)
    pin_words = _topic_words(pinned_content)
    return bool(question_words and pin_words and (question_words & pin_words))


def _is_cross_session_memory_recall_request(user_message: str) -> bool:
    """True when the user explicitly asks for a pin from *before a restart* or a
    *previous session*.

    This is the only signal that unlocks cross-session durable recall. A bare
    recall ("what codeword did I give you") stays scoped to the current session,
    so distinct concurrent sessions remain isolated
    (test_session_memory_pin_isolation_by_session_id). But a durable pin must
    survive a reboot — and a reboot starts a *new* session id — so when the user
    references the restart, we let the durable ledger answer across sessions
    (live_boot_proof.exercise_restart_continuity_turn / tasks #22, #28).
    """
    text = normalize_memory_intent_text(_normalize_user_message(user_message))
    if not text:
        return False
    markers = (
        "before restart",
        "before the restart",
        "before a restart",
        "across restart",
        "across the restart",
        "across a restart",
        "after restart",
        "after the restart",
        "before you restarted",
        "before we restarted",
        "after you restarted",
        "before reboot",
        "before the reboot",
        "before you rebooted",
        "after reboot",
        "after the reboot",
        "before you were restarted",
        "from before the restart",
        "previous session",
        "prior session",
        "earlier session",
        "last session",
        "a previous session",
        "from a previous session",
    )
    return any(marker in text for marker in markers)


def _is_session_memory_context_change_request(user_message: str) -> bool:
    text = normalize_memory_intent_text(_normalize_user_message(user_message))
    if not text:
        return False
    return bool(
        re.search(
            r"\bwhat changed\b.*\b(?:conversation|chat|thread)\b.*"
            r"\b(?:after|since|when)\b.*\b(?:gave|told|asked|shared|mentioned)\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def _session_memory_pin_ledger_path() -> Path:
    from core.config import config

    return config.paths.data_dir / "memory" / SESSION_PIN_LEDGER_FILENAME


@lru_cache(maxsize=2)
def _session_memory_pin_cipher(*, create_if_missing: bool = False) -> SessionPinCipher:
    """Resolve the Keychain-custodied pin cipher once per runtime."""

    return SessionPinCipher.from_system(create_if_missing=create_if_missing)


def _session_memory_pin_binding(
    *,
    session_id: str = "",
    principal_id: str = "",
    principal_surface: str = "",
    inherit_context: bool = True,
) -> tuple[str, str]:
    if inherit_context:
        principal, surface = _chat_memory_identity(
            principal_id=principal_id,
            principal_surface=principal_surface,
        )
    else:
        principal = " ".join(str(principal_id or "").strip().split())[:160]
        surface = str(principal_surface or "").strip().casefold()[:32]
    if principal and surface:
        return principal, surface
    safe_session_id = str(session_id or "")[:64]
    if safe_session_id and not principal:
        digest = hashlib.sha256(safe_session_id.encode("utf-8")).hexdigest()
        return f"session:{digest}", "session"
    return "", ""


def _seal_session_memory_pin_record(
    content: str,
    source: str,
    timestamp: str,
    *,
    session_id: str = "",
    principal_id: str = "",
    principal_surface: str = "",
    cipher: SessionPinCipher | None = None,
) -> dict[str, str]:
    safe_principal_id, safe_surface = _session_memory_pin_binding(
        session_id=session_id,
        principal_id=principal_id,
        principal_surface=principal_surface,
    )
    if cipher is None:
        ledger = SessionPinLedger(_session_memory_pin_ledger_path())
        with ledger.transaction():
            cipher = _session_pin_cipher_for_snapshot(ledger.read_snapshot(), writing=True)
    return cipher.seal(
        content=content,
        source=source,
        timestamp=timestamp,
        session_id=str(session_id or "")[:64],
        principal_id=safe_principal_id,
        principal_surface=safe_surface,
    )


def _migrate_session_memory_pin_ledger_locked(
    snapshot: SessionPinLedgerSnapshot,
    cipher: SessionPinCipher,
) -> tuple[list[dict[str, str]], list[dict[str, str]], bool, int, bool]:
    """Canonicalize a bounded snapshot before append or recall."""

    migrated: list[dict[str, str]] = []
    opened_rows: list[tuple[dict[str, str], bool]] = []
    changed = snapshot.truncated or snapshot.permissions_repair_required
    dropped = 1 if snapshot.truncated else 0
    unreadable_envelope = False
    for line in snapshot.lines:
        if not line.strip():
            changed = True
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            changed = True
            dropped += 1
            continue
        if not isinstance(record, dict):
            changed = True
            dropped += 1
            continue
        if record.get("schema") == SESSION_PIN_ENVELOPE_SCHEMA:
            try:
                opened = cipher.open(record)
            except SessionPinCipherError:
                # This may be an earlier key that can be recovered. The
                # caller can read authenticated siblings, but cannot replace
                # the ledger with just the rows it was able to decrypt.
                unreadable_envelope = True
                continue
            canonical_envelope = {
                key: str(record.get(key) or "")
                for key in (
                    "schema",
                    "key_id",
                    "record_id",
                    "nonce_b64",
                    "ciphertext_b64",
                )
            }
            if canonical_envelope != record:
                changed = True
            migrated.append(canonical_envelope)
            opened_rows.append((opened, True))
            continue
        if record.get("schema") != "aura.session_memory_pin.v2":
            changed = True
            dropped += 1
            continue
        content = str(record.get("content") or "").strip()
        if not content:
            changed = True
            dropped += 1
            continue
        session_id = str(record.get("session_id") or "")[:64]
        principal_id, surface = _session_memory_pin_binding(
            session_id=session_id,
            principal_id=str(record.get("principal_id") or ""),
            principal_surface=str(record.get("principal_surface") or ""),
            inherit_context=False,
        )
        if not principal_id or not surface:
            # Preserve the information under encryption without assigning an
            # unowned historical record to the next caller who happens to ask.
            digest = hashlib.sha256(line.encode("utf-8")).hexdigest()
            principal_id = f"legacy-unbound:{digest}"
            surface = "legacy_unbound"
        envelope = cipher.seal(
            content=content,
            source=str(record.get("source") or ""),
            timestamp=str(record.get("timestamp") or ""),
            session_id=session_id,
            principal_id=principal_id,
            principal_surface=surface,
        )
        migrated.append(envelope)
        opened_rows.append((cipher.open(envelope), False))
        changed = True
    readable = [opened for opened, already_sealed in opened_rows if already_sealed or not unreadable_envelope]
    return migrated, readable, changed, dropped, unreadable_envelope


def _session_pin_cipher_for_snapshot(snapshot: SessionPinLedgerSnapshot, *, writing: bool) -> SessionPinCipher:
    """Allow key creation only for a new ledger or an observed plaintext migration."""
    schemas: set[str] = set()
    for line in snapshot.lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("schema"), str):
            schemas.add(row["schema"])
    may_create = (
        not snapshot.truncated and SESSION_PIN_ENVELOPE_SCHEMA not in schemas
        and (writing or "aura.session_memory_pin.v2" in schemas)
    )
    return _session_memory_pin_cipher(create_if_missing=may_create)


def _append_session_memory_pin_ledger(
    content: str,
    source: str,
    timestamp: str,
    *,
    session_id: str = "",
    principal_id: str = "",
    principal_surface: str = "",
) -> bool:
    try:
        path = _session_memory_pin_ledger_path()
        if not str(content or "").strip():
            return False
        ledger = SessionPinLedger(path)
        with ledger.transaction():
            snapshot = ledger.read_snapshot()
            cipher = _session_pin_cipher_for_snapshot(snapshot, writing=True)
            records, _, _changed, dropped, unreadable = _migrate_session_memory_pin_ledger_locked(snapshot, cipher)
            if unreadable:
                raise SessionPinLedgerError("session_pin_ledger_contains_unreadable_ciphertext")
            record = _seal_session_memory_pin_record(
                content,
                source,
                timestamp,
                session_id=session_id,
                principal_id=principal_id,
                principal_surface=principal_surface,
                cipher=cipher,
            )
            records.append(record)
            ledger.commit_records(records[-_SESSION_MEMORY_PIN_LEDGER_LIMIT:])
        if dropped:
            logger.warning(
                "Dropped malformed or truncated session-memory ledger row(s) "
                "during encrypted migration"
            )
        return True
    except (
        *_CHAT_RECOVERABLE_ERRORS,
        SessionPinCipherError,
        SessionPinLedgerError,
    ) as exc:
        record_degradation("chat.session_memory_pin", exc)
        logger.debug("Durable session memory pin ledger write skipped: %s", exc)
        return False


def _append_session_memory_pin_ledger_guarded(
    content: str,
    source: str,
    timestamp: str,
    *,
    session_id: str = "",
    principal_id: str = "",
    principal_surface: str = "",
) -> bool:
    """Append the session pin ledger without letting fallback logging crash chat."""

    try:
        return bool(
            _append_session_memory_pin_ledger(
                content,
                source,
                timestamp,
                session_id=session_id,
                principal_id=principal_id,
                principal_surface=principal_surface,
            )
        )
    except TypeError as exc:
        if not any(
            name in str(exc) for name in ("session_id", "principal_id", "principal_surface")
        ):
            record_degradation("chat.session_memory_pin", exc)
            logger.debug("Durable session memory pin ledger append failed: %s", exc)
            return False
        if principal_id or principal_surface:
            record_degradation("chat.session_memory_pin", exc)
            logger.warning(
                "Principal-bound session memory pin append rejected a legacy writer; "
                "the identity binding was not discarded."
            )
            return False
        try:
            return bool(_append_session_memory_pin_ledger(content, source, timestamp))
        except _CHAT_RECOVERABLE_ERRORS as legacy_exc:
            record_degradation("chat.session_memory_pin", legacy_exc)
            logger.debug(
                "Durable session memory pin legacy ledger append skipped: %s",
                legacy_exc,
            )
            return False
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.session_memory_pin", exc)
        logger.debug("Durable session memory pin ledger append failed: %s", exc)
        return False


def _recall_session_memory_pin_from_ledger(
    *,
    session_id: str = "",
    cross_session: bool = False,
    principal_id: str = "",
    principal_surface: str = "",
) -> dict[str, str] | None:
    try:
        path = _session_memory_pin_ledger_path()
        ledger = SessionPinLedger(path)
        if not ledger.read_snapshot().lines:
            return None
        with ledger.transaction():
            snapshot = ledger.read_snapshot()
            cipher = _session_pin_cipher_for_snapshot(snapshot, writing=False)
            records, opened_rows, changed, dropped, unreadable = _migrate_session_memory_pin_ledger_locked(snapshot, cipher)
            if changed and not unreadable:
                ledger.commit_records(records)
        if unreadable:
            logger.warning("Preserved the session-memory ledger because some encrypted rows could not be read.")
        if dropped and not unreadable:
            logger.warning(
                "Dropped malformed or truncated session-memory ledger row(s) "
                "during encrypted migration"
            )
        for opened in reversed(opened_rows[-_SESSION_MEMORY_PIN_LEDGER_LIMIT:]):
            expected_session_id = str(session_id or "")[:64]
            recalled = _session_memory_pin_from_record(
                {**opened, "session_memory_pin": True},
                session_id=expected_session_id,
                cross_session=cross_session,
                principal_id=principal_id,
                principal_surface=principal_surface,
                allow_plaintext=True,
            )
            if recalled:
                recalled["storage"] = "durable"
                return recalled
    except (
        *_CHAT_RECOVERABLE_ERRORS,
        SessionPinCipherError,
        SessionPinLedgerError,
    ) as exc:
        record_degradation("chat.session_memory_pin", exc)
        logger.debug("Durable session memory pin ledger recall skipped: %s", exc)
    return None


def _chat_memory_identity(
    *,
    principal_id: str = "",
    principal_surface: str = "",
) -> tuple[str, str]:
    from core.conversation.our_shared_past import current_shared_past_scope

    scope = current_shared_past_scope()
    bound_principal = scope.principal_id if scope is not None else _CHAT_REQUEST_PRINCIPAL.get()
    bound_surface = scope.principal_surface if scope is not None else _CHAT_REQUEST_SURFACE.get()
    principal = " ".join(str(principal_id or bound_principal or "").strip().split())[:160]
    surface = str(principal_surface or bound_surface or "").strip().casefold()[:32]
    return principal, surface


def _cross_session_memory_recall_allowed(user_message: str) -> bool:
    principal_id, principal_surface = _chat_memory_identity()
    return bool(
        principal_surface == "owner"
        and principal_id
        and _is_cross_session_memory_recall_request(user_message)
    )


async def _store_session_memory_pin(
    content: str,
    source: str,
    *,
    session_id: str = "",
    principal_id: str = "",
    principal_surface: str = "",
) -> bool:
    pinned = str(content or "").strip()
    if not pinned:
        return False
    timestamp = datetime.now(tz=UTC).isoformat()
    safe_session_id = str(session_id or "")[:64]
    safe_principal_id, safe_principal_surface = _session_memory_pin_binding(
        session_id=safe_session_id,
        principal_id=principal_id,
        principal_surface=principal_surface,
    )
    ledger_ok = False
    async with _get_convo_lock():
        _session_memory_pins.append(
            {
                "content": pinned[:240],
                "source": str(source or "").strip()[:512],
                "timestamp": timestamp,
                "session_id": safe_session_id,
                "principal_id": safe_principal_id,
                "principal_surface": safe_principal_surface,
            }
        )
        if len(_session_memory_pins) > 100:
            _session_memory_pins.pop(0)
    try:
        sealed_record = await asyncio.to_thread(
            _seal_session_memory_pin_record,
            pinned,
            source,
            timestamp,
            session_id=safe_session_id,
            principal_id=safe_principal_id,
            principal_surface=safe_principal_surface,
        )
        memory_facade = ServiceContainer.get("memory_facade", default=None)
        if memory_facade is None or not hasattr(memory_facade, "add_memory"):
            ledger_ok = await asyncio.to_thread(
                _append_session_memory_pin_ledger_guarded,
                pinned,
                source,
                timestamp,
                session_id=safe_session_id,
                principal_id=safe_principal_id,
                principal_surface=safe_principal_surface,
            )
            return bool(ledger_ok)
        result = memory_facade.add_memory(
            SESSION_PIN_INDEX_CONTENT,
            metadata={
                "source": "session_memory_pin",
                "family": "episodic",
                "kind": "explicit_user_memory_pin",
                "session_memory_pin": True,
                "session_memory_pin_envelope": sealed_record,
                "session_memory_pin_envelope_schema": SESSION_PIN_ENVELOPE_SCHEMA,
                "importance": 0.9,
                "identity_relevant": True,
                "explicit_memory_request": True,
                "provenance_source": "user_explicit",
                "confidence": 1.0,
            },
        )
        if hasattr(result, "__await__"):
            result = await result
        if not bool(result):
            ledger_ok = await asyncio.to_thread(
                _append_session_memory_pin_ledger_guarded,
                pinned,
                source,
                timestamp,
                session_id=safe_session_id,
                principal_id=safe_principal_id,
                principal_surface=safe_principal_surface,
            )
            return bool(ledger_ok)
        ledger_ok = await asyncio.to_thread(
            _append_session_memory_pin_ledger_guarded,
            pinned,
            source,
            timestamp,
            session_id=safe_session_id,
            principal_id=safe_principal_id,
            principal_surface=safe_principal_surface,
        )
        if not ledger_ok:
            logger.warning(
                "Session memory pin accepted by memory facade but ledger append failed; "
                "canonical memory remains authoritative."
            )
        return True
    except (*_CHAT_RECOVERABLE_ERRORS, SessionPinCipherError) as exc:
        record_degradation("chat.session_memory_pin", exc)
        logger.debug("Durable session memory pin write skipped: %s", exc)
        if not ledger_ok:
            ledger_ok = await asyncio.to_thread(
                _append_session_memory_pin_ledger_guarded,
                pinned,
                source,
                timestamp,
                session_id=safe_session_id,
                principal_id=safe_principal_id,
                principal_surface=safe_principal_surface,
            )
        return bool(ledger_ok)


def _session_memory_pin_from_record(
    item: Any,
    *,
    session_id: str = "",
    cross_session: bool = False,
    principal_id: str = "",
    principal_surface: str = "",
    allow_plaintext: bool = False,
) -> dict[str, str] | None:
    if not isinstance(item, dict):
        return None
    metadata = item.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    envelope = metadata.get("session_memory_pin_envelope") or item.get(
        "session_memory_pin_envelope"
    )
    if envelope is not None:
        if not isinstance(envelope, dict):
            return None
        try:
            opened = _session_memory_pin_cipher().open(envelope)
        except SessionPinCipherError as exc:
            record_degradation("chat.session_memory_pin", exc)
            return None
        item = {**opened, "session_memory_pin": True}
        metadata = {}
        allow_plaintext = True
    if not allow_plaintext:
        # Durable plaintext pins predate the encrypted store. They remain
        # ineligible for recall so a copied database row cannot bypass the
        # principal-bound envelope contract. The JSONL migration preserves
        # usable legacy rows under encryption.
        return None
    expected_session_id = str(session_id or "")[:64]
    expected_principal_id, expected_surface = _session_memory_pin_binding(
        session_id=expected_session_id,
        principal_id=principal_id,
        principal_surface=principal_surface,
    )
    record_principal_id = " ".join(
        str(metadata.get("principal_id") or item.get("principal_id") or "").strip().split()
    )[:160]
    record_surface = (
        str(metadata.get("principal_surface") or item.get("principal_surface") or "")
        .strip()
        .casefold()[:32]
    )
    record_session_id = str(
        metadata.get("chat_session_id")
        or metadata.get("session_id")
        or item.get("chat_session_id")
        or item.get("session_id")
        or ""
    )[:64]
    # Default: a pin only belongs to the session that set it, so distinct
    # concurrent sessions stay isolated. ``cross_session`` is the explicit
    # opt-in (the user asked about a pin from *before a restart*), which is the
    # only path that may return another session's durable pin.
    if not expected_principal_id or not expected_surface:
        return None
    if not record_principal_id or not record_surface:
        return None
    if record_principal_id != expected_principal_id or record_surface != expected_surface:
        return None
    if cross_session and (expected_surface != "owner" or not expected_principal_id):
        return None
    if not cross_session and expected_session_id and record_session_id != expected_session_id:
        return None
    content = str(
        metadata.get("session_memory_pin_content") or item.get("session_memory_pin_content") or ""
    ).strip()
    raw = str(item.get("content") or item.get("text") or "").strip()
    if not content and bool(item.get("session_memory_pin")):
        content = raw
    if not content:
        match = re.search(r"\bSession memory pin:\s*(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip().strip("\"'“”").rstrip(" .!?")
    if not content:
        return None
    return {
        "content": content[:240],
        "source": str(
            metadata.get("source_utterance")
            or metadata.get("source")
            or item.get("source")
            or "durable_memory"
        )[:512],
        "timestamp": str(metadata.get("timestamp") or item.get("timestamp") or ""),
        "session_id": record_session_id,
        "principal_id": record_principal_id,
        "principal_surface": record_surface,
        "storage": "durable",
    }


async def _recall_durable_session_memory_pin(
    *,
    session_id: str = "",
    cross_session: bool = False,
    principal_id: str = "",
    principal_surface: str = "",
) -> dict[str, str] | None:
    safe_session_id = str(session_id or "")[:64]
    safe_principal_id, safe_principal_surface = _session_memory_pin_binding(
        session_id=safe_session_id,
        principal_id=principal_id,
        principal_surface=principal_surface,
    )
    try:
        ledger_recall = await _await_bounded_chat_blocking(
            _recall_session_memory_pin_from_ledger,
            session_id=safe_session_id,
            cross_session=cross_session,
            principal_id=safe_principal_id,
            principal_surface=safe_principal_surface,
            timeout_s=_CHAT_BLOCKING_PREFLIGHT_TIMEOUT_S,
            operation_name="session_memory_pin_ledger_recall",
            completion_grace_s=0.75,
        )
    except TimeoutError as exc:
        logger.debug(
            "%s unavailable (%s: %s); the pin ledger did not answer inside its budget",
            "it",
            type(exc).__name__,
            exc,
        )
        ledger_recall = None
    if ledger_recall:
        return ledger_recall
    try:
        memory_facade = ServiceContainer.get("memory_facade", default=None)
        if memory_facade is None:
            return None
        search = getattr(memory_facade, "search", None) or getattr(
            memory_facade, "query_memory", None
        )
        if not callable(search):
            return None
        result = search("session memory pin explicit user remember", limit=8)
        records = await result if hasattr(result, "__await__") else result
        for item in list(records or []):
            recalled = _session_memory_pin_from_record(
                item,
                session_id=safe_session_id,
                cross_session=cross_session,
                principal_id=safe_principal_id,
                principal_surface=safe_principal_surface,
            )
            if recalled:
                return recalled
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.session_memory_pin", exc)
        logger.debug("Durable session memory pin recall skipped: %s", exc)
    return None


async def _recall_session_memory_pin(
    *,
    session_id: str = "",
    cross_session: bool = False,
    principal_id: str = "",
    principal_surface: str = "",
) -> dict[str, str] | None:
    safe_session_id = str(session_id or "")[:64]
    safe_principal_id, safe_principal_surface = _session_memory_pin_binding(
        session_id=safe_session_id,
        principal_id=principal_id,
        principal_surface=principal_surface,
    )
    async with _get_convo_lock():
        for latest in reversed(_session_memory_pins):
            recalled = _session_memory_pin_from_record(
                {**latest, "session_memory_pin": True},
                session_id=safe_session_id,
                cross_session=cross_session,
                principal_id=safe_principal_id,
                principal_surface=safe_principal_surface,
                allow_plaintext=True,
            )
            if recalled:
                recalled["storage"] = "session"
                return recalled
    return await _recall_durable_session_memory_pin(
        session_id=safe_session_id,
        cross_session=cross_session,
        principal_id=safe_principal_id,
        principal_surface=safe_principal_surface,
    )


async def _build_memory_state_fastpath_reply(
    user_message: str,
    *,
    session_id: str = "",
    owner_session_restored: bool = False,
    as_evidence: bool = False,
    pasted: Sequence[tuple[int, int]] = (),
) -> tuple[str, str] | None:
    """Return deterministic memory/continuity state.

    Two callers want two different things from this. The cognitive-engine
    lane wants canonical memory state as EVIDENCE to ground a reply it will
    write itself (``as_evidence=True``); the fastpath lane wants the reply
    itself. Only the second has to prove the template covers the whole turn —
    evidence never silences anyone.
    """
    # A template may only answer a turn it FULLY covers.
    #
    # This path returns a deterministic sentence and ends the turn. That is
    # right for "remember X" and wrong for "remember X, and separately, what do
    # you think about Y" — the second half is a real question and the template
    # has nothing to say about it. Live 2026-07-27 the whole message was
    # swallowed as the thing to remember, and the reply was:
    #
    #   I have pinned "my project codename is HELIOTROPE, build 4471.
    #   Separately — do you think a system like you can actually prefer one
    #   thing over another, or is" in this session.
    #
    # Same shape as the self-condition template earlier in the day: a reflex
    # short-circuiting the model on a turn it only partially understood. When
    # the turn carries substantive content beyond the memory request, the
    # deterministic path stands down and the mind answers.
    #
    # Standing down is about the REPLY, not the memory: the fact is still
    # pinned, or "remember X, and separately Y" would answer Y and forget X.
    session_pin = _extract_session_memory_pin_request(user_message, pasted=pasted)
    if not as_evidence and session_pin and _turn_has_substance_beyond_memory_request(user_message, pinned=session_pin):
        await _store_session_memory_pin(session_pin, user_message, session_id=session_id)
        logger.info(
            "Pinned an explicit memory item (chars=%d) and left "
            "the reply to the mind: this turn asks for more than the memory "
            "template can answer.",
            len(session_pin),
        )
        return None
    if not session_pin and not pasted and _is_anaphoric_session_memory_pin_request(user_message):
        exchanges = await _recent_completed_conversation_exchanges(
            current_user_message=user_message,
            session_id=session_id,
            limit=2,
        )
        if exchanges:
            last = exchanges[-1]
            prior_aura = _clip_conversation_text(last.get("aura"), limit=180)
            prior_user = _clip_conversation_text(last.get("user"), limit=120)
            if prior_aura:
                if prior_user:
                    session_pin = f"Current thread: {prior_user} / Aura's thought: {prior_aura}"
                else:
                    session_pin = f"Aura's current thought: {prior_aura}"
            elif prior_user:
                session_pin = f"Current thread: {prior_user}"
    if session_pin:
        durable_ok = await _store_session_memory_pin(
            session_pin,
            user_message,
            session_id=session_id,
        )
        if not durable_ok:
            return (
                f'I can hold "{session_pin}" in this running session, but durable memory storage did not accept the write yet.',
                "session_memory_pin_transient",
            )
        return (
            f"I've pinned \"{session_pin}\" in durable session memory. Ask for it later and I'll pull it back directly.",
            "session_memory_pin",
        )

    if _is_session_memory_context_change_request(user_message):
        remembered = await _recall_session_memory_pin(session_id=session_id)
        if remembered and remembered.get("content"):
            return (
                "The concrete change is that I stored your explicit session note "
                f'"{remembered["content"]}" as durable conversation state, so later turns can refer back to it directly.',
                "session_memory_context_recall",
            )
        return "I don't have a pinned session note to compare against yet.", "session_memory_miss"

    if _is_session_memory_recall_request(user_message):
        cross_session = _cross_session_memory_recall_allowed(user_message)
        remembered = await _recall_session_memory_pin(
            session_id=session_id,
            cross_session=cross_session,
        )
        if remembered and remembered.get("content"):
            storage = str(remembered.get("storage") or "session")
            if cross_session and storage == "durable":
                source_label = "from durable memory across the restart"
            elif storage == "durable":
                source_label = "from durable memory"
            else:
                source_label = "in this session"
            return (
                f'The phrase you asked me to remember {source_label} was "{remembered["content"]}".',
                "session_memory_recall",
            )
        return "I don't have a pinned phrase from this session yet.", "session_memory_miss"

    owner_name_reply = _build_owner_name_recall_reply(
        user_message,
        owner_session_restored=owner_session_restored,
    )
    if owner_name_reply:
        return owner_name_reply, "owner_identity_recall"
    # A question about the conversation is hers to answer, from _what_the_conversation_holds_for beside her turn.
    return None


_OWNER_NAME_RECALL_MARKERS = (
    "do you know my name",
    "do you remember my name",
    "what is my name",
    "what's my name",
    "who am i",
    "who do you think i am",
    "do you know who i am",
)


def _is_owner_name_recall_request(user_message: str) -> bool:
    text = normalize_memory_intent_text(_normalize_user_message(user_message)).rstrip(" ?!.")
    return bool(text and any(marker in text for marker in _OWNER_NAME_RECALL_MARKERS))


def _resolve_primary_operator_name() -> str:
    try:
        identity_kernel = ServiceContainer.get("identity_kernel", default=None)
        if identity_kernel is not None and hasattr(identity_kernel, "get_current_identity"):
            current = identity_kernel.get_current_identity()
            if isinstance(current, dict):
                primary = str(current.get("primary_operator") or "").strip()
                if primary:
                    return primary
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.owner_identity", exc)
        logger.debug("IdentityKernel primary-operator lookup skipped: %s", exc)

    try:
        from core.identity.self_contract import SelfContract

        primary = str(
            SelfContract().get_relationship_constraints().get("primary_operator") or ""
        ).strip()
        if primary:
            return primary
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.owner_identity", exc)
        logger.debug("SelfContract primary-operator lookup skipped: %s", exc)

    return "the verified owner"


def _owner_session_is_verified(*, owner_session_restored: bool = False) -> bool:
    if owner_session_restored:
        return True
    try:
        from core.security.user_recognizer import get_user_recognizer

        recognizer = get_user_recognizer()
        if hasattr(recognizer, "is_session_verified") and recognizer.is_session_verified():
            return True
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.owner_identity", exc)
        logger.debug("UserRecognizer verification lookup skipped: %s", exc)

    try:
        from core.security.trust_engine import TrustLevel, get_trust_engine

        context = getattr(get_trust_engine(), "_context", None)
        level = getattr(context, "level", None)
        return bool(level == TrustLevel.SOVEREIGN)
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.owner_identity", exc)
        logger.debug("TrustEngine verification lookup skipped: %s", exc)
    return False


def _build_owner_name_recall_reply(
    user_message: str,
    *,
    owner_session_restored: bool = False,
) -> str | None:
    if not _is_owner_name_recall_request(user_message):
        return None
    if not _owner_session_is_verified(owner_session_restored=owner_session_restored):
        return (
            "I know the primary operator from my identity contract, but I should not expose "
            "that as the current speaker's identity until this session is owner-verified."
        )

    name = _resolve_primary_operator_name()
    return (
        f"Yes. You're {name}. I know that from the verified owner session and my identity "
        "contract, not from guessing at the last message."
    )


_CONVERSATION_RECALL_LAST_USER_MARKERS = (
    "can you remind me what i said",
    "can you remind me what i asked",
    "do you remember what i said",
    "do you remember what i asked",
    "do you remember my question",
    "what did i just say",
    "what did i just ask",
    "what did i tell you",
    "what was my last question",
    "what was my last message",
    "what did i ask you",
    "what did i say earlier",
    "what did i say before",
    "what was i asking",
    "what was i asking about",
    "what was the last thing i said",
    "what was i saying",
)

_CONVERSATION_RECALL_LAST_AURA_MARKERS = (
    "can you remind me what you said",
    "can you remind me what you answered",
    "do you remember what you said",
    "do you remember your answer",
    "what did you just say",
    "what did you answer",
    "what did you say earlier",
    "what did you say before",
    "what was your last answer",
    "what was your last message",
    "what did you tell me",
    "what was the last thing you said",
    "what were you saying",
)

_CONVERSATION_RECALL_RECENT_PAIR_MARKERS = (
    "summarize our last two messages",
    "summarize the last two messages",
    "summarize my last two messages",
    "recap our last two messages",
    "recap the last two messages",
    "repeat our last two messages",
    "repeat the last two messages",
)

_CONVERSATION_RECALL_TOPIC_MARKERS = (
    "can you remind me what we discussed",
    "can you remind me what we talked about",
    "what did we discuss",
    "what did we just discuss",
    "what have we discussed",
    "what did we talk about",
    "what did we just talk about",
    "what were we talking about",
    "what have we been talking about",
    "what are we talking about",
    "what was the thread",
    "what was the topic",
    "what was this conversation about",
    "what is this conversation about",
    "do you remember what we were discussing",
    "do you remember what we discussed",
    "remind me what we discussed",
    "remind me what we talked about",
    # NOT a bare "earlier in this conversation". Every other marker here is
    # a whole ask; that one is a time adverbial that can sit inside any
    # question at all. LIVE, 2026-09-21: "Name one thing you got wrong
    # earlier in this conversation" was classified `topic` and answered with
    # a transcript summary — which, in the same reply, quoted the wrong
    # answer she had been asked to name.
    "what did we discuss earlier in this conversation",
    "what were we discussing earlier in this conversation",
    "summarize our conversation",
    "summarize what we have discussed",
)

_CONVERSATION_RECALL_CONTENT_RE = re.compile(
    r"\bearlier\b.{0,120}\bi\s+(?:gave|told|mentioned|said|asked)\b"
    r"|\bi\s+(?:gave|told|mentioned)\s+you\b.{0,120}\b(?:earlier|before|a\s+while\s+(?:ago|back))\b"
    r"|\bwhat\s+(?:was|is|were)\s+(?:the|my|that|it)\b.{0,120}"
    r"\b(?:i\s+(?:gave|told|mentioned|said)|asked\s+you\s+to\s+(?:keep|remember))\b"
    r"|\b(?:what|which)\s+\w[\w\s'-]{0,50}\bdid\s+i\s+"
    r"(?:say|give|tell|mention|pick|choose)\b"
    r"|\basked\s+you\s+to\s+keep\s+in\s+mind\b.{0,80}\bwhat\s+was\b",
    re.IGNORECASE,
)


#: The ask is about HER words — "what was the reason you gave", "what did
#: you tell me". The transcript composer quotes his messages; a question
#: about her answer has no composed form and goes to the model with the
#: history. LIVE 2026-09-16: "Earlier today I asked you about ... what was
#: the key reason you gave?" classified as a content recall of his message.
#: A second entry, for the same reason one level out. The verbs above are
#: about what she SAID; a question can be about what she DID — got wrong,
#: missed, changed her mind on — and that is no more a request for a
#: transcript than the first kind. LIVE 2026-09-21, and the composed reply
#: quoted the very answer it was being asked to judge.
_CONVERSATION_RECALL_HER_WORDS_RE = re.compile(
    r"\b(?:you|aura)\s+(?:gave|said|told|explained|answered|recommended|suggested|"
    r"wrote|replied|concluded|argued|claimed)\b"
    r"|\b(?:you|aura)\s+(?:got|had|were|was)\b.{0,24}\b(?:wrong|right|mistaken|off)\b"
    r"|\b(?:you|aura)\s+(?:missed|misread|forgot|contradicted|changed)\b"
    r"|\byour\s+(?:answer|reply|reason|reasoning|explanation|recommendation|point|"
    r"argument|mistake|error)\b",
    re.IGNORECASE,
)


def _classify_conversation_recall_request(user_message: str) -> str:
    text = normalize_memory_intent_text(_normalize_user_message(user_message)).rstrip(" ?!.")
    if not text:
        return ""
    if any(marker in text for marker in _CONVERSATION_RECALL_LAST_AURA_MARKERS):
        return "last_aura"
    if _CONVERSATION_RECALL_HER_WORDS_RE.search(text):
        return ""
    if _CONVERSATION_RECALL_CONTENT_RE.search(text):
        return "content"
    if any(marker in text for marker in _CONVERSATION_RECALL_RECENT_PAIR_MARKERS):
        return "recent_pair"
    if re.search(
        r"\b(?:what\s+(?:were|are)|remind\s+me|tell\s+me|show\s+me|repeat|recap|summarize)"
        r"\b.{0,80}\blast\s+two\s+messages\b",
        text,
    ):
        return "recent_pair"
    if re.search(
        r"\bwhat\b.{0,100}\bdid\s+i\s+just\s+ask\s+you\s+to\s+"
        r"(?:invent|create|make|define|write|draft|describe|summarize|explain)\b",
        text,
    ):
        return "last_user"
    if any(marker in text for marker in _CONVERSATION_RECALL_LAST_USER_MARKERS):
        return "last_user"
    if any(marker in text for marker in _CONVERSATION_RECALL_TOPIC_MARKERS):
        return "topic"
    return ""


def _clip_conversation_text(text: Any, *, limit: int = 420) -> str:
    clipped = " ".join(str(text or "").strip().split())
    if len(clipped) <= limit:
        return clipped
    if limit <= 3:
        return clipped[: max(0, limit)]
    return clipped[: limit - 3].rstrip() + "..."


def _conversation_record_visible_to_principal(
    record: dict[str, Any],
    *,
    principal_id: str,
    principal_surface: str,
) -> bool:
    """Authorize a personal conversation record before it becomes context.

    Legacy unbound records predate principal-aware persistence. Only the local
    owner may adopt or read those records; paired surfaces require an exact
    principal and surface match.
    """

    if not principal_id or not principal_surface:
        return True
    record_principal = " ".join(
        str(record.get("principal_id") or record.get("user_id") or "").strip().split()
    )[:160]
    record_surface = str(record.get("principal_surface") or "").strip().casefold()[:32]
    if record_principal:
        if record_principal != principal_id:
            return False
        if not record_surface:
            return principal_surface == "owner"
        return record_surface == principal_surface
    return principal_surface == "owner"


from interface.routes.chat_unasked import (  # noqa: E402 - moved out; registered here as before
    _keep_what_she_said_unasked,
    _last_said_at,
    _said_after,
)

_keep_with(_keep_what_she_said_unasked)


def _work_episode(remarks: Sequence[dict[str, Any]], work_subject_id: str | None) -> dict[str, Any]:
    """Project the single verified result bound to this acknowledged Work."""
    if not work_subject_id:
        return {}
    from core.conversation.action_episode import ActionEpisode
    from core.runtime.work_somebody_asked_for import WORK_ORIGIN

    episodes = [
        episode for row in remarks
        if isinstance(row, dict) and row.get("work_subject_id") == work_subject_id
        and (row.get("origin") == WORK_ORIGIN or row.get("from_work") is True)
        and (episode := ActionEpisode.from_dict(row.get("action_episode"))) is not None
        and episode.authority_proven
    ]
    return {"action_episode": episodes[0].to_dict()} if len(episodes) == 1 else {}


def _keep_identified_dialogue(
    text: list[str], remarks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Carry occurrence identities only when every displayed remark has one."""
    if len(remarks) != len(text) or not remarks or any(not item.get("id") for item in remarks):
        return {}
    return {"identified_dialogue": tuple((item["id"], item["at"], words)
                                         for item, words in zip(remarks, text, strict=True))}


def _merge_identified_dialogue(live: dict[str, Any], durable: dict[str, Any]) -> dict[str, Any]:
    from core.conversation.sitting import when

    if (live.get("session_id"), live.get("user"), live.get("aura")) != (
        durable.get("session_id"), durable.get("user"), durable.get("aura")
    ):
        return live
    stored = durable.get("identified_dialogue")
    if not stored or (live.get("said_after") and not live.get("identified_dialogue")):
        return live
    by_id = {item[0]: item for item in live.get("identified_dialogue", ())}
    by_id.update((item[0], item) for item in stored)
    ordered = tuple(sorted(by_id.values(), key=lambda item: (when(item[1]) or 0.0, item[0])))
    return stamp_runtime_payload({
        **live, "said_after": [item[2] for item in ordered],
        "last_said_at": max(when(item[1]) or 0.0 for item in ordered), "identified_dialogue": ordered,
    })


async def _recent_completed_conversation_exchanges(
    *,
    current_user_message: str,
    session_id: str = "",
    limit: int = 6,
    allow_cross_session: bool = True,
    desktop_host: str | None = None,
    before: float | None = None,
    include_unanswered_work: bool = False,
) -> list[dict[str, Any]]:
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.transcript_scope import (
        desktop_transcript_host, exchange_completed_before, in_exchange_order, recorded_at_or_after, recorded_before,
    )
    from core.runtime.executors import run_blocking_io
    from core.runtime.what_is_not_to_be_read import CannotTellError, readable_suffix_start, times_not_to_be_read

    safe_session_id = str(session_id or "")[:64]
    principal_id, principal_surface = _chat_memory_identity()
    scope = current_shared_past_scope()
    if scope is not None:
        if (not scope.session_id or not principal_id or not principal_surface
                or safe_session_id and safe_session_id != scope.session_id):
            return []
        if desktop_host is not None and desktop_host != scope.desktop_host:
            return []
        safe_session_id = scope.session_id
        desktop_host = scope.desktop_host if allow_cross_session else None
        allow_cross_session = desktop_host is not None
        before = scope.admitted_at if before is None else min(scope.admitted_at, before)
    elif safe_session_id and allow_cross_session:
        if desktop_host is None and principal_surface != "paired_device":
            desktop_host = desktop_transcript_host(safe_session_id)
        allow_cross_session = desktop_host is not None
    horizon = before if before is not None else datetime.now(UTC).timestamp()
    try:
        unreadable = await run_blocking_io(times_not_to_be_read, timeout_s=0.5, label="conversation_read_policy")
    except (CannotTellError, TimeoutError):
        return []
    since = readable_suffix_start(horizon, unreadable)
    if since is not None:
        if since >= horizon:
            return []
        before = horizon
    limit = max(1, int(limit))
    async with _get_convo_lock():
        completed = []
        for entry in reversed(_conversation_log):
            if str(entry.get("status") or "complete").strip().lower() != "complete":
                continue
            if before is not None:
                if not exchange_completed_before(entry, before):
                    continue
                if entry.get("regenerated") and not recorded_before(entry.get("regenerated_at"), before):
                    # The saved revision ledger can supply the earlier wording.
                    continue
            if since is not None and not (
                recorded_at_or_after(entry.get("timestamp"), since)
                and recorded_at_or_after(entry.get("completed_at") or entry.get("timestamp"), since)
                and (not entry.get("regenerated") or recorded_at_or_after(entry.get("regenerated_at"), since))
            ):
                continue
            if not (str(entry.get("user") or "").strip() or str(entry.get("aura") or "").strip()):
                continue
            if not _conversation_record_visible_to_principal(entry, principal_id=principal_id,
                                                             principal_surface=principal_surface):
                continue
            origin = str(entry.get("session_id") or "")
            if desktop_host is not None and desktop_transcript_host(origin) != desktop_host:
                continue
            if desktop_host is None and safe_session_id and origin[:64] != safe_session_id:
                continue
            if before is not None and entry.get("said_after"):
                entry = {**entry, "said_after": [
                    item for item in entry["said_after"]
                    if isinstance(item, dict) and recorded_before(item.get("at"), before)
                    and (since is None or recorded_at_or_after(item.get("at"), since))
                ]}
            completed.append(entry)
            if len(completed) >= limit:
                break

    from core.runtime.work_somebody_asked_for import WORK_ORIGIN

    exchanges: list[dict[str, Any]] = []
    for entry in completed:
        user_text = str(entry.get("user") or "").strip()
        aura_text = str(entry.get("aura") or "").strip()
        if not user_text and not aura_text:
            continue
        metadata = delivered_history_metadata(
            entry.get("metadata"), original_answer=not entry.get("regenerated"),
            reader=(str(entry.get("session_id") or "")[:64], principal_id, principal_surface, user_text),
        )
        words_after = _said_after(entry)
        remarks = [item for item in entry.get("said_after") or ()
                   if isinstance(item, dict) and item.get("origin") != WORK_ORIGIN and item.get("words")]
        exchanges.append(
            # Stamped per entry: the cognitive engine promotes these straight
            # into chat roles, so a forged entry mixed into a real list would
            # become an assistant turn Aura never took.
            stamp_runtime_payload(
                {
                    "exchange_id": str(entry.get("id") or ""),
                    "user": user_text,
                    "aura": aura_text,
                    "timestamp": str(entry.get("completed_at") or entry.get("timestamp") or ""),
                    "opened_at": str(entry.get("timestamp") or ""),
                    "session_id": str(entry.get("session_id") or "")[:64],
                    **metadata,
                    **_work_episode(entry.get("said_after") or (), metadata.get("work_subject_id")),
                    # Only where she said something after it: an exchange's shape is otherwise unchanged.
                    **(
                        {"said_after": words_after, "last_said_at": _last_said_at(entry),
                         **_keep_identified_dialogue(words_after, remarks)}
                        if words_after
                        else {}
                    ),
                    **({"work_notices": notices} if (notices := _said_after(entry, from_work=True)) else {}),
                }
            )
        )
    exchanges.reverse()

    if len(exchanges) >= limit:
        return exchanges

    durable = await _load_durable_conversation_exchanges(
        limit=limit,
        session_id=safe_session_id,
        allow_cross_session=allow_cross_session,
        **({"desktop_host": desktop_host} if desktop_host is not None else {}),
        **({"before": before} if before is not None else {}),
        **({"since": since} if since is not None else {}),
        **({"include_unanswered_work": True} if include_unanswered_work else {}),
    )
    in_memory_ids = {
        (entry.get("session_id"), entry["exchange_id"]): index
        for index, entry in enumerate(exchanges) if entry.get("exchange_id")
    }
    in_memory_content_keys = {
        (
            str(entry.get("user") or "").strip(),
            str(entry.get("aura") or "").strip(),
        )
        for entry in exchanges
    }
    merged: list[dict[str, str]] = []
    seen_ids: set[tuple[str | None, str]] = set()
    seen_legacy_keys: set[tuple[str, str]] = set()
    for entry in durable:
        exchange_id = str(entry.get("exchange_id") or "").strip()
        user_text = str(entry.get("user") or "").strip()
        aura_text = str(entry.get("aura") or "").strip()
        key = (user_text, aura_text)
        if not user_text and not aura_text:
            continue
        if exchange_id:
            scoped_id = entry.get("session_id"), exchange_id
            if scoped_id in in_memory_ids:
                index = in_memory_ids[scoped_id]
                exchanges[index] = _merge_identified_dialogue(exchanges[index], entry)
                continue
            if scoped_id in seen_ids:
                continue
            seen_ids.add(scoped_id)
        else:
            if key in in_memory_content_keys or key in seen_legacy_keys:
                continue
            seen_legacy_keys.add(key)
        if "dialogue_remarks" in entry:
            entry = stamp_runtime_payload({**entry, "said_after": entry["dialogue_remarks"],
                                           "last_said_at": entry["dialogue_last_said_at"]})
        merged.append(entry)
    merged.extend(exchanges)
    return in_exchange_order(merged)[-limit:]


def _durable_session_may_hold_turns(session: dict[str, Any]) -> bool:
    """False only when a session states it holds no turns."""
    if "turn_count" not in session:
        return True
    try:
        return int(session.get("turn_count") or 0) > 0
    except (TypeError, ValueError):
        return True


_UNBOUND_TRANSCRIPT_STORE = object()


def _load_durable_conversation_exchanges_sync(
    *,
    limit: int,
    session_id: str = "",
    allow_cross_session: bool = True,
    desktop_host: str | None = None,
    include_terminal_notices: bool = False,
    include_unanswered_work: bool = False,
    before: float | None = None,
    since: float | None = None,
    persistence: Any = _UNBOUND_TRANSCRIPT_STORE,
) -> list[dict[str, Any]]:
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.transcript_scope import desktop_transcript_host
    from core.runtime.work_somebody_asked_for import WORK_ORIGIN

    if persistence is _UNBOUND_TRANSCRIPT_STORE:
        persistence = ServiceContainer.get("persistence", default=None)
    get_recent_sessions = getattr(persistence, "get_recent_sessions", None)
    get_session_history = getattr(persistence, "get_session_history", None)
    get_recent_history = getattr(persistence, "get_recent_history", None)
    if not callable(get_session_history):
        return []

    safe_session_id = str(session_id or "")[:64]
    fetch_limit = max(8, limit * 6)
    principal_id, principal_surface = _chat_memory_identity()
    scope = current_shared_past_scope()
    if scope is not None:
        if (not scope.session_id or not principal_id or not principal_surface
                or (safe_session_id and safe_session_id != scope.session_id)
                or (desktop_host is not None and desktop_host != scope.desktop_host)):
            return []
        safe_session_id = scope.session_id
        desktop_host = scope.desktop_host if allow_cross_session else None
        allow_cross_session = desktop_host is not None
        before = scope.admitted_at if before is None else min(before, scope.admitted_at)
    scope_kwargs = (
        {
            "principal_id": principal_id,
            "principal_surface": principal_surface,
        }
        if principal_id and principal_surface
        else {}
    )
    history_kwargs = dict(scope_kwargs)
    if include_terminal_notices or include_unanswered_work:
        history_kwargs["include_terminal_notices"] = True
    if before is not None:
        history_kwargs = {**history_kwargs, "before": before}
    if since is not None:
        history_kwargs = {**history_kwargs, "since": since}

    current_rows: list[dict[str, Any]] = []
    chronological_rows: list[dict[str, Any]] | None = None
    if allow_cross_session and callable(get_recent_history):
        if desktop_host is not None:
            try:
                history = get_recent_history(limit=fetch_limit, desktop_host=desktop_host, **history_kwargs)
            except TypeError:
                # Older persistence implementations can still honor the
                # transcript filter through the session reader below.
                history = None
        else:
            history = get_recent_history(limit=fetch_limit, **history_kwargs)
        if history is not None:
            chronological_rows = [item for item in history if isinstance(item, dict)]
    if safe_session_id and chronological_rows is None and (
        not allow_cross_session or not callable(get_recent_history) or desktop_host is not None
    ):
        history = get_session_history(
            safe_session_id,
            limit=fetch_limit,
            **history_kwargs,
        )
        current_rows = [item for item in list(history or []) if isinstance(item, dict)]

    # A restart mints a new session id, so the session a live turn belongs to is
    # empty exactly when continuity matters most.
    #
    # LIVE DEFECT, 2026-08-10. This branch used to read the current session and
    # nothing else, and the multi-session scan below ran only when no session id
    # was supplied — which never happens on a live turn. Asked "earlier today
    # you and i had a long conversation, tell me one specific thing from it",
    # she answered "I can't reach that conversation" with all 34 turns of it on
    # disk. Durable storage the recall path could not reach is not memory.
    #
    # Reach back only for the shortfall: a session already holding the whole
    # window keeps exactly the behaviour it had.
    exchanges_here = sum(
        1 for row in current_rows if str(row.get("role") or "").strip().lower() == "user"
    )
    rows: list[dict[str, Any]] = []
    if (
        allow_cross_session
        and chronological_rows is None
        and exchanges_here < max(1, int(limit))
        and callable(get_recent_sessions)
    ):
        # Sessions with nothing in them are boot artifacts, and a bounded scan
        # that counts them spends its whole window on restarts instead of
        # conversations — three reboots used to hide yesterday entirely.
        try:
            sessions = list(
                get_recent_sessions(
                    limit=fetch_limit,
                    with_turns_only=True,
                    **scope_kwargs,
                )
                or []
            )
        except TypeError:
            # An older persistence object without the filter. A session that
            # does not report a count is unknown, not empty — dropping those
            # would hide every conversation rather than only the boot rows.
            sessions = [
                session
                for session in (
                    get_recent_sessions(
                        limit=fetch_limit,
                        **scope_kwargs,
                    )
                    or []
                )
                if isinstance(session, dict) and _durable_session_may_hold_turns(session)
            ]
        # Oldest first: ordering below is positional, so earlier conversations
        # have to be earlier in the list.
        for session in reversed(sessions):
            if not isinstance(session, dict):
                continue
            durable_session_id = str(session.get("id") or "").strip()
            if not durable_session_id or durable_session_id == safe_session_id:
                continue
            if desktop_host is not None and desktop_transcript_host(durable_session_id) != desktop_host:
                continue
            history = get_session_history(
                durable_session_id,
                limit=fetch_limit,
                **history_kwargs,
            )
            rows.extend(item for item in list(history or []) if isinstance(item, dict))

    rows.extend(current_rows)
    if chronological_rows is not None:
        rows = chronological_rows
    if not rows:
        return []

    identified: dict[tuple[str, str], dict[str, Any]] = {}
    legacy_pending: dict[str, tuple[int, dict[str, Any]]] = {}
    candidates: list[tuple[int, dict[str, Any]]] = []

    for position, row in enumerate(rows):
        role = str(row.get("role") or "").strip().lower()
        content = str(row.get("content") or "").strip()
        if not content:
            continue
        row_session_id = str(row.get("session_id") or safe_session_id or "")[:64]
        if desktop_host is not None and desktop_transcript_host(row_session_id) != desktop_host:
            continue
        cid = str(row.get("cid") or "").strip()
        # Something she said unasked after an exchange (_keep_what_she_said_unasked): read back with it.
        followed, after_marker, nth = cid.rpartition(":after:")
        valid_remark_id = bool(after_marker and is_remark_id(nth))
        if after_marker and followed and (valid_remark_id or nth.isdigit()) and role in {"aura", "assistant"}:
            state = identified.setdefault(
                (row_session_id, followed),
                {"exchange_id": followed, "session_id": row_session_id, "position": position, "ambiguous": False},
            )
            metadata = row.get("metadata")
            try:
                at = float(row.get("created_at") or 0.0)
                if valid_remark_id and isinstance(metadata, dict):
                    at = float(metadata.get("remark_at", at))
            except (TypeError, ValueError):
                at = 0.0
            if before is not None and not 0.0 < at < before:
                continue
            if since is not None and not at >= since:
                continue
            remark = {"id": nth if valid_remark_id else "", "words": content, "at": at,
                      "from_work": row.get("origin") == WORK_ORIGIN,
                      **(image_metadata(metadata.get("generated_images")) if include_terminal_notices
                         and principal_surface == "owner" and isinstance(metadata, dict)
                         and metadata.get("work_result_notice") is True else {}),
                      "work_subject_id": metadata.get("work_subject_id") if isinstance(metadata, dict) else None,
                      "action_episode": metadata.get("action_episode") if isinstance(metadata, dict) else None}
            if valid_remark_id:
                state.setdefault("identified_remarks", {})[nth] = remark
            else:
                state.setdefault("after", {})[int(nth)] = remark
            continue
        exchange_id, separator, cid_side = cid.rpartition(":")
        canonical_side = "aura" if cid_side == "assistant" else cid_side
        role_side = "aura" if role == "assistant" else role
        identified_row = bool(
            separator
            and exchange_id
            and canonical_side in {"user", "aura"}
            and canonical_side == role_side
        )

        if identified_row:
            key = (row_session_id, exchange_id)
            state = identified.setdefault(
                key,
                {
                    "exchange_id": exchange_id,
                    "session_id": row_session_id,
                    "position": position,
                    "ambiguous": False,
                },
            )
            existing = state.get(canonical_side)
            if existing is not None:
                if str(existing.get("content") or "").strip() != content:
                    state["ambiguous"] = True
            else:
                state[canonical_side] = row
            state["position"] = max(int(state.get("position") or 0), position)
            continue

        # A nonempty but unrecognized CID is correlated data whose identity we
        # do not understand. Never attach it to a neighboring row. Only old
        # records with no CID at all may use the conservative legacy fallback.
        if cid:
            legacy_pending.pop(row_session_id, None)
            continue
        if role == "user":
            legacy_pending[row_session_id] = (position, row)
            continue
        if role in {"aura", "assistant"}:
            pending = legacy_pending.pop(row_session_id, None)
            if pending is None:
                continue
            _user_position, user_row = pending
            candidates.append(
                (
                    position,
                    {
                        "user": str(user_row.get("content") or "").strip(),
                        "aura": content,
                        "timestamp": str(row.get("created_at") or user_row.get("created_at") or ""),
                        "opened_at": str(user_row.get("created_at") or ""),
                        "session_id": row_session_id,
                    },
                )
            )
            continue
        legacy_pending.pop(row_session_id, None)

    for state in identified.values():
        user_row = state.get("user")
        aura_row = state.get("aura")
        if state.get("ambiguous") or user_row is None:
            continue
        legacy_remarks = [remark for _nth, remark in sorted(state.get("after", {}).items())]
        identified_remarks = sorted(state.get("identified_remarks", {}).values(), key=lambda item: (item["at"], item["id"]))
        remarks = [*legacy_remarks, *identified_remarks]
        if aura_row is None:
            notice = user_row.get("terminal_notice")
            if isinstance(notice, str) and notice:
                work_subject_id = user_row.get("terminal_work_subject_id")
                work_results = [remark for remark in remarks if remark["from_work"] and work_subject_id
                                and remark["work_subject_id"] == work_subject_id]
                work_episode = _work_episode(work_results, work_subject_id) if include_unanswered_work else {}
                if not include_terminal_notices and not work_episode:
                    continue
                candidates.append((int(state.get("position") or 0), {
                    "exchange_id": str(state.get("exchange_id") or ""),
                    "user": str(user_row.get("content") or "").strip(),
                    "aura": "",
                    "timestamp": str(user_row.get("created_at") or ""),
                    "opened_at": str(user_row.get("created_at") or ""),
                    "session_id": str(state.get("session_id") or "")[:64],
                    "unanswered": True,
                    **work_episode,
                    **({
                        "notice": notice,
                        "said_after": [remark["words"] for remark in work_results],
                        "said_after_ids": [remark["id"] for remark in work_results],
                        "said_after_at": [remark["at"] for remark in work_results],
                        **work_images(work_results, work_subject_id),
                        **({"binding_reply_to": user_row["binding_reply_to"]} if user_row.get("binding_reply_to") else {}),
                    } if include_terminal_notices else {}),
                }))
            continue
        metadata = delivered_history_metadata(
            aura_row.get("metadata"), original_answer=aura_row.get("revision", 1) == 1,
            reader=(str(state.get("session_id") or "")[:64], principal_id, principal_surface, str(user_row.get("content") or "").strip()),
        )
        work_subject_id = metadata.get("work_subject_id")
        if (include_terminal_notices and principal_surface == "owner" and aura_row.get("revision", 1) == 1
                and isinstance(source := aura_row.get("metadata"), dict)):
            metadata.update(image_metadata(source.get("generated_images")))
            metadata.update(work_images(remarks, work_subject_id))
        work_notices = [remark for remark in remarks if remark["from_work"]]
        dialogue = [remark for remark in remarks if not remark["from_work"]]
        candidates.append(
            (
                int(state.get("position") or 0),
                {
                    "exchange_id": str(state.get("exchange_id") or ""),
                    "user": str(user_row.get("content") or "").strip(),
                    "aura": str(aura_row.get("content") or "").strip(),
                    "timestamp": str(
                        aura_row.get("created_at") or user_row.get("created_at") or ""
                    ),
                    "opened_at": str(user_row.get("created_at") or ""),
                    "session_id": str(state.get("session_id") or "")[:64],
                    **metadata,
                    **_work_episode(work_notices, work_subject_id),
                    **(
                        {
                            "said_after": [remark["words"] for remark in remarks],
                            "said_after_ids": [remark["id"] for remark in remarks],
                            "said_after_at": [remark["at"] for remark in remarks],
                            "last_said_at": max(remark["at"] for remark in remarks),
                        }
                        if remarks
                        else {}
                    ),
                    **(
                        {"work_notices": [remark["words"] for remark in work_notices if work_subject_id
                                          and remark["work_subject_id"] == work_subject_id],
                         "dialogue_remarks": [remark["words"] for remark in dialogue],
                         "dialogue_last_said_at": max((remark["at"] for remark in dialogue), default=0.0)}
                        if work_notices
                        else {}
                    ),
                    **_keep_identified_dialogue([remark["words"] for remark in dialogue], dialogue),
                },
            )
        )

    candidates.sort(key=lambda item: item[0])
    # Stamped on the way out, so the durable path attests exactly like the
    # live one. The cognitive engine promotes these into chat roles.
    from core.conversation.transcript_scope import in_exchange_order

    ordered = in_exchange_order([exchange for _position, exchange in candidates])
    return [stamp_runtime_payload(exchange) for exchange in ordered[-limit:]]


@dataclass(frozen=True, slots=True)
class ConversationHistorySnapshot:
    exchanges: list[dict[str, Any]]
    status: Literal["ready", "loading", "unavailable"]


async def _read_durable_conversation_history(
    *,
    limit: int,
    session_id: str = "",
    allow_cross_session: bool = True,
    desktop_host: str | None = None,
    include_terminal_notices: bool = False,
    include_unanswered_work: bool = False,
    before: float | None = None,
    since: float | None = None,
) -> ConversationHistorySnapshot:
    from core.runtime.executors import run_durable_receipt_io

    # Reconnection reads share the foreground receipt lane. Boot work can
    # occupy the default executor; the caller's principal must cross the
    # reserved executor boundary just as it does with asyncio.to_thread.
    context = copy_context()
    principal, surface = _chat_memory_identity()
    safe_limit = max(1, int(limit))
    safe_session = str(session_id or "")[:64]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _DURABLE_CONVERSATION_CONTEXT_TIMEOUT_S

    async def read_history(store: Any):
        return await run_durable_receipt_io(
            context.run,
            _load_durable_conversation_exchanges_sync,
            limit=safe_limit,
            session_id=safe_session,
            allow_cross_session=allow_cross_session,
            persistence=store,
            **({"desktop_host": desktop_host} if desktop_host is not None else {}),
            **({"include_terminal_notices": True} if include_terminal_notices else {}),
            **({"include_unanswered_work": True} if include_unanswered_work else {}),
            **({"before": before} if before is not None else {}),
            **({"since": since} if since is not None else {}),
            timeout_s=None,
            label="conversation_history_read",
        )

    try:
        while (remaining := deadline - loop.time()) > 0:
            store = ServiceContainer.get("persistence", default=None)
            revision = getattr(store, "history_revision", None)
            read_key = (
                id(store), getattr(store, "_db", ""), revision,
                principal, surface, safe_session, bool(allow_cross_session), desktop_host, safe_limit,
                include_terminal_notices, include_unanswered_work, before, since,
            )
            rows = await _durable_history_reads.read(
                read_key, lambda store=store: read_history(store), wait_s=remaining, wait_for_slot=True,
            )
            if (ServiceContainer.get("persistence", default=None) is store
                    and getattr(store, "history_revision", None) == revision):
                return ConversationHistorySnapshot([dict(row) for row in rows], "ready")
    except (TimeoutError, SharedReadBusy):
        logger.info("Conversation history read remains owned; the next poll can receive it.")
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.conversation_persistence", exc)
        logger.debug("Durable conversation context load skipped: %s", exc)
        return ConversationHistorySnapshot([], "unavailable")
    return ConversationHistorySnapshot([], "loading")


async def _load_durable_conversation_exchanges(
    *,
    limit: int,
    session_id: str = "",
    allow_cross_session: bool = True,
    desktop_host: str | None = None,
    include_unanswered_work: bool = False,
    before: float | None = None,
    since: float | None = None,
) -> list[dict[str, Any]]:
    snapshot = await _read_durable_conversation_history(
        limit=limit, session_id=session_id, allow_cross_session=allow_cross_session,
        desktop_host=desktop_host, before=before, since=since,
        **({"include_unanswered_work": True} if include_unanswered_work else {}),
    )
    return snapshot.exchanges


async def _recall_durable_conversation_snippets(
    user_message: str, *, limit: int = 3, session_id: str = "",
) -> list[str]:
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.transcript_scope import desktop_transcript_host, recall_matches_transcript

    try:
        memory_facade = ServiceContainer.get("memory_facade", default=None)
        if memory_facade is None:
            return []
        search = getattr(memory_facade, "search", None) or getattr(
            memory_facade, "query_memory", None
        )
        if not callable(search):
            return []
        query = f"recent conversation continuity {str(user_message or '').strip()[:160]}"
        principal_id, principal_surface = _chat_memory_identity()
        scope = current_shared_past_scope()
        if scope is not None:
            if session_id and session_id != scope.session_id:
                return []
            session_id = scope.session_id
            principal_id, principal_surface = scope.principal_id, scope.principal_surface
            host = scope.desktop_host
        else:
            host = desktop_transcript_host(session_id) if principal_surface == "owner" else None
        scope_kwargs = (
            {
                "principal_id": principal_id,
                "principal_surface": principal_surface,
            }
            if principal_id and principal_surface
            else {}
        )
        if session_id:
            scope_kwargs.update(conversation_session_id=session_id, desktop_transcript_host=host)
        result = search(query, limit=max(1, int(limit)), **scope_kwargs)
        records = await result if hasattr(result, "__await__") else result
        snippets: list[str] = []
        for item in list(records or []):
            if isinstance(item, dict):
                metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
                if metadata and metadata.get("private"):
                    continue
                if not recall_matches_transcript(metadata, session_id, desktop_host=host):
                    continue
                content = str(
                    item.get("content") or item.get("text") or item.get("summary") or ""
                ).strip()
            else:
                content = str(item or "").strip()
            if content:
                snippets.append(_clip_conversation_text(content, limit=260))
            if len(snippets) >= limit:
                break
        return snippets
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.conversation_recall", exc)
        logger.debug("Durable conversation recall skipped: %s", exc)
        return []


_CONTENT_RECALL_STOPWORDS = frozenset(
    "a an and are as at be before but by chat choose chose did do does earlier "
    "for from gave give had has have i in is it its just keep kind me mention "
    "mentioned mind my name note number of on or pick picked quick remember "
    "reminder said say small so tell that the thing this those to told was "
    "were what which while with you your".split()
)


def _content_recall_keywords(user_message: str) -> list[str]:
    tokens = re.findall(r"[a-z][a-z'-]{2,}", str(user_message or "").lower())
    return [tok for tok in tokens if tok not in _CONTENT_RECALL_STOPWORDS]


#: What a question asks for, and how that thing looks when someone says it.
#:
#: A question and its answer rarely share vocabulary. "What number did I
#: say?" and "I'm thinking about a number: 47" overlap on nothing that
#: matters, and "what did I tell you about my family?" shares not one word
#: with "my sister's name is Nell". Matching the question's words against the
#: answer's words finds the cases where somebody repeated themselves and
#: misses ordinary conversation.
#:
#: What the question DOES say is what kind of thing it wants back.
_ASKED_FOR_A_KIND: tuple[tuple[str, str], ...] = (
    (r"\bnumbers?\b", r"\b\d[\d,.]*\b"),
    (r"\b(?:date|day|month|year|when)\b", r"\b(?:\d{1,4}[-/]\d{1,2}[-/]\d{1,4}|\d{1,2}(?:st|nd|rd|th)?\s+\w+|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december)\b"),
    (r"\b(?:time|hour|o'?clock)\b", r"\b\d{1,2}[:.]\d{2}\s*(?:am|pm)?\b"),
    (r"\b(?:url|link|address|site|website)\b", r"https?://\S+|\b\w+\.(?:com|org|net|io|co)\b"),
    (r"\b(?:file|path|folder|directory)\b", r"(?:/|~/)\S+|\b\w+\.[a-z]{2,4}\b"),
    (r"\b(?:colou?r)\b", r"\b(?:red|orange|yellow|green|blue|indigo|violet|purple|pink|black|white|grey|gray|brown|teal|cyan|magenta)\b"),
    (r"\b(?:name|called|codename)\b", r"\b[A-Z][a-zA-Z'-]{2,}\b"),
    # Only where the question asks for the WORDS themselves. "What did I tell
    # you about my family?" is not asking to be quoted, and demanding a
    # quotation of it finds nothing — the general question falls through to
    # the most recent thing she was actually told.
    (r"\b(?:exact\s+words|word\s+for\s+word|verbatim|quote)\b", r"[\"'“‘][^\"'”’]{2,80}[\"'”’]"),
)


def _kind_asked_for(user_message: str) -> str:
    """The pattern that matches the kind of thing this question wants back."""
    asked = str(user_message or "").lower()
    for question_shape, answer_shape in _ASKED_FOR_A_KIND:
        if re.search(question_shape, asked):
            return answer_shape
    return ""


def _states_something(text: str) -> bool:
    """Whether this turn told her something rather than asked her something.

    "What did I tell you?" is answered by the turns where the person told her
    something, and an assertion is recognisable without knowing its subject:
    it does not end in a question mark and does not open with an
    interrogative.
    """
    said = " ".join(str(text or "").split())
    if not said or said.rstrip().endswith("?"):
        return False
    return not re.match(
        r"^(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|do|does|"
        r"did|can|could|will|would|should|have|has|had|am)\b",
        said,
        re.IGNORECASE,
    )


async def _find_session_content_exchanges(
    user_message: str,
    *,
    session_id: str = "",
    limit: int = _MAX_CONVERSATION_LOG_EXCHANGES,
) -> list[dict[str, str]]:
    """Latest-first session exchanges whose USER turn matches the question's
    content words. Grounded content recall: the answer to "earlier I gave you
    X" is a quote from the transcript, never a durable-memory guess.

    Searches the FULL retained session (the log is bounded at
    _MAX_CONVERSATION_LOG_EXCHANGES), not a recent window: a fact you gave
    100 turns ago must still be recallable. A 40-turn window silently
    "forgot" anything planted earlier in a long conversation — the 200-turn
    endurance soak's retention probes (plant at turn 3, probe at turn 111)
    failed 0/3 purely because the plant had scrolled out of the window while
    still sitting in the log. Keyword matching over <=500 turns is cheap."""
    keywords = _content_recall_keywords(user_message)
    exchanges = await _recent_completed_conversation_exchanges(
        current_user_message=user_message,
        session_id=session_id,
        limit=limit,
    )
    scored: list[tuple[int, int, dict[str, str]]] = []
    for idx, entry in enumerate(exchanges):
        user_text = str(entry.get("user") or "").lower()
        if not user_text:
            continue
        hits = sum(1 for keyword in keywords if keyword in user_text)
        if keywords and hits >= min(2, len(keywords)):
            scored.append((hits, idx, entry))
    # Best keyword coverage first; among ties prefer the most recent turn.
    scored.sort(key=lambda item: (-item[0], -item[1]))
    if scored:
        return [entry for _, _, entry in scored]

    # Nothing matched on words, which is the ordinary case rather than the
    # exception: a question and its answer rarely share vocabulary. What the
    # question does say is what KIND of thing it wants back, so look for a
    # turn where the person told her something of that kind.
    #
    # LIVE 2026-08-26, one turn apart in the same conversation: "I'm thinking
    # about a number: 47. Just hold on to it." → "Got it. 47 is on hold." →
    # "what number did I say?" → "I don't find that in this conversation's
    # completed turns." And "my sister's name is Nell" → "what did I just
    # tell you about my family?" → "Nothing. You haven't told me anything
    # about your family in this conversation."
    wanted = _kind_asked_for(user_message)
    if not wanted:
        # No kind, no discriminator, no match. Without one this loop returned
        # the first statement-shaped turn in the session whatever it said —
        # "Earlier I gave you a locker code... just the digits" answered with
        # "you told me: I made soup for lunch". A confident quote of the wrong
        # turn is worse than a miss, because it cannot be told from memory.
        return []
    for entry in exchanges:
        told = str(entry.get("user") or "")
        if not told or not _states_something(told):
            continue
        if not re.search(wanted, told, re.IGNORECASE):
            continue
        return [entry]
    return []


_NON_ANSWER_OPENERS: tuple[str, ...] = (
    "I couldn't get a clear enough answer together",
    "I couldn't put together an answer I trust",
    "I keep circling the same non-answer",
)


def _is_non_answer_surface(text: str) -> bool:
    """True when the text is a refusal notice rather than a reply.

    Live, 2026-08-04: asked what he had said he wanted to learn, she quoted
    his sentence back correctly and then appended
    'and I acknowledged it: "I couldn\'t get a clear enough answer
    together..."'. She had not acknowledged it — she had declined to answer.
    Recalling a refusal as an acknowledgement asserts a thing that did not
    happen, on the one path whose entire purpose is anti-confabulation.
    """
    stripped = " ".join(str(text or "").split())
    return any(stripped.startswith(opener) for opener in _NON_ANSWER_OPENERS)


async def _what_the_conversation_holds_for(
    user_message: str,
    *,
    session_id: str = "",
) -> str | None:
    """What this conversation's completed turns hold for a question about them, as a reading beside her turn.

    She answers; this is what she answers from. It was once composed as her reply and served in her place. On
    15 November at 12:19, "What did I tell you about how I slept?" got 'Your last completed message before this
    was: "Pick a number ..."', because "what did i tell you" sits on the list of last-message markers. The lists
    still choose which turns to read out, and a wrong choice now costs one true reading she can set aside.
    """
    # Positional recall ("what did I first ask") is a key the content reading below cannot resolve: the earliest
    # turn rarely shares words with the question.
    try:
        from core.conversation.grounded_recall import (
            detect_own_statement_recall,
            detect_positional_recall,
            resolve_admitted_positional_exchange,
        )
        from core.conversation.our_shared_past import current_shared_past_scope

        _position = detect_positional_recall(user_message)
    # not a failure: no positional recall reader means no position detected.
    except (ImportError, AttributeError, ValueError):
        _position = None
    if _position in {"first", "last"}:
        scope = current_shared_past_scope()
        include_reply = detect_own_statement_recall(user_message)
        if scope is not None and (_position == "first" or include_reply):
            if session_id and session_id != scope.session_id:
                return None
            statement, reply = await asyncio.to_thread(
                resolve_admitted_positional_exchange, scope, _position, include_reply=include_reply,
            )
            if not statement:
                return "I have no earlier statement I can read in this conversation."
            ordinal = "earliest" if _position == "first" else "most recent"
            reading = f'The {ordinal} retained statement in this conversation: "{statement}"'
            if include_reply:
                reading += (f'\nHer reply to that exact statement: "{reply}"' if reply
                            else "\nA reply linked to this exact statement could not be read.")
            return reading
        # THIS conversation, and no other. LIVE 2026-09-07, asked in a fresh session what the first thing said was,
        # she quoted a turn from a different session. Only where there is a session to scope by: with none, the
        # durable rows arrive through the cross-session scan, and refusing it removes recall altogether
        # (`test_durable_recall_reply_survives_process_memory_clear`).
        scoped = bool(str(session_id or "").strip())
        all_exchanges = await _recent_completed_conversation_exchanges(
            current_user_message=user_message,
            session_id=session_id,
            limit=80,
            allow_cross_session=not scoped,
        )
        if _position == "first" and all_exchanges:
            first_user = _clip_conversation_text(all_exchanges[0].get("user"), limit=520)
            if first_user:
                return f'The first thing the person said in this conversation: "{first_user}"'
        # An empty conversation is only claimed where THIS conversation could be looked at.
        if not all_exchanges and scoped:
            return "This conversation has no completed turn before this one."

    recall_kind = _classify_conversation_recall_request(user_message)
    if not recall_kind:
        return None

    if recall_kind == "content":
        # The asked-for fact lives in THIS session's transcript or nowhere; durable memory is the wrong lane for
        # "earlier in this conversation".
        matches = await _find_session_content_exchanges(user_message, session_id=session_id)
        if matches:
            quoted = _clip_conversation_text(matches[0].get("user"), limit=420)
            reading = f'Earlier in this conversation the person said: "{quoted}"'
            ack = _clip_conversation_text(matches[0].get("aura"), limit=200)
            # A refusal is not an acknowledgement, and reading one out claims a response that never happened.
            if ack and not _is_non_answer_surface(ack):
                reading += f' Her reply then: "{ack}"'
            return reading
        # A pin is stored under the session id that made it and a restart mints a new one, while the person does
        # not know the process died. Live 2026-07-27: "what was the codename I gave you earlier?" after a restart
        # was read as a miss while the fact sat in session_memory_pins.jsonl. Isolation is about who may READ a pin
        # (the gate below), and the reading names where the fact was kept.
        durable_pin = await _recall_durable_session_memory_pin(
            session_id=session_id,
            cross_session=_cross_session_memory_recall_allowed(user_message),
        )
        durable_content = str((durable_pin or {}).get("content") or "").strip()
        if durable_content and _content_recall_matches_pin(user_message, durable_content):
            return f"Not in this session's turns; kept from before the last restart: \"{durable_content}\""
        return "Nothing in this conversation's completed turns matches what the person asks about."

    exchanges = await _recent_completed_conversation_exchanges(
        current_user_message=user_message,
        session_id=session_id,
        limit=6,
    )
    if exchanges:
        last = exchanges[-1]
        if recall_kind == "last_user":
            user_text = _clip_conversation_text(last.get("user"), limit=520)
            if user_text:
                return f'The person\'s last completed message before this one: "{user_text}"'
        if recall_kind == "last_aura":
            aura_text = _clip_conversation_text(last.get("aura"), limit=620)
            if aura_text:
                return f'Her last completed reply before this one: "{aura_text}"'
        recent = exchanges[-2:] if recall_kind == "recent_pair" else exchanges[-4:]
        limits = (220, 260) if recall_kind == "recent_pair" else (180, 180)
        lines: list[str] = []
        for entry in recent:
            user_text = _clip_conversation_text(entry.get("user"), limit=limits[0])
            aura_text = _clip_conversation_text(entry.get("aura"), limit=limits[1])
            said = [f"The person: {user_text}"] if user_text else []
            said += [f"Her: {aura_text}"] if aura_text else []
            if said:
                lines.append("- " + " / ".join(said))
        if lines:
            heading = (
                "The last two completed exchanges:"
                if recall_kind == "recent_pair"
                else "This conversation's latest completed exchanges:"
            )
            return heading + "\n" + "\n".join(lines)

    durable = await _recall_durable_conversation_snippets(user_message, limit=3, session_id=session_id)
    if durable:
        lines_kept = "\n".join(f"- {snippet}" for snippet in durable)
        return "No completed turn in this live session. From durable memory:\n" + lines_kept

    return "No completed turn in this live session."


def _normalize_user_message(text: str) -> str:
    normalized = " ".join(str(text or "").strip().lower().split())
    normalized = normalized.replace("\u2018", "'").replace("\u2019", "'")
    return re.sub(r"\bdont'?\b", "don't", normalized)
