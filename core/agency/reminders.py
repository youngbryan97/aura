"""Reminders that actually exist after she says they do.

LIVE 2026-08-19: "remind me in 20 minutes to check the oven" was answered "I've
set a reminder for 20 minutes to check the oven." No tool ran and no reminder
existed. The person stops thinking about the oven, which is the whole cost.

The pieces were nearly all here: an intention loop that records what was
attempted, a commitment engine for promises she makes, and a Scheduler class
holding one-shot timers in a list. What was missing is the part that makes a
reminder a reminder — it has to survive a restart, and something has to notice
when it comes due.

So this is a durable store, written through the governed write gateway, read
back by whoever asks what is queued. Nothing here notifies on its own: a
reminder that comes due goes to the person's desktop from
core/agency/reminders_delivered.py, which this store wakes when a reminder is
added.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from core.cognition.scheduled_arguments import RequestedReminder, requested_reminder
from core.runtime.atomic_writer import interprocess_file_lock
from core.runtime.errors import record_degradation

__all__ = [
    "Reminder",
    "RequestedReminder",
    "requested_reminder",
    "reminder_answer",
    "add_reminder",
    "due_reminders",
    "claim_due_reminder",
    "settle_reminder_delivery",
    "complete_reminder",
    "pending_reminders",
    "reminders_path",
]

_SCHEMA = "aura.reminders"

_RECOVERABLE = (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, OverflowError)


@dataclass(frozen=True, slots=True)
class Reminder:
    """One thing to be reminded about, and when."""

    id: str
    text: str
    due_at: float
    created_at: float
    completed: bool = False
    # A claimed OS effect may have occurred even if its result was lost.
    delivery_attempt: str | None = None

    @property
    def is_due(self) -> bool:
        return not self.completed and time.time() >= self.due_at

    def seconds_remaining(self) -> float:
        return max(0.0, self.due_at - time.time())


def reminders_path() -> Path:
    """Where reminders live. Beside the rest of her durable state."""
    try:
        from core.config import config

        return Path(config.paths.data_dir) / "reminders.json"
    except _RECOVERABLE:
        from core.runtime.state_ownership import state_root

        # The one place that decides where her state lives. Spelling
        # out Path.home() / ".aura" here answers a different question
        # whenever the runtime is not rooted at the home directory —
        # a test profile, an explicit AURA_STATE_ROOT, a second
        # instance — and writes beside the live files instead of into
        # its own.
        return state_root() / "data" / "reminders.json"


def _load(*, strict: bool = False) -> list[Reminder]:
    try:
        try:
            raw = json.loads(reminders_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []
        if isinstance(raw, dict) and raw.get("schema") == _SCHEMA and raw.get("schema_version") == 1:
            raw = raw.get("payload")
        if not isinstance(raw, list):
            raise ValueError("reminder storage does not contain a supported record set")
        found: dict[str, Reminder] = {}
        for item in raw:
            try:
                if not isinstance(item, dict):
                    raise ValueError("invalid reminder record")
                reminder = Reminder(
                    id=str(item["id"]), text=str(item["text"]),
                    due_at=float(item["due_at"]), created_at=float(item.get("created_at") or 0.0),
                    completed=item.get("completed", False), delivery_attempt=item.get("delivery_attempt"),
                )
                if (not reminder.id or not reminder.text or reminder.id in found
                        or not math.isfinite(reminder.due_at) or not math.isfinite(reminder.created_at)
                        or type(reminder.completed) is not bool
                        or (reminder.delivery_attempt is not None
                            and (not isinstance(reminder.delivery_attempt, str) or not reminder.delivery_attempt))
                        or (reminder.completed and reminder.delivery_attempt is not None)):
                    raise ValueError("invalid or duplicate reminder record")
                found[reminder.id] = reminder
            except (KeyError, TypeError, ValueError, OverflowError):
                if strict:
                    raise
        return list(found.values())
    except _RECOVERABLE as exc:
        if strict:
            raise
        record_degradation("reminders", exc, severity="warning", action="reminder records could not be read")
        return []


def _save(reminders: list[Reminder]) -> bool:
    try:
        from core.runtime.file_write_gateway import get_file_write_gateway

        get_file_write_gateway().write_json(
            reminders_path(), [asdict(item) for item in reminders],
            schema_name=_SCHEMA, schema_version=1, require_sync=True, source="reminders",
        )
        return True
    except _RECOVERABLE as exc:
        record_degradation("reminders", exc, severity="warning", action="reminder storage could not confirm the write")
        return False


def _change_reminder(reminder_id: str, change: Callable[[Reminder], Reminder | None]) -> Reminder | None:
    """Serialize the read, transition and durable write across workers."""
    try:
        with interprocess_file_lock(reminders_path().with_suffix(".lock")):
            rows = _load(strict=True)
            for index, row in enumerate(rows):
                if row.id != reminder_id:
                    continue
                replacement = change(row)
                if replacement is None:
                    return None
                rows[index] = replacement
                return replacement if _save(rows) else None
    except _RECOVERABLE as exc:
        record_degradation("reminders", exc, severity="warning", action="reminder transition could not acquire custody")
    return None


def add_reminder(text: str, delay_s: float) -> Reminder | None:
    """Record a reminder, or None when it could not be stored.

    None is the point: a reminder that was not written down is not a reminder,
    and the caller must say so rather than describing one.
    """
    body = " ".join(str(text or "").split())
    if not body:
        return None
    try:
        seconds = float(delay_s)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    now = time.time()
    reminder = Reminder(
        id=uuid.uuid4().hex[:12], text=body[:400], due_at=now + seconds, created_at=now
    )
    try:
        with interprocess_file_lock(reminders_path().with_suffix(".lock")):
            existing = _load(strict=True)
            existing.append(reminder)
            if not _save(existing):
                return None
    except _RECOVERABLE as exc:
        record_degradation("reminders", exc, severity="warning", action="reminder could not be added to the store")
        return None
    from core.agency.reminders_delivered import a_reminder_was_added

    a_reminder_was_added()
    return reminder


def pending_reminders() -> list[Reminder]:
    """Everything still outstanding, soonest first."""
    return sorted(
        (item for item in _load() if not item.completed), key=lambda item: item.due_at
    )


def due_reminders() -> list[Reminder]:
    """The ones whose time has come."""
    return [item for item in pending_reminders() if item.is_due]


def claim_due_reminder(reminder_id: str) -> Reminder | None:
    """Claim one due attempt before dispatch, including across process restarts."""
    def claim(row: Reminder) -> Reminder | None:
        if not row.is_due or row.delivery_attempt is not None:
            return None
        return replace(row, delivery_attempt=uuid.uuid4().hex)

    return _change_reminder(reminder_id, claim)


def settle_reminder_delivery(reminder_id: str, attempt: str, *, accepted: bool) -> bool:
    """Close the exact claim, or release it after proven non-dispatch."""
    if not attempt or type(accepted) is not bool:
        return False

    def settle(row: Reminder) -> Reminder | None:
        if row.completed or row.delivery_attempt != attempt:
            return None
        return replace(row, completed=accepted, delivery_attempt=None)

    return _change_reminder(reminder_id, settle) is not None


def complete_reminder(reminder_id: str) -> bool:
    """Complete an unclaimed reminder explicitly."""
    def complete(row: Reminder) -> Reminder | None:
        if row.completed or row.delivery_attempt is not None:
            return None
        return replace(row, completed=True)

    return _change_reminder(reminder_id, complete) is not None


def spoken_delay(seconds: float) -> str:
    """The delay as a person would say it."""
    if seconds < 90:
        return f"{int(round(seconds))} seconds"
    minutes = seconds / 60
    if minutes < 90:
        return f"{minutes:.0f} minutes"
    return f"{minutes / 60:.1f} hours"


def reminder_answer(user_message: Any) -> str:
    """Create the reminder and say so truthfully, or "" if not asked.

    The failure branch matters more than the success one: when the store
    cannot be written, this says the reminder was NOT set. Reporting one that
    does not exist is the defect this whole module was built for.
    """
    asked = requested_reminder(user_message)
    if asked is None:
        return ""
    stored = add_reminder(asked.text, asked.delay_s)
    if stored is None:
        return (
            "I could not store that reminder, so it is not set. Nothing will "
            "come back to you about it."
        )
    return (
        f"Reminder set: {stored.text} — in {spoken_delay(asked.delay_s)}. "
        f"It is recorded as {stored.id} and I will report it as due when you "
        "ask what is queued."
    )
