"""Deliver due reminders through the desktop capability under a durable claim.

The store records a claim before the notification can cross the OS boundary.
An accepted notification completes its claim. A confirmed refusal releases
it. A missing receipt leaves the attempt unresolved across restarts.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from core.agency.reminders import Reminder
from core.governance_context import local_internal_governed_scope
from core.runtime.errors import record_degradation
from core.runtime.tool_result_contracts import tool_requires_reconciliation

logger = logging.getLogger("Aura.RemindersDelivered")

__all__ = ["a_reminder_was_added", "deliver_reminders_as_they_come_due", "ensure_reminders_are_delivered"]

#: The title her notification carries: what the person sees above the words they asked to be reminded of.
TITLE = "Reminder"

_RUNNING: dict[str, Any] = {}
_ACTIVE_DELIVERY = contextvars.ContextVar[Reminder | None]("active_reminder_delivery", default=None)


def authorizes_reminder_notification(title: object, message: object) -> bool:
    """Only the scheduler's current claim can use the reminder delivery grant."""
    reminder = _ACTIVE_DELIVERY.get()
    return (
        reminder is not None and reminder.delivery_attempt is not None
        and reminder.is_due and title == TITLE and message == reminder.text
    )


def a_reminder_was_added() -> None:
    """Wake the loop: the store changed. Safe from any thread; nothing happens when no loop is running."""
    loop, woken = _RUNNING.get("loop"), _RUNNING.get("changed")
    if loop is None or woken is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(woken.set)
    except RuntimeError:  # the loop closed between the check and the call
        return


async def _notified(reminder: Reminder) -> bool | None:
    """Whether her notify_user capability sent ``reminder`` to the desktop."""
    from core.container import ServiceContainer
    from core.executive.her_own_passes import REMINDER_DUE_ORIGIN

    engine = ServiceContainer.get("capability_engine", default=None)
    if engine is None or not hasattr(engine, "execute"):
        return False
    if not reminder.delivery_attempt:
        return False
    token = _ACTIVE_DELIVERY.set(reminder)
    try:
        result = await engine.execute(
            "notify_user", {"title": TITLE, "message": reminder.text},
            {
                "origin": REMINDER_DUE_ORIGIN, "source": REMINDER_DUE_ORIGIN,
                "objective": "Deliver the due reminder",
                "idempotency_key": f"reminder:{reminder.id}:{reminder.delivery_attempt}",
            },
        )
    finally:
        _ACTIVE_DELIVERY.reset(token)
    if not isinstance(result, dict) or tool_requires_reconciliation(result):
        return None
    if result.get("ok") is True and result.get("delivered") is True:
        return True
    if result.get("input_dispatched") is False:
        return False
    return None


async def deliver_reminders_as_they_come_due(
    notify: Callable[[Reminder], Awaitable[bool | None]] | None = None,
    *,
    until: Callable[[], bool] | None = None,
) -> None:
    """Notify on due reminders and retain the outcome of each claimed attempt."""
    from core.agency.reminders import claim_due_reminder, pending_reminders, settle_reminder_delivery

    notify = notify or _notified
    changed = asyncio.Event()
    _RUNNING.update(loop=asyncio.get_running_loop(), changed=changed)
    deferred: set[str] = set()

    def claim(reminder_id: str) -> Reminder | None:
        with local_internal_governed_scope("reminders_delivered.claim", domain="file_write"):
            return claim_due_reminder(reminder_id)

    def settle(reminder: Reminder, accepted: bool) -> bool:
        if reminder.delivery_attempt is None:
            return False
        with local_internal_governed_scope("reminders_delivered.settle", domain="file_write"):
            return settle_reminder_delivery(
                reminder.id, reminder.delivery_attempt, accepted=accepted,
            )

    try:
        while True:
            changed.clear()
            pending = await asyncio.to_thread(pending_reminders)
            observed_at = time.time()
            for reminder in pending:
                if reminder.due_at > observed_at or reminder.delivery_attempt is not None or reminder.id in deferred:
                    continue
                try:
                    owned = await asyncio.to_thread(claim, reminder.id)
                    if owned is None:
                        continue
                    accepted = await notify(owned)
                    if type(accepted) is not bool:
                        logger.warning("Reminder delivery outcome is unknown for %s", owned.id)
                        continue
                    recorded = await asyncio.to_thread(settle, owned, accepted)
                    if not recorded:
                        logger.warning("Reminder delivery result could not be persisted for %s", owned.id)
                    elif not accepted:
                        deferred.add(owned.id)
                except Exception as exc:  # noqa: BLE001 - an incomplete claim must survive a dispatch exception
                    record_degradation(
                        "reminders_delivered", exc, severity="warning",
                        action="retained any claimed reminder with unresolved delivery",
                    )
            if until is not None and until():
                return
            upcoming = [item.due_at for item in pending
                        if item.delivery_attempt is None and item.due_at > observed_at]
            wait = max(0.0, min(upcoming) - time.time()) if upcoming else None
            try:
                await asyncio.wait_for(changed.wait(), timeout=wait)
                deferred.clear()
            except TimeoutError:
                pass
    finally:
        if _RUNNING.get("changed") is changed:
            _RUNNING.clear()


def ensure_reminders_are_delivered() -> bool:
    """Start the loop on the running event loop, once; False when it was already running or there is no loop."""
    task = _RUNNING.get("task")
    if task is not None and not task.done():
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    from core.utils.task_tracker import get_task_tracker

    _RUNNING["task"] = get_task_tracker().create_task(deliver_reminders_as_they_come_due(),
                                                      name="reminders_delivered")
    return True
