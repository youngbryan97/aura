"""Setting a reminder, so that saying she set one is true.

LIVE 2026-08-19: "remind me in 20 minutes to check the oven" was answered "I've
set a reminder for 20 minutes to check the oven." No tool ran and no reminder
existed. The person stops thinking about the oven, which is the whole cost of
the sentence.

The store this uses is durable and its failure branch is the important one:
when nothing could be written, this reports ok=False and says the reminder was
NOT set. A receipt that lies is worse than no capability at all, which is the
defect it was built from.
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.engineering.units import QuantityInput
from core.runtime.argument_types import ArgumentRole, ArgumentType, ScheduledDelivery
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT


class ReminderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["remind"] = "remind"
    delay: Annotated[float, QuantityInput("s"), ArgumentRole("delay", designation="time")] = Field(
        gt=0, allow_inf_nan=False,
    )
    message: Annotated[
        str, ArgumentType.QUOTED_TEXT, ArgumentRole("message"), ScheduledDelivery("remind", "delay"),
    ] = Field(min_length=1, max_length=400)


class ReminderSkill(BaseSkill):
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    name = "reminder"
    description = (
        "Set a reminder or timer for later — 'remind me in 20 minutes to check "
        "the oven' or 'set a timer for 5 minutes'. Reminders are stored durably."
    )
    # It writes one reminder the person asked for into her own store and removes nothing: the effect of a request for
    # something to exist, which such a request may open. Declared state_mutation, it was offered on a request for a
    # reminder and then refused (LIVE 19 November 2026, 22:34).
    effect_scope = "read_write_artifacts"
    retry_safe = False
    input_model = ReminderInput
    ACTION_EFFECT_SCOPES = {"remind": "read_write_artifacts"}
    inputs = {"delay": "The requested delay in seconds.", "message": "The requested reminder text."}
    output = "A confirmation naming the stored reminder, or a statement that it was not set."

    def match(self, goal: dict[str, Any]) -> bool:
        from core.agency.reminders import requested_reminder

        return requested_reminder(str(goal.get("objective") or "")) is not None

    async def execute(self, goal: Any, context: dict[str, Any]) -> dict[str, Any]:
        from core.agency.reminders import add_reminder, pending_reminders, spoken_delay
        from core.runtime.chat_delivery_journal import canonical_request_hash
        from core.runtime.turn_outcome import current_turn

        try:
            supplied = goal if isinstance(goal, ReminderInput) else ReminderInput.model_validate(goal, strict=True)
        except ValidationError:
            return {"ok": False, "error": "incomplete_reminder", "summary": "A reminder needs a delay and a message."}
        turn = current_turn()
        digest = canonical_request_hash(supplied.model_dump())
        if turn is None or not any(
            row["kind"] == "operation_arguments_bound"
            and row["payload"].get("capability") == self.name
            and row["payload"].get("operation") == supplied.action
            and row["payload"].get("argument_digest") == digest
            for row in turn.receipts()
        ):
            return {
                "ok": False, "error": "reminder_inputs_unverified",
                "summary": "The reminder's delay and message have no matching request receipt.",
            }
        stored = await asyncio.to_thread(add_reminder, supplied.message, supplied.delay)
        if stored is None:
            return {
                "ok": False,
                "error": "reminder_not_stored",
                "effect_verified": False,
                "summary": (
                    "I could not store that reminder, so it is NOT set and "
                    "nothing will come back to you about it."
                ),
            }
        outstanding = len(await asyncio.to_thread(pending_reminders))
        from core.agency.reminders_delivered import ensure_reminders_are_delivered

        ensure_reminders_are_delivered()  # what tells the person when it comes due
        summary = (
            f"Reminder set: {stored.text} — in {spoken_delay(supplied.delay)} "
            f"(id {stored.id}). {outstanding} outstanding."
        )
        return {
            "ok": True,
            "effect_verified": True,
            "effect_evidence": f"reminder_id={stored.id};due_at={stored.due_at:.0f}",
            "reminder_id": stored.id,
            "text": stored.text,
            "due_at": stored.due_at,
            "outstanding": outstanding,
            "message": summary,
            "summary": summary,
        }
