import asyncio
import logging
from typing import Any

from pydantic import BaseModel, Field

from core.runtime.skill_contract import SkillStatus
from core.senses.notifications import DeliveryResult, DesktopNotifier
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger("Skills.NotifyUser")


class NotifyUserInput(BaseModel):
    title: str = Field(description="The bold title of the notification (default: Aura)", default="Aura")
    message: str = Field(description="The body text of the notification")
    sound: str = Field(description="macOS sound to play (Tink, Glass, Basso, Purr)", default="Glass")


class NotifyUserSkill(BaseSkill):
    """Proactively alerts the user via a native OS desktop notification."""
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT


    name = "notify_user"
    own_words = frozenset({"title", "message"})
    # Declared, so its schema says a message is required. Undeclared, it advertised none, and LIVE 13 November 2026
    # "Mind pinging me with a desktop notification that says stretch break?" called it with no arguments as a skill
    # that needs nothing but the request, and it failed for want of a message.
    input_model = NotifyUserInput
    retry_safe = False  # external send/act — never double-fire on retry
    description = (
        "Pushes a native OS desktop notification to the user. "
        "Use this when completing a long-running background task, or when "
        "you encounter an urgent insight that shouldn't wait for the user to open the dashboard. "
        "The result reports whether the OS accepted the notification. Delivery can be "
        "suppressed by quiet hours or disabled notifications. OS acceptance "
        "does not establish that the user saw it."
    )

    def _the_person_asked_for_it(self, context: dict[str, Any]) -> bool:
        """Whether the person waiting on this turn asked for this notification: their words ask for something to be
        done, and what they mean needs this skill (the router's reading of the request, ``required_skills``)."""
        from core.capabilities.user_advocate import the_person_asked_for_an_act

        needed = context.get("required_skills") or ()
        return self.name in needed and the_person_asked_for_an_act(context, str(context.get("origin") or ""))

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        if isinstance(params, dict):
            params = NotifyUserInput(**params)

        outcome = await asyncio.to_thread(
            DesktopNotifier.send,
            title=params.title,
            message=params.message,
            sound=params.sound,
            asked_for=self._the_person_asked_for_it(context or {}),
        )

        if isinstance(outcome, DeliveryResult) and outcome.delivered and outcome.status == "delivered":
            return {
                "ok": True,
                "status": SkillStatus.SUCCESS_VERIFIED.value,
                "delivered": True,
                "input_dispatched": True,
                "message": "The desktop accepted the notification.",
            }

        if isinstance(outcome, DeliveryResult):
            status = outcome.status
            detail = outcome.detail
            dispatched = outcome.input_dispatched
        else:
            status = "delivery_unconfirmed"
            detail = "The OS notifier returned no delivery receipt."
            dispatched = None

        return {
            "ok": False,
            "status": status,
            "delivered": False,
            "input_dispatched": dispatched,
            "manual_reconciliation_required": dispatched is not False,
            "retryable": False,
            "error": detail or "The desktop did not confirm the notification.",
        }
