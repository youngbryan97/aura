"""What a turn's clock and token budget leave for the answer: the room kept for private thinking, the wait the asker named,
a second try, and which caller set the budget where the thinking spent all of it.

Lifted whole out of `inference_gate`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import logging
from typing import Any

from core.runtime.response_policy import how_long_the_asker_waits, what_is_left_of_their_wait

logger = logging.getLogger("Aura.InferenceGate")


class _ThinkingBudgetMixin:
    """Lifted whole out of InferenceGate; see inference_gate.py."""

    def _say_when_the_thinking_ate_the_answer(
        self, label: str, origin: str, cleaned: str
    ) -> None:
        """Name the caller when a whole token budget produced a stub of an answer.

        A reasoning model charges its private channel to the same budget as the
        answer. Where a caller has not declared what the answer needs, the channel
        is neither opened under a bound nor paid for, the model searches wherever
        it likes, and the budget can be gone before it concludes. What reaches the
        log is two true lines that look unrelated: the worker reporting that it
        decoded every token it was given, and the gate reporting a short answer.

        LIVE 2026-09-29: "decode=900 tokens/76.42s" and "Cortex response received
        (len=10)" — ten characters, "Okay. Here", where her verdict on her own
        result should have been. Nothing was wrong with either line and nothing
        was watching them together, so the reply fell back to reciting the rounds
        and the cause took a log read to find.

        This is that comparison, once, where both numbers are already known. It
        does not fix the caller — the fix is for the caller to declare its floor —
        but it says which caller, and the class is silent otherwise.
        """
        from .inference_gate import (
            record_degradation,
        )

        metadata = self.get_last_generation_metadata()
        if not metadata:
            return
        try:
            decoded = int(metadata.get("generated_tokens") or 0)
            allowed = int(
                metadata.get("actual_max_tokens")
                or metadata.get("requested_max_tokens")
                or 0
            )
        except (TypeError, ValueError):
            # not a failure: a receipt whose counts will not parse cannot be
            # compared, and this reports nothing rather than guessing.
            return
        if decoded <= 0 or allowed <= 0 or decoded < allowed:
            return
        # Tokens the answer actually carries, against the tokens it was charged.
        # A budget spent in full on an answer that is a fraction of it went
        # somewhere else, and the private channel is the only other place.
        said = len(str(cleaned or "").split())
        if said >= decoded / 4:
            return
        record_degradation(
            "inference.answer_budget",
            RuntimeError(
                f"thinking_spent_the_answer_budget:{origin or 'unattributed'}:"
                f"{decoded}_tokens_for_{said}_words"
            ),
            severity="warning",
            action=(
                f"{label} decoded its whole {allowed}-token budget for a "
                f"{said}-word answer; the caller declares no completion floor, "
                "so the private channel was unbounded"
            ),
        )

    @staticmethod
    def _the_clock_is_to_be_set(needed_s: float, clock_s: float, context: dict[str, Any], *, answers_somebody: bool) -> bool:
        """Whether this turn's clock is to be set again: it is too short for the answer, or this answers somebody who said
        how long they will wait and it is shorter than that. What they said counted only where private thinking had made the
        turn long already: a plain request had a clock of 103 s, and the 1,072 tokens that fit it (LIVE 23 December 2026).

        Every reply at the desktop is asked for through ``router.think``, which marks what it carries as a call of her own, so
        that was still so on the 24th: 162 of 290 replies had room for fewer than 3,000 tokens, and 51 of those took more than
        one piece from her model, against 8 of the other 128. A call that owes somebody a whole answer is the reply to them,
        whatever it came as.
        """
        given = context.get("answer_within_s")
        the_reply = answers_somebody or bool(context.get("semantic_completion_contract"))
        return needed_s > float(given or clock_s) or bool(
            the_reply and not given and float(clock_s) < (how_long_the_asker_waits() or 0.0))

    @classmethod
    def _reasoning_reserve_for_generation(
        cls,
        *,
        model: str,
        cognitive_mode: object = None,
        final_user_surface: bool,
        completion_floor: object,
        budget_tokens: object,
        seconds_remaining: object = 0.0,
        private_channel_budget: int | None = None,
        continues_a_reply: bool = False,
    ) -> int:
        """The reserve this exact generation role will receive in the worker.

        A reply being carried on begins in the reply, so the worker opens no private channel for it (chat_format.py::
        render_where_the_decode_begins). LIVE 23 December 2026: 7,626 tokens were set aside for one all the same, 566 were
        left to finish a long answer in, twice, and 8,269 characters she had written were withheld as cut off.
        """
        if continues_a_reply:
            return 0
        try:
            from core.brain.llm.chat_format import (
                answer_is_derived_for_generation,
                thinking_enabled_for_generation,
            )

            derived_here = answer_is_derived_for_generation(
                completion_floor=completion_floor,
                budget_tokens=budget_tokens,
                model_name=model,
                seconds_remaining=seconds_remaining,
            )
            native_thinking = thinking_enabled_for_generation(
                model,
                cognitive_mode=cognitive_mode,
                final_user_surface=final_user_surface,
                answer_is_derived_here=derived_here,
            )
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("Chat format unavailable, reserving nothing for reasoning: %s", exc)
            return 0
        if native_thinking is not True:
            return 0
        # The same number the worker adds: the measured reserve, or the
        # bound the decoder will hold on the channel when nothing has been
        # measured yet — which is every turn until a channel has run.
        try:
            from core.brain.llm.a_bounded_private_channel import the_channel_budget_for

            bounded = int(
                the_channel_budget_for(
                    max_tokens=budget_tokens,
                    seconds_left=seconds_remaining,
                    answer_floor=completion_floor,
                    model=model,
                    asked_for=private_channel_budget,
                )
            )
        except (ImportError, TypeError, ValueError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); no bounded completion figure for this turn",
                "the_channel_budget_for",
                type(exc).__name__,
                exc,
            )
            bounded = 0
        if type(private_channel_budget) is int and private_channel_budget > 0:
            # A declared private ceiling bounds decoded work even if the worker
            # allocates more room for its usual measured reserve.
            return private_channel_budget
        return max(cls._reasoning_reserve(model), bounded)

    @staticmethod
    def _foreground_retry_schedule(
        primary_attempt_elapsed: float,
        primary_timeout: float,
    ) -> tuple[float, ...]:
        """Return bounded retry delays for a failed foreground Cortex call.

        Where the asker said how long they will wait, a second try as long as the first has to fit in that. LIVE 23 December
        2026: a draft that went round in circles was refused after 41 s, and the turn ended with no answer for somebody who had
        said they would wait 40 minutes.
        """
        elapsed = max(0.0, float(primary_attempt_elapsed))
        retry_cutoff = min(45.0, max(0.0, float(primary_timeout)) * 0.4)
        if elapsed <= retry_cutoff or elapsed + 4.0 <= (what_is_left_of_their_wait() or 0.0):
            return (2.0,)
        return ()
