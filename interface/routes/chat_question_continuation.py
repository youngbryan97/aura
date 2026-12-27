"""Reopen a proved whole question from the same uninterrupted conversation."""

from __future__ import annotations

import json
from typing import Any

HISTORY_LIMIT = 5


def _notation(text: str) -> str | None:
    from core.cognition.native_problem import read_native_request

    notation = read_native_request(text)
    if notation and json.loads(notation)["backend"] == "whole question reasoning":
        return notation
    return None


def continue_from_exchanges(
    history: list[dict[str, Any]], said: str, session: str, turn: str,
) -> tuple[str, str] | None:
    from core.cognition.question_continuation import continue_question
    from core.conversation.rolling_dialogue import admitted_dialogue
    from core.conversation.transcript_scope import recorded_time
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from interface.routes.chat_floor_analysis import _checked_observation_source

    if not history or not turn:
        return None
    # Do not let a reordered suffix make an older, self-contained question
    # look current. The admitted window by itself stops at the first gap.
    history = history[-HISTORY_LIMIT:]
    for before, after in zip(history, history[1:]):
        if not isinstance(before, dict) or not isinstance(after, dict):
            return None
        closed = recorded_time(before.get("timestamp"))
        opened = recorded_time(after.get("opened_at"))
        if closed is None or opened is None or closed > opened:
            return None
    chain = []
    for exchange in reversed(history):
        if (not isinstance(exchange, dict) or exchange.get("session_id") != session
                or exchange.get("work_notices") or exchange.get("measurement_problem_sha256")
                or not _checked_observation_source(exchange)):
            return None
        chain.insert(0, exchange)
        window = admitted_dialogue(chain, session, turn)
        if window is None or window.partial_answers or len(window.messages) != 2 * len(chain):
            return None
        original = exchange["user"]
        if (notation := _notation(original)) is None:
            continue
        # A fresh, self-contained question resets the source. Every later
        # request must reproduce its *own* previous native input digest.
        for index, item in enumerate(chain):
            if not _checked_observation_source(item, notation=notation):
                return None
            if index + 1 < len(chain):
                followup = chain[index + 1]["user"]
                original = continue_question(original, followup)
                if not original or not (notation := _notation(original)):
                    return None
        merged = continue_question(original, said)
        if not merged or not (notation := _notation(merged)):
            return None
        reference = canonical_request_hash({
            "session": session, "questions": [item["dialogue_binding"] for item in chain],
        })
        return notation, reference
    return None
