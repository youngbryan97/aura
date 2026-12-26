"""Replay vocabulary from the immediately preceding checked trial account."""
from __future__ import annotations

import json
from typing import Any


def checked_trial_wording_source(chain: list[dict[str, Any]], session: str, turn: str) -> str | None:
    """Admit only a stand-alone account from this conversation and its own receipt."""
    from core.cognition.native_problem import read_native_request
    from core.conversation.rolling_dialogue import admitted_dialogue
    from interface.routes.chat_floor_analysis import _checked_observation_source

    if not chain or not turn or any(not isinstance(entry, dict) or entry.get("work_notices") for entry in chain):
        return None
    source = chain[0]
    if (source.get("session_id") != session or source.get("measurement_problem_sha256")
            or not _checked_observation_source(source)):
        return None
    window = admitted_dialogue(chain, session, turn)
    if window is None or window.partial_answers or len(window.messages) != 2 * len(chain):
        return None
    wording_source = source["user"]
    notation = read_native_request(wording_source)
    if (notation and json.loads(notation)["backend"] == "finite transition account"
            and _checked_observation_source(source, notation=notation)):
        return wording_source
    return None


def transferred_trial_notation(text: str, wording_source: str) -> str | None:
    from core.cognition.transition_account import decode_account

    if decode_account(text, wording_source=wording_source) is None:
        return None
    return json.dumps({
        "schema": "aura.native_problem.v1",
        "backend": "finite transition account",
        "inputs": {"text": text, "wording_source": wording_source},
    })


def trial_wording_reference(chain: list[dict[str, Any]], session: str) -> str:
    from core.runtime.chat_delivery_journal import canonical_request_hash

    return canonical_request_hash({"session": session, "trials": [entry["dialogue_binding"] for entry in chain]})


def transfer_trials(entry: dict[str, Any], said: str, session: str, turn: str) -> tuple[str, str] | None:
    chain = [entry]
    if (source := checked_trial_wording_source(chain, session, turn)) is not None:
        if (notation := transferred_trial_notation(said.strip(), source)) is not None:
            return notation, trial_wording_reference(chain, session)
    return None
