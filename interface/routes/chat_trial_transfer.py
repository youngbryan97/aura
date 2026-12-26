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


def replay_trial_input(chain: list[dict[str, Any]], said: str, wording_source: str | None = None) -> str | None:
    """Rebuild the original input from an already admitted series of questions and replies."""
    from hashlib import sha256

    from core.cognition.native_problem import read_native_request
    from core.cognition.transition_account import learned_trial_reply, trial_reply, with_trial_reply
    from core.cognition.worked_apart import settle_transition_account

    combined = chain[0]["user"]
    for prior, reply in zip(chain, [item["user"] for item in chain[1:]] + [said], strict=True):
        inputs = {"text": combined}
        if wording_source is not None:
            inputs["wording_source"] = wording_source
        notation = (read_native_request(combined) if wording_source is None
                    else transferred_trial_notation(combined, wording_source))
        if (not notation or json.loads(notation)["backend"] != "finite transition account"
                or prior.get("measurement_problem_sha256") != sha256(notation.encode()).hexdigest()):
            return None
        _, answer, method, receipt = settle_transition_account(inputs)
        if receipt.get("status") != "unresolved" or prior["aura"] != f"{answer} {method}":
            return None
        gap = receipt.get("next_observation")
        added = trial_reply(reply, gap) or learned_trial_reply(reply, gap, combined, wording_source=wording_source)
        if added is None:
            return None
        combined = with_trial_reply(combined, added)
    result = (read_native_request(combined) if wording_source is None
              else transferred_trial_notation(combined, wording_source))
    if not result or json.loads(result)["backend"] != "finite transition account":
        return None
    return result


def clarified_trial_source(
    exchanges: list[dict[str, Any]], following: int, session: str, turn: str,
) -> tuple[str, list[dict[str, Any]]] | None:
    """Recover a checked account assembled over several turns without skipping an exchange."""
    from core.cognition.transition_account import transition_account_source
    from core.conversation.rolling_dialogue import MAX_PAIRS
    from interface.routes.chat_floor_analysis import _admit_measurements, _checked_observation_source

    last = len(exchanges) - 1 - following
    if last < 1 or following < 0 or not isinstance(source := exchanges[last], dict):
        return None
    if source.get("measurement_problem_sha256") or not _checked_observation_source(source):
        return None
    for i in range(last - 1, max(-1, len(exchanges) - MAX_PAIRS - 1), -1):
        prior = exchanges[i]
        if (not isinstance(prior, dict) or not prior.get("measurement_problem_sha256")
                or not isinstance(text := prior.get("user"), str)):
            return None
        if transition_account_source(text) is None:
            continue
        chain = exchanges[i:]
        required = [j != last for j in range(i, len(exchanges))]
        if not _admit_measurements(exchanges, chain, required, session, turn):
            return None
        notation = replay_trial_input(exchanges[i:last], source["user"])
        if notation is None or not _checked_observation_source(source, notation=notation):
            return None
        return json.loads(notation)["inputs"]["text"], chain
    return None


def transfer_from_recent(
    history: list[dict[str, Any]], said: str, session: str, turn: str,
) -> tuple[str, str] | None:
    """Transfer only the last checked account, whether delivered in one turn or several."""
    if not history:
        return None
    if direct := transfer_trials(history[-1], said, session, turn):
        return direct
    if joined := clarified_trial_source(history, 0, session, turn):
        source, chain = joined
        if notation := transferred_trial_notation(said.strip(), source):
            return notation, trial_wording_reference(chain, session)
    return None
