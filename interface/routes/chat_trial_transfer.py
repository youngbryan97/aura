"""Recheck a trial reading from an admitted exchange or an owner-selected account."""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from interface.routes.chat_http_shapes import OperationOutput
    from interface.routes.chat_observed_procedure import ProcedureRequest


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


def replay_trial_input(
    chain: list[dict[str, Any]], said: str, wording_source: str | None = None, *, applied_to: str | None = None,
) -> str | None:
    """Rebuild the original input from an already admitted series of questions and replies."""
    from hashlib import sha256

    from core.cognition.native_problem import read_native_request
    from core.cognition.transition_account import learned_trial_reply, trial_reply, with_trial_reply
    from core.cognition.worked_apart import settle_transition_account

    combined = chain[0]["user"] if applied_to is None else applied_to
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
    from interface.routes.chat_floor_analysis import (
        _admit_measurements,
        _checked_observation_source,
    )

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


def _report_id(owner: str, source: str, origin: str) -> str:
    from core.runtime.chat_delivery_journal import canonical_request_hash

    return canonical_request_hash({"owner": owner, "trial_report": source, "origin": origin, "version": 1})


def _trial_report_source(record: dict[str, Any], owner: str, reference: str) -> str | None:
    source, origin = record.get("text"), record.get("origin")
    if (record.get("schema") != "aura.trial_report.v1" or not isinstance(source, str) or len(source) > 4096
            or not isinstance(origin, str) or len(origin) != 64 or record.get("receipt_sha256") != reference
            or _report_id(owner, source, origin) != reference):
        return None
    return source


def replay_kept_trial_input(
    chain: list[dict[str, Any]], said: str, session: str, application: ProcedureRequest,
) -> tuple[str, str] | None:
    """Reopen the owner's selection after admission of every unresolved exchange."""
    from sqlite3 import Error as SqliteError

    from core.conversation.our_shared_past import current_shared_past_scope
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from interface.routes.chat_inquiry_clarification import _active_owner
    from interface.routes.chat_observed_procedure import _key, _memory

    scope = current_shared_past_scope()
    reference = application.reference
    if (not reference or not _active_owner(said) or scope is None or scope.session_id != session
            or any(entry.get("session_id") != session for entry in chain)):
        return None
    owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})
    try:
        record = _memory().get(_key(owner, reference))
    except (OSError, SqliteError):
        return None
    if not record or not (source := _trial_report_source(record, owner, reference)):
        return None
    # Replay the target account. Keep the command and its exact reference in the dialogue binding.
    result = replay_trial_input(chain, said, source, applied_to=application.source)
    return (result, trial_wording_reference(chain, session)) if result else None


async def keep_previous_account(owner: str, session: str, said: str) -> OperationOutput:
    """Replay the selected report before retaining it under the requesting owner."""
    from hashlib import sha256
    from sqlite3 import Error as SqliteError

    from core.cognition.transition_account import checked_trial_wording
    from core.conversation.rolling_dialogue import MAX_PAIRS
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.learning.constrained_wording import AnchoredForm
    from core.runtime.executors import run_blocking_io, run_interactive_cpu
    from interface.routes.chat_http_shapes import OperationOutput
    from interface.routes.chat_memory_state import _recent_completed_conversation_exchanges
    from interface.routes.chat_observed_procedure import _key, _memory, _open

    custody = current_turn_evidence_custody()
    if custody is None or custody.session_id != session or not custody.admits_current_execution():
        return _open("I need a checked trial from this conversation.")
    records = await _recent_completed_conversation_exchanges(
        current_user_message=said, session_id=session, limit=MAX_PAIRS, allow_cross_session=False,
    )

    def verified_report() -> tuple[dict[str, str], bool] | None:
        chain = records[-1:]
        source = checked_trial_wording_source(chain, session, custody.turn_id)
        if source is None:
            joined = clarified_trial_source(records, 0, session, custody.turn_id)
            if joined is None:
                return None
            source, chain = joined
        if (wording := checked_trial_wording(source)) is None:
            return None
        origin = trial_wording_reference(chain, session)
        return {"schema": "aura.trial_report.v1", "text": source, "origin": origin,
                "receipt_sha256": _report_id(owner, source, origin)}, isinstance(wording, AnchoredForm)

    try:
        checked = await run_interactive_cpu(verified_report, timeout_s=1.5)
        if checked is None:
            return _open("I need a checked trial account with a learned field order immediately before this request.")
        record, anchored = checked
        reference = record["receipt_sha256"]
        key = _key(owner, reference)
        if not await run_blocking_io(lambda: _memory().keep(key, record), timeout_s=0.75):
            return _open("I couldn't confirm the trial report was saved.")
    except (OSError, SqliteError, TimeoutError):
        return _open("I couldn't confirm storage of the trial report.", deferred=True)
    instruction = "Pair each shorthand with a full observation and include another trial in that form."
    if anchored:
        instruction = ("Begin the continuous run with a full observation and include at least two short entries. "
                       "After the log, write “Entry 2 means” followed by the full observation for the first short entry.")
    return OperationOutput(
        f"I kept the trial account. To reuse its wording, write “Apply procedure `{reference}` to” "
        f"followed by a new account. {instruction}",
        complete=True, status="native_problem_checked",
        computation_evidence=(sha256(said.encode()).hexdigest(), reference, record["origin"]),
    )


async def apply_trial_report(record: dict[str, Any], owner: str, reference: str, text: str, digest: str) -> OperationOutput:
    """Transfer syntax only. Prove the policy again over the target observations."""
    from core.runtime.executors import run_interactive_cpu
    from interface.routes.chat_floor_analysis import _work_observed_native_problem
    from interface.routes.chat_observed_procedure import _open

    source = _trial_report_source(record, owner, reference)
    if not source:
        return _open("I couldn't verify this trial report for your account.")
    try:
        notation = await run_interactive_cpu(transferred_trial_notation, text, source, timeout_s=1.5)
    except TimeoutError:
        return _open("I ran out of time checking the new trial report.", deferred=True)
    if not notation:
        return _open("I couldn't verify the field order against the new report. Include the local controls, "
                     "a translated example of each form and a separate trial in that form.")
    result = await _work_observed_native_problem(
        notation, medium="operator", digest=digest, budget_s=6.0, reference=reference,
    )
    if result is None:
        return _open("The new report did not yield a checked policy.")
    return result
