"""Learn and reuse a checked procedure from the owner's stated observations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from sqlite3 import Error as SqliteError
from typing import TYPE_CHECKING, Any

from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_blocking_io, run_interactive_cpu
from core.runtime.state_ownership import state_root
from core.runtime.the_turn_clock import time_for_supporting_read
from interface.routes.chat_http_shapes import OperationOutput

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse

_COMMAND = re.compile(
    r"(?:(?:learn and keep|derive and keep) a procedure from(?: these observations)?\s*:)"
    r"\s*(?P<observations>\S[\s\S]*)|"
    r"apply (?:the )?(?:kept )?procedure (?P<mark>`?)(?P<reference>[0-9a-f]{64})(?P=mark) to\s+(?P<inputs>\S[\s\S]*)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ProcedureRequest:
    source: str
    reference: str | None


def read_procedure_request(said: str) -> ProcedureRequest | None:
    """The complete turn must select learning or one previously kept procedure."""
    match = _COMMAND.fullmatch(said.strip())
    if match is None:
        return None
    reference = match["reference"]
    return ProcedureRequest(
        match["inputs"] if reference else match["observations"],
        reference.casefold() if reference else None,
    )


def _key(scope: str, receipt_id: str) -> str:
    return canonical_request_hash({"owner": scope, "observed_procedure": receipt_id})


def _memory() -> FloorPolicyMemory:
    return FloorPolicyMemory(state_root() / "data" / "owner_observed_procedures.sqlite3")


def _open(text: str, *, deferred: bool = False) -> OperationOutput:
    status = "native_problem_deferred" if deferred else "native_problem_unresolved"
    return OperationOutput(text, status=status, computation_deferred=deferred)


async def _compute(asked: ProcedureRequest, owner: str, request_digest: str) -> OperationOutput:
    from core.cognition.worked_apart import DeferredWork, Worked, worked_apart
    from core.learning.observed_procedure import verifies_observed_procedure_source

    origin = "owner-chat:" + request_digest
    reference = asked.reference
    retained = None
    if reference:
        try:
            retained = await run_blocking_io(lambda: _memory().get(_key(owner, reference)), timeout_s=0.75)
        except (OSError, SqliteError, TimeoutError):
            return _open("The kept procedures are temporarily unavailable.", deferred=True)
        if not retained or retained.get("receipt_sha256") != reference:
            return _open("I couldn't find that kept procedure in your account.")

    arguments: dict[str, Any] = {"text": asked.source, "path": origin, "apply": reference is not None}
    if retained is not None:
        arguments["retained_artifact"] = retained
    result = await worked_apart("observed_procedure", arguments, within_s=time_for_supporting_read(6.0))
    if isinstance(result, DeferredWork):
        return _open(result.explanation, deferred=True)
    if not isinstance(result, Worked) or result.engine != "observed_procedure":
        return _open("The procedure engine did not return a checked result.")
    if not result.established:
        return _open(result.how)

    artifact = result.evidence
    try:
        checked = await run_interactive_cpu(
            verifies_observed_procedure_source, asked.source, origin, artifact,
            apply=reference is not None, retained_artifact=retained, timeout_s=1.5,
        )
    except TimeoutError:
        return _open("The independent procedure check reached its time limit.", deferred=True)
    if not checked or artifact is None:
        return _open("The procedure did not replay against the supplied observations.")

    receipt_id = artifact["receipt_sha256"]
    if reference:
        value = dumps(artifact["result"], ensure_ascii=False)
        text = f"The kept procedure computes {value} for these inputs."
        if not artifact["input_previously_checked"]:
            text += " This case is a prediction from the procedure. Its outcome hasn't been observed."
    else:
        if not (names := artifact["examples"].get("fields")):
            return _open("Name each input and the outcome in the observations so the procedure can be applied.")
        try:
            kept = await run_blocking_io(
                lambda: _memory().keep(_key(owner, receipt_id), artifact), timeout_s=0.75,
            )
        except (OSError, SqliteError, TimeoutError):
            kept = False
        if not kept:
            return _open("The procedure passed its checks, but I couldn't confirm it was kept.")
        checks = len(artifact["check_receipts"])
        fields = ", ".join(names)
        text = (
            f"I kept a procedure with inputs **{fields}**. It reproduced the training cases "
            f"and all {checks} distinct check cases.\n\n"
            f"Reference `{receipt_id}`. Use `Apply procedure {receipt_id} to …` "
            "with a value for each input."
        )
    evidence = (request_digest, receipt_id)
    if reference:
        evidence += (reference,)
    return OperationOutput(text, complete=True, status="native_problem_checked",
                           computation_evidence=evidence)


async def run_chat_procedure(said: str) -> JSONResponse | None:
    from core.conversation.our_shared_past import current_shared_past_scope
    from interface.routes.chat_floor_analysis import _deliver_source_computation
    from interface.routes.chat_inquiry_clarification import _active_owner

    if not _active_owner(said) or (asked := read_procedure_request(said)) is None:
        return None
    if (scope := current_shared_past_scope()) is None:
        return None
    owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})
    result = await _compute(asked, owner, sha256(said.encode()).hexdigest())
    source = ("the referenced procedure and the supplied inputs" if asked.reference
              else "the supplied observations and the separate check cases")
    return await _deliver_source_computation(said, result, source, scope.session_id)
