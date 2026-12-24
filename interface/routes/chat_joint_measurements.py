"""Answer one shared-condition question with a checked plan for its requested results."""

from __future__ import annotations

from hashlib import sha256
from json import dumps
from sqlite3 import Error as SqliteError
from typing import Any

from fastapi.responses import JSONResponse

from core.conversation.our_shared_past import current_shared_past_scope
from core.language.quantity_relations import require_point_observations
from core.learning.kept_procedure_goal import MAX_GOAL_RESULTS, compute_kept_goals
from core.learning.prose_observations import named_joint_question
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_blocking_io, run_interactive_cpu
from interface.routes.chat_http_shapes import OperationOutput
from interface.routes.chat_observed_procedure import _belongs_to, _memory, _open


async def recall_joint_measurements(said: str) -> JSONResponse | None:
    from interface.routes.chat_floor_analysis import _deliver_source_computation
    from interface.routes.chat_inquiry_clarification import _active_owner

    if (not said.rstrip().endswith("?") or said.count("?") != 1
            or not _active_owner(said) or (scope := current_shared_past_scope()) is None):
        return None
    try:
        require_point_observations(said)
        condition, targets = named_joint_question(said)
    except ValueError:
        return None
    if len(targets) > MAX_GOAL_RESULTS:
        return None
    owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})
    try:
        records = await run_blocking_io(
            lambda: _memory().recent(lambda family, recipe: _belongs_to(owner, family, recipe), limit=128),
            timeout_s=0.75,
        )
    except (OSError, SqliteError, TimeoutError):
        return None
    if not any(isinstance(examples := record.get("examples"), dict) and examples.get("outcome") in targets
               for record in records):
        return None
    digest = sha256(said.encode()).hexdigest()
    try:
        status, detail, proof = await run_interactive_cpu(
            compute_kept_goals, condition, targets, records, digest, timeout_s=2.0,
        )
    except TimeoutError:
        result = _open("Checking the kept dependencies reached its time limit.", deferred=True)
    else:
        if status == "missing":
            return None
        result = _render(digest, status, detail, proof)
    return await _deliver_source_computation(
        said, result, "kept rules and the supplied inputs", scope.session_id, partial_evidence=True,
    )


def _render(digest: str, status: str, detail: str, proof: dict[str, Any]) -> OperationOutput:
    if status not in {"checked", "partial"}:
        return _open(detail)
    lines = "\n".join(f"- **{name}** = {dumps(value, ensure_ascii=False)}"
                      for name, value in proof["results"].items())
    text = f"The kept rules predict these results.\n\n{lines}"
    if proof["unresolved"]:
        missing = ", ".join(f"**{name}**" for name in proof["unresolved"])
        text += f"\n\nThe supplied inputs and kept rules leave {missing} unresolved."
    if proof["ambiguous"]:
        disputed = ", ".join(f"**{name}**" for name in proof["ambiguous"])
        text += f"\n\nSeveral combinations of kept rules could supply {disputed}."
    if proof["unused_inputs"]:
        unused = ", ".join(f"**{name}**" for name in proof["unused_inputs"])
        text += f" The checked results did not use {unused}."
    complete = status == "checked"
    evidence = (digest, proof["receipt_sha256"], *(step["rule_receipt"] for step in proof["steps"]))
    return OperationOutput(text, complete=complete, computation_evidence=evidence,
                           status="native_problem_checked" if complete else "native_problem_unresolved")
