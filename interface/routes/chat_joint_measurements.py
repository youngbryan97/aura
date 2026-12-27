"""Answer one shared-condition question with a checked plan for its requested results."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from json import dumps
from sqlite3 import Error as SqliteError
from typing import Any

from fastapi.responses import JSONResponse

from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.language.quantity_relations import require_point_observations
from core.learning.kept_procedure_goal import MAX_GOAL_RESULTS, compute_kept_goals, kept_goal_rule_receipts
from core.learning.measurement_role_transfer import transferred_measurement_question
from core.learning.observed_procedure import read_application_inputs
from core.learning.prose_observations import named_joint_question
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_blocking_io, run_interactive_cpu
from interface.routes.chat_http_shapes import OperationOutput
from interface.routes.chat_kept_goal_history import CheckedGoalRequest, reopen_checked_goal, retain_checked_goal
from interface.routes.chat_observed_procedure import _belongs_to, _memory, _open


def _read_question(said: str) -> CheckedGoalRequest | None:
    if not said.rstrip().endswith("?") or said.count("?") != 1:
        return None
    transfer = transferred_measurement_question(said, max_results=MAX_GOAL_RESULTS)
    if transfer is not None:
        return CheckedGoalRequest(transfer.condition, transfer.targets, transfer.pairs)
    try:
        require_point_observations(said)
        condition, targets = named_joint_question(said)
        read_application_inputs(condition)
    except ValueError:
        return None
    return CheckedGoalRequest(condition, targets) if len(targets) <= MAX_GOAL_RESULTS else None


async def recall_joint_measurements(said: str, recent: list[dict[str, Any]]) -> JSONResponse | None:
    from interface.routes.chat_floor_analysis import _deliver_source_computation
    from interface.routes.chat_inquiry_clarification import _active_owner

    scope, custody = current_shared_past_scope(), current_turn_evidence_custody()
    if scope is None or custody is None or not _active_owner(said):
        return None
    owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})
    if (asked := _read_question(said)) is None:
        reopened = await reopen_checked_goal(said, recent, owner, scope.session_id, custody.turn_id, _read_question)
        if reopened is None:
            return None
        if isinstance(reopened, OperationOutput):
            return await _deliver_source_computation(said, reopened, "the preceding exchange", scope.session_id)
        asked, records, rules = reopened.request, reopened.artifacts, reopened.rules
    else:
        records, rules = await _recent_rules(owner), ()
    if not asked.pairs and not any(isinstance(examples := record.get("examples"), dict)
                                   and examples.get("outcome") in asked.targets for record in records):
        return None
    output = await _calculate(said, asked, records, owner, rules)
    if output is None:
        return None
    source = ("your stated correspondences, kept rules and supplied inputs" if asked.pairs
              else "kept rules and the supplied inputs")
    return await _deliver_source_computation(said, output, source, scope.session_id, partial_evidence=True)


async def _recent_rules(owner: str) -> tuple[dict[str, Any], ...]:
    try:
        return await run_blocking_io(
            lambda: _memory().recent(lambda family, recipe: _belongs_to(owner, family, recipe), limit=128),
            timeout_s=0.75,
        )
    except (OSError, SqliteError, TimeoutError):
        return ()


async def _calculate(
    said: str, asked: CheckedGoalRequest, records: tuple[dict[str, Any], ...],
    owner: str, reopened: tuple[str, ...],
) -> OperationOutput | None:
    digest = sha256(said.encode()).hexdigest()
    try:
        status, detail, proof = await run_interactive_cpu(
            compute_kept_goals, asked.condition, asked.targets, records, digest, timeout_s=2.0,
        )
    except TimeoutError:
        return _open("Checking the kept dependencies reached its time limit.", deferred=True)
    if reopened and status != "checked":
        return _open(detail or "The earlier rules cannot calculate every result from the revised inputs.")
    if status == "missing":
        return _open("The stated correspondences did not lead to a checked calculation from the supplied inputs.") if asked.pairs else None
    aliases = {original: name for name, original in asked.pairs}
    result = _render(digest, status, detail, proof, aliases)
    if asked.pairs and result.computation_evidence:
        pairs = ", ".join(f"**{name}** as **{original}**" for name, original in asked.pairs)
        result = replace(result, text=f"Using your stated correspondences, I treated {pairs}.\n\n{result.text}")
    return await retain_checked_goal(result, owner, asked, proof, reopened=reopened)


def _render(
    digest: str, status: str, detail: str, proof: dict[str, Any], aliases: dict[str, str],
) -> OperationOutput:
    if status not in {"checked", "partial"}:
        return _open(detail)
    results = {proof["outcome"]: proof["result"]} if "outcome" in proof else proof["results"]
    lines = "\n".join(f"- **{aliases.get(name, name)}** = {dumps(value, ensure_ascii=False)}"
                      for name, value in results.items())
    text = f"The kept rules predict these results.\n\n{lines}"
    if proof.get("unresolved"):
        missing = ", ".join(f"**{aliases.get(name, name)}**" for name in proof["unresolved"])
        text += f"\n\nThe supplied inputs and kept rules leave {missing} unresolved."
    if proof.get("ambiguous"):
        disputed = ", ".join(f"**{aliases.get(name, name)}**" for name in proof["ambiguous"])
        text += f"\n\nSeveral combinations of kept rules could supply {disputed}."
    if proof.get("agreeing_paths"):
        agreed = ", ".join(f"**{aliases.get(name, name)}**" for name in proof["agreeing_paths"])
        text += f"\n\nEvery checked rule combination agreed on {agreed} for these inputs."
    if proof.get("unused_inputs"):
        unused = ", ".join(f"**{aliases.get(name, name)}**" for name in proof["unused_inputs"])
        text += f" The checked results did not use {unused}."
    complete = status == "checked"
    evidence = (digest, proof["receipt_sha256"], *kept_goal_rule_receipts(proof))
    return OperationOutput(text, complete=complete, computation_evidence=evidence,
                           status="native_problem_checked" if complete else "native_problem_unresolved")
