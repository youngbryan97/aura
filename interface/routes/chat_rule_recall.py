"""Let one whole measurement question select a previously checked owner rule."""
from __future__ import annotations

import re
from collections.abc import Callable
from hashlib import sha256
from json import dumps
from sqlite3 import Error as SqliteError
from typing import Any

from fastapi.responses import JSONResponse

from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.conversation.answer_provenance import AnswerProvenance
from core.conversation.our_shared_past import current_shared_past_scope
from core.conversation.rolling_dialogue import MAX_PAIRS, admitted_dialogue
from core.conversation.transcript_scope import recorded_time
from core.conversation.turn_evidence_custody import current_turn_evidence_custody
from core.language.quantity_relations import require_point_observations
from core.learning.measurement_notes import read_note_question
from core.learning.measurement_revision import read_input_revision
from core.learning.object_forecast import read_object_replacement
from core.learning.observed_procedure import read_application_inputs
from core.learning.prose_observations import named_question
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.executors import run_blocking_io, run_interactive_cpu
from core.runtime.state_ownership import state_root
from interface.routes.chat_http_shapes import OperationOutput
from interface.routes.chat_observed_procedure import (
    ProcedureRequest,
    _belongs_to,
    _compute,
    _key,
    _memory,
    _named_procedures,
    _open,
)


def _input_changes(said: str) -> dict | None:
    return read_object_replacement(said) or read_input_revision(said)


def _chain_application(label: str | tuple[str, ...], condition: str, rules: tuple[str, ...]) -> str:
    return dumps({"result": label, "condition": condition, "rules": rules}, sort_keys=True)


def _plan_memory() -> FloorPolicyMemory:
    return FloorPolicyMemory(state_root() / "data" / "owner_procedure_plans.sqlite3")


def _plan_id(owner: str, label: str | tuple[str, ...], rules: tuple[str, ...]) -> str:
    return canonical_request_hash({"owner": owner, "result": label, "rules": rules})


def _previous_plan(
    owner: str, label: str | tuple[str, ...], exchange: dict[str, Any],
    notation: Callable[[tuple[str, ...]], str],
) -> tuple[str, ...]:
    from core.learning.kept_procedure_goal import MAX_GOAL_RECIPES
    from interface.routes.chat_floor_analysis import _checked_observation_source

    evidence = AnswerProvenance.from_value(exchange.get("answer_provenance"))
    if evidence is None:
        return ()
    memory = _plan_memory()
    matched = []
    for finding in evidence.specialist_findings:
        for root in finding.get("evidence_roots", ()):
            if not re.fullmatch(r"[0-9a-f]{64}", root) or (record := memory.get(root)) is None:
                continue
            rules = record.get("rules")
            if (not isinstance(rules, list) or not 1 <= len(rules) <= MAX_GOAL_RECIPES
                    or not all(isinstance(rule, str) and re.fullmatch(r"[0-9a-f]{64}", rule) for rule in rules)
                    or len(set(rules)) != len(rules)):
                continue
            references = tuple(rules)
            if root == _plan_id(owner, label, references) and _checked_observation_source(
                exchange, notation=notation(references),
            ):
                matched.append(references)
    unique = tuple(dict.fromkeys(matched))
    return unique[0] if len(unique) == 1 else ()


async def _retain_plan(
    owner: str, label: str | tuple[str, ...], rules: tuple[str, ...],
) -> str | None:
    reference = _plan_id(owner, label, rules)
    try:
        kept = await run_blocking_io(
            lambda: _plan_memory().keep(reference, {"rules": list(rules)}), timeout_s=0.75,
        )
    except (OSError, SqliteError, TimeoutError):
        kept = False
    return reference if kept else None


def _kept_rules(owner: str, rules: tuple[str, ...]) -> tuple[dict[str, Any], ...]:
    memory = _memory()
    records = []
    for reference in rules:
        record = memory.get(_key(owner, reference))
        if record is None or record.get("receipt_sha256") != reference:
            return ()
        records.append(record)
    return tuple(records)


async def _compute_kept_chain(
    said: str, owner: str, condition: str, label: str, chain: list[dict[str, Any]],
) -> OperationOutput | None:
    from core.learning.kept_procedure_goal import compute_kept_goal, kept_goal_rule_receipts

    rules = ()
    try:
        if chain:
            def notation(starting_rules: tuple[str, ...]) -> str:
                return _chain_application(label, condition, starting_rules)

            rules = await run_blocking_io(_previous_plan, owner, label, chain[0], notation, timeout_s=0.75)
            if not rules:
                return None
            revised = _revised_source(condition, chain, said, lambda source: _chain_application(label, source, rules))
            if revised is None:
                return None
            condition = revised
            records = await run_blocking_io(_kept_rules, owner, rules, timeout_s=0.75)
            if not records:
                return _open("One of the rules used in the earlier calculation is unavailable.")
        else:
            records = await run_blocking_io(
                lambda: _memory().recent(lambda family, recipe: _belongs_to(owner, family, recipe), limit=128),
                timeout_s=0.75,
            )
            if not any(isinstance(examples := record.get("examples"), dict) and examples.get("outcome") == label
                       for record in records):
                return None
    except (OSError, SqliteError, TimeoutError):
        return _open("The retained rules are temporarily unavailable.", deferred=True) if rules else None
    request_digest = sha256(said.encode()).hexdigest()
    try:
        status, detail, proof = await run_interactive_cpu(
            compute_kept_goal, condition, label, records, request_digest, timeout_s=2.0,
        )
    except TimeoutError:
        return _open("Checking the kept dependencies reached its time limit.", deferred=True)
    if status == "missing":
        return _open("The earlier rules cannot calculate this result from the revised inputs.") if rules else None
    if status != "checked":
        return _open(detail)
    used = kept_goal_rule_receipts(proof)
    if rules and used != rules:
        return _open("The same kept rules could not be applied to the revised inputs.")
    reference = _plan_id(owner, label, used) if rules else await _retain_plan(owner, label, used)

    rendered = dumps(proof["result"], ensure_ascii=False)
    intermediate = ", ".join(
        f"**{step['outcome']}** = {dumps(step['value'], ensure_ascii=False)}" for step in proof["steps"][:-1]
    )
    text = f"The kept rules predict **{label}** = {rendered}."
    if intermediate:
        text += f"\n\nThe intermediate results are {intermediate}."
    if proof.get("agreeing_paths"):
        text += " Every checked rule combination gave this result for these inputs."
    stamp = sha256(_chain_application(label, condition, used).encode()).hexdigest()
    evidence = (request_digest, proof["receipt_sha256"], "sha256:" + stamp, *((reference,) if reference else ()))
    return OperationOutput(text, complete=True, status="native_problem_checked", computation_evidence=evidence,
                           value=rendered)


def _question(said: str) -> tuple[str, str] | None:
    if len(said) > 4096 or said.count("?") != 1:
        return None
    if not said.rstrip().endswith("?"):
        return read_note_question(said, MAX_SEMANTIC_PROGRAM_INPUTS, forecast=True)
    try:
        require_point_observations(said)
        condition, label = named_question(said, forecast=True)
        read_application_inputs(condition)
    except ValueError:
        return read_note_question(said, MAX_SEMANTIC_PROGRAM_INPUTS, forecast=True)
    return condition, label


def _recent_checked_question[T](
    recent: list[dict[str, Any]], session: str, turn: str, read: Callable[[str], T | None],
) -> tuple[T, list[dict[str, Any]]] | None:
    """Only a contiguous delivered series of revisions can lead back to the inputs."""
    from interface.routes.chat_floor_analysis import _checked_observation_source

    for size in range(1, min(MAX_PAIRS, len(recent)) + 1):
        entry = recent[-size]
        if (not isinstance(entry, dict) or entry.get("session_id") != session or entry.get("work_notices")
                or not _checked_observation_source(entry)):
            return None
        words = entry["user"]
        if (query := read(words)) is not None:
            chain = recent[-size:]
            window = admitted_dialogue(chain, session, turn)
            if window is None or window.partial_answers or len(window.messages) != 2 * size:
                return None
            # A reordered suffix can make a superseded question look
            # current even when its own delivery is perfectly valid.
            ids = {item["exchange_id"] for item in chain}
            for earlier in recent[:-size]:
                if not isinstance(earlier, dict) or earlier.get("exchange_id") in ids:
                    return None
                closed = recorded_time(earlier.get("timestamp"))
                if closed is None or closed > window.messages[0][2]:
                    return None
            return query, chain
        if not _input_changes(words):
            return None
    return None


def _recent_question(
    recent: list[dict[str, Any]], session: str, turn: str,
) -> tuple[str, str, list[dict[str, Any]]] | None:
    prior = _recent_checked_question(recent, session, turn, _question)
    return (*prior[0], prior[1]) if prior is not None else None


def _application(reference: str, label: str, source: str) -> str:
    return dumps({"procedure": reference, "result": label, "condition": source}, sort_keys=True)


def _revised(
    source: str, label: str, reference: str, chain: list[dict[str, Any]], said: str,
) -> str | None:
    return _revised_source(source, chain, said, lambda current: _application(reference, label, current))


def _revised_source(
    source: str, chain: list[dict[str, Any]], said: str, notation: Callable[[str], str],
    *, aliases: dict[str, str] | None = None,
) -> str | None:
    from interface.routes.chat_floor_analysis import _checked_observation_source

    values = read_application_inputs(source)
    for entry, words in zip(chain, [item["user"] for item in chain[1:]] + [said], strict=True):
        if not _checked_observation_source(entry, notation=notation(source)):
            return None
        changes = _input_changes(words)
        if changes and aliases is not None:
            if changes.keys() - aliases.keys():
                return None
            changes = {aliases[name]: value for name, value in changes.items()}
        if not changes or any(name not in values or type(values[name]) is not type(new)
                              for name, new in changes.items()):
            return None
        values.update(changes)
        source = ", ".join(f"{key}={dumps(value)}" for key, value in values.items())
        try:
            if read_application_inputs(source) != values:
                return None
        except ValueError:
            return None
    return source


async def recall_measurement_rule(said: str, recent: list[dict[str, Any]]) -> JSONResponse | None:
    """Try a saved computation after direct answers and active measurements."""
    from interface.routes.chat_floor_analysis import _deliver_source_computation
    from interface.routes.chat_inquiry_clarification import _active_owner

    if (not _active_owner(said) or (scope := current_shared_past_scope()) is None
            or (custody := current_turn_evidence_custody()) is None):
        return None
    chain = []
    if query := _question(said):
        condition, label = query
    elif _input_changes(said) and (previous := _recent_question(recent, scope.session_id, custody.turn_id)):
        condition, label, chain = previous
    else:
        return None
    owner = canonical_request_hash({"principal": scope.principal_id, "surface": scope.principal_surface})

    async def from_chain() -> JSONResponse | None:
        combined = await _compute_kept_chain(said, owner, condition, label, chain)
        if combined is None:
            return None
        return await _deliver_source_computation(said, combined, "kept rules and the supplied inputs", scope.session_id)

    try:
        candidates = await run_blocking_io(
            lambda: _named_procedures(owner, label, condition, exact_inputs=True), timeout_s=0.75,
        )
    except (OSError, SqliteError, TimeoutError):
        return None
    if not candidates:
        return await from_chain()
    if chain and len(candidates) != 1:
        return await from_chain()
    if len(candidates) != 1:
        result = _open(f"Several kept procedures predict **{label}** from these inputs. Which reference should I use?")
    else:
        reference = candidates[0].get("receipt_sha256")
        if not isinstance(reference, str) or not re.fullmatch(r"[0-9a-f]{64}", reference):
            return None
        if chain:
            updated = _revised(condition, label, reference, chain, said)
            if updated is None:
                return await from_chain()
            condition = updated
        # Reopen the exact receipt under this owner. An indexed match alone
        # can neither supply the calculation nor select a replacement.
        asked = ProcedureRequest(condition, reference, label)
        stamp = "sha256:" + sha256(_application(reference, label, condition).encode()).hexdigest()
        result = await _compute(asked, owner, sha256(said.encode()).hexdigest(), observation_source=stamp)
    return await _deliver_source_computation(said, result, "a kept procedure and the supplied inputs", scope.session_id)
