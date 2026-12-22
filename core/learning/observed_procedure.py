"""Acquire and replay bounded exact procedures from observed examples.

One composition is frozen using support rows alone. Separate check rows
can refute that composition. The resulting artifact records a finite
observation claim and carries no authority to select or dispatch an effect.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.learning.procedure_induction import Instruction, ProcedureInducer, Program, TaskInstance
from core.learning.semantic_program_floor import (
    compile_source_independent_program_to_floor,
    execute_semantic_floor_program,
    semantic_program_structural_key,
)
from core.learning.semantic_program_ir import (
    MAX_SEMANTIC_PROGRAM_INPUTS,
    MAX_SEMANTIC_PROGRAM_STEPS,
    SemanticValue,
    normalize_semantic_value,
    semantic_value_to_json,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

EXAMPLES_SCHEMA = "aura.procedure_examples.v1"
ARTIFACT_SCHEMA = "aura.observed_procedure.v1"
APPLICATION_SCHEMA = "aura.observed_procedure_application.v1"
INPUTS_SCHEMA = "aura.procedure_inputs.v1"
MAX_SOURCE_BYTES = 56_000
MAX_EXAMPLES_BYTES = 16_000
MAX_ROWS = 32
MAX_DEPTH = 4


def _digest(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def observed_receipt_matches(receipt: Any, source_sha256: str, *, apply: bool) -> bool:
    """Bind the worker's closed result to the actual observation and operation."""
    schema = APPLICATION_SCHEMA if apply else ARTIFACT_SCHEMA
    if (not isinstance(receipt, dict) or receipt.get("schema") != schema
            or receipt.get("source_sha256") != source_sha256):
        return False
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    try:
        return receipt.get("receipt_sha256") == _digest(body)
    except (RecursionError, TypeError, ValueError):
        return False


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("The observed document repeats an object field.")
        result[key] = value
    return result


def _rows(payload: Any) -> tuple[TaskInstance, ...]:
    if not isinstance(payload, list) or not 2 <= len(payload) <= MAX_ROWS:
        raise ValueError("Each partition needs between 2 and 32 distinct examples.")
    rows = []
    for row in payload:
        if not isinstance(row, dict) or row.keys() != {"inputs", "output"}:
            raise ValueError("Each example needs inputs and an output.")
        if not isinstance(row["inputs"], list) or not 1 <= len(row["inputs"]) <= MAX_SEMANTIC_PROGRAM_INPUTS:
            raise ValueError("Each example needs a bounded list of input values.")
        inputs = tuple(normalize_semantic_value(value) for value in row["inputs"])
        rows.append(TaskInstance(inputs, normalize_semantic_value(row["output"])))
    return tuple(rows)


def _partitions(examples: Any) -> tuple[tuple[TaskInstance, ...], tuple[TaskInstance, ...]]:
    if (not isinstance(examples, dict) or examples.keys() != {"schema", "support", "checks"}
            or examples["schema"] != EXAMPLES_SCHEMA):
        raise ValueError("The observed file needs a typed procedure example document.")
    support, checks = _rows(examples["support"]), _rows(examples["checks"])
    signatures = {(tuple(type(value) for value in row.inputs), type(row.output)) for row in (*support, *checks)}
    if len(signatures) != 1:
        raise ValueError("All example inputs and outputs must have the same respective types.")
    if len({row.inputs for row in (*support, *checks)}) != len(support) + len(checks):
        raise ValueError("The support and check inputs must be distinct and disjoint.")
    return support, checks


def _check(program: Program, inputs: tuple[SemanticValue, ...], source_sha: str) -> tuple[SemanticValue, str]:
    compiled = compile_source_independent_program_to_floor(
        program, inputs, provenance_receipt_sha256=source_sha,
    )
    exact = execute_semantic_floor_program(compiled)
    native = normalize_semantic_value(program.run(inputs))
    if native != exact.result:
        raise ValueError("The native procedure and Floor disagree.")
    return exact.result, exact.receipt["receipt_sha256"]


def _check_rows(program: Program, rows: tuple[TaskInstance, ...], source_sha: str) -> list[str]:
    receipts = []
    for index, row in enumerate(rows, start=1):
        actual, receipt = _check(program, row.inputs, source_sha)
        if actual != row.output:
            raise ValueError(
                f"Observed example {index} refutes the frozen procedure. "
                f"It returned {actual!r} where the recorded output was {row.output!r}."
            )
        receipts.append(receipt)
    return receipts


def _acquire(examples: Any, source_sha: str) -> dict[str, Any]:
    support, checks = _partitions(examples)
    fitted = ProcedureInducer(max_depth=MAX_DEPTH).induce(support)
    if fitted.program is None:
        raise ValueError(fitted.refusal)
    program = fitted.program
    # Reproduce both branches independently. A failed check cannot be used
    # to adapt the candidate on this run.
    if program.depth > MAX_SEMANTIC_PROGRAM_STEPS:
        raise ValueError("The fitted procedure exceeds the instruction budget.")
    evidence = _check_rows(program, checks, source_sha)
    fitted_evidence = _check_rows(program, support, source_sha)
    body = {
        "schema": ARTIFACT_SCHEMA,
        "source_sha256": source_sha,
        "examples": examples,
        "program": program.to_dict(),
        "support_receipts": fitted_evidence,
        "check_receipts": evidence,
    }
    return {**body, "receipt_sha256": _digest(body)}


def _restore(artifact: Any) -> tuple[Program, tuple[TaskInstance, ...]]:
    if not isinstance(artifact, dict) or artifact.keys() != {
        "schema", "source_sha256", "examples", "program", "support_receipts", "check_receipts", "receipt_sha256",
    } or artifact["schema"] != ARTIFACT_SCHEMA:
        raise ValueError("The application needs a checked procedure artifact.")
    body = {key: value for key, value in artifact.items() if key != "receipt_sha256"}
    if _digest(body) != artifact["receipt_sha256"]:
        raise ValueError("The procedure receipt does not match its contents.")
    support, checks = _partitions(artifact["examples"])
    spec = artifact["program"]
    if not isinstance(spec, dict) or not isinstance(spec.get("instructions"), list):
        raise ValueError("The artifact has no typed procedure instructions.")
    if len(spec["instructions"]) > MAX_SEMANTIC_PROGRAM_STEPS:
        raise ValueError("The procedure exceeds the instruction budget.")
    instructions = []
    for row in spec["instructions"]:
        if not (isinstance(row, list) and len(row) == 2 and isinstance(row[0], str)
                and isinstance(row[1], list)):
            raise ValueError("The procedure has an invalid instruction.")
        instructions.append(Instruction(row[0], tuple(row[1])))
    program = Program(len(support[0].inputs), tuple(instructions), projection=spec.get("projection"))
    if semantic_program_structural_key(program) is None or program.to_dict() != spec:
        raise ValueError("The procedure does not match its declared computation.")
    # A digest checks integrity. Evaluation checks the actual computation
    # and confirms the receipt's declared coverage under this runtime.
    for rows, key in ((support, "support_receipts"), (checks, "check_receipts")):
        if _check_rows(program, rows, artifact["source_sha256"]) != artifact[key]:
            raise ValueError("The procedure's earlier checks could not be reproduced.")
    return program, (*support, *checks)


def _apply(request: Any, source_sha: str) -> tuple[str, dict[str, Any]]:
    if (not isinstance(request, dict) or request.keys() != {"schema", "artifact", "inputs"}
            or request["schema"] != APPLICATION_SCHEMA or not isinstance(request["inputs"], list)
            or not 1 <= len(request["inputs"]) <= MAX_SEMANTIC_PROGRAM_INPUTS):
        raise ValueError("The source needs a typed application with a procedure and inputs.")
    program, previous = _restore(request["artifact"])
    inputs = tuple(normalize_semantic_value(value) for value in request["inputs"])
    if tuple(map(type, inputs)) != tuple(map(type, previous[0].inputs)):
        raise ValueError("The new inputs do not match the procedure's observed type signature.")
    value, proof_sha = _check(program, inputs, source_sha)
    if type(value) is not type(previous[0].output):
        raise ValueError("The result does not match the procedure's observed output type.")
    body = {"schema": APPLICATION_SCHEMA, "source_sha256": source_sha,
            "procedure_receipt_sha256": request["artifact"]["receipt_sha256"],
            "execution_sha256": proof_sha, "result": semantic_value_to_json(value),
            "input_previously_checked": any(row.inputs == inputs for row in previous)}
    summary = f"The checked procedure computed {json.dumps(body['result'])} on these inputs."
    return summary, {**body, "receipt_sha256": _digest(body)}


def work_observed_procedure(
    text: str, path: str, *, apply: bool, retained_artifact: dict[str, Any] | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Return a typed disposition, a scoped report and any checked artifact."""
    source_sha = canonical_request_hash({"path": path, "text": text})
    try:
        budget = MAX_SOURCE_BYTES if apply else MAX_EXAMPLES_BYTES
        if len(text.encode()) > budget:
            raise ValueError("The observed document exceeds the procedure input budget.")
        request = json.loads(text, object_pairs_hook=_unique_object)
        if retained_artifact is not None:
            if (not apply or not isinstance(request, dict) or request.keys() != {"schema", "inputs"}
                    or request["schema"] != INPUTS_SCHEMA):
                raise ValueError("A retained procedure needs a typed document containing the new inputs.")
            request = {"schema": APPLICATION_SCHEMA, "artifact": retained_artifact, "inputs": request["inputs"]}
        if apply:
            summary, artifact = _apply(request, source_sha)
        else:
            artifact = _acquire(request, source_sha)
            summary = (f"Derived {artifact['program']['expression']}. It reproduced "
                       f"{len(artifact['support_receipts'])} supplied examples and "
                       f"{len(artifact['check_receipts'])} distinct checks.")
        return "checked", summary, artifact
    except (ValueError, TypeError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return "open", (str(exc) or type(exc).__name__)[:240], {"source_sha256": source_sha}
