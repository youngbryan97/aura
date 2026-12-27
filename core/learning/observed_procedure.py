"""Acquire and replay bounded exact procedures from observed examples.

One composition is frozen using support rows alone. Separate check rows
can refute that composition. The resulting artifact records a finite
observation claim and carries no authority to select or dispatch an effect.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from itertools import permutations
from typing import Any, NamedTuple

from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.learning.composed_procedure import ParentCandidate, composition_candidate, replay_parents
from core.learning.labelled_sequences import (
    LabelledApplication,
    LabelValues,
    decode,
    labelled_application,
    read_labelled_inputs,
    result_kind,
)
from core.learning.object_observations import (
    check_object_program,
    object_rows,
    read_object_observations,
    reindex_objects,
    validate_object_examples,
)
from core.learning.passage_procedure import PASSAGE_SCHEMA, passage_inputs, verify_passage
from core.learning.procedure_induction import Instruction, ProcedureInducer, Program, TaskInstance
from core.learning.prose_observations import (
    NamedValues,
    read_named_values,
    read_observations,
    sequence_speech,
    valid_label,
)
from core.learning.semantic_program_floor import (
    compile_source_independent_program_to_floor,
    execute_semantic_floor_program,
    semantic_program_polynomial_key,
    semantic_program_structural_key,
)
from core.learning.semantic_program_ir import (
    MAX_SEMANTIC_PROGRAM_INPUTS,
    MAX_SEMANTIC_PROGRAM_STEPS,
    SemanticValue,
    normalize_semantic_value,
    semantic_value_to_json,
)
from core.learning.taken_together import handed_to, shortest_rule, taken_together
from core.runtime.chat_delivery_journal import canonical_request_hash

EXAMPLES_SCHEMA = "aura.procedure_examples.v1"
NAMED_EXAMPLES_SCHEMA = "aura.named_procedure_examples.v1"
ARTIFACT_SCHEMA = "aura.observed_procedure.v1"
APPLICATION_SCHEMA = "aura.observed_procedure_application.v1"
INPUTS_SCHEMA = "aura.procedure_inputs.v1"
MAX_SOURCE_BYTES = 56_000
MAX_EXAMPLES_BYTES = 16_000
MAX_ROWS = 32
MAX_DEPTH = 4
_MAX_ALIGNMENT_WORK = 100_000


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


def read_procedure_examples(text: str, *, allow_sequences: bool = False) -> tuple[dict[str, Any], dict]:
    """Bind a whole prose source to measured roles before proposing a program."""
    from core.language.quantity_relations import require_point_observations
    from core.learning.measurement_roles import observed_measurements
    from core.learning.tabular_observations import declared_measurement_table, read_measurement_table

    if declared_measurement_table(text):
        fields, outcome, rows, source = read_measurement_table(
            text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=2 * MAX_ROWS,
        )
        return partition_named_rows(fields, outcome, rows), source

    original = text
    spoken = sequence_speech(text) if allow_sequences else None
    if spoken is not None:
        text = spoken.text
    if allow_sequences and "[" in text:
        try:
            fields, outcome, rows, names = read_object_observations(
                text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=2 * MAX_ROWS,
            )
        except ValueError:
            pass
        else:
            return {**partition_named_rows(fields, outcome, rows), "object_names": names}, {
                "object_names": names, **(spoken.evidence() if spoken is not None else {}),
            }
    require_point_observations(text)
    source = spoken.evidence() if spoken is not None else {}
    try:
        fields, outcome, rows = read_observations(
            text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=2 * MAX_ROWS, allow_sequences=allow_sequences,
        )
    except ValueError:
        if "(" in original and ")" in original:
            from core.learning.ordered_observations import ordered_examples

            fields, outcome, rows, evidence = ordered_examples(original, max_rows=2 * MAX_ROWS)
            return partition_named_rows(fields, outcome, rows, notation=evidence.get("notation")), evidence
        if allow_sequences and text.partition("\n")[0].strip().endswith(":"):
            from core.learning.observation_pairs import read_pairs

            pairs = read_pairs(original, asking=False, max_rows=2 * MAX_ROWS)
            recorded = [{"inputs": [semantic_value_to_json(x)], "output": semantic_value_to_json(y)}
                        for x, y in pairs.rows]
            return partition_named_rows((pairs.field,), pairs.outcome, recorded), pairs.evidence()
        if "[" in text or "]" in text:
            # A broken sequence cannot supply separate observed numbers.
            raise
        fields, outcome, rows, source = observed_measurements(text, max_inputs=3, max_rows=2 * MAX_ROWS)
    serialized = []
    for row in rows:
        serialized.append({
            "inputs": [semantic_value_to_json(value) for value in row["inputs"]],
            "output": semantic_value_to_json(row["output"]),
        })
    return partition_named_rows(fields, outcome, serialized), source


def support_size(count: int) -> int:
    """Freeze the boundary before inferring a layout or fitting a program."""
    if not 4 <= count <= 2 * MAX_ROWS:
        raise ValueError("The source needs at least two training and two independent check rows.")
    return min(MAX_ROWS, count - max(2, count // 3))


def partition_named_rows(
    fields: tuple[str, ...], outcome: str, rows: list[dict], *, notation: dict | None = None,
) -> dict[str, Any]:
    """Use the same partition for every grammar feeding the procedure learner."""
    first_check = support_size(len(rows))
    return {"schema": NAMED_EXAMPLES_SCHEMA, "support": rows[:first_check], "checks": rows[first_check:],
            "fields": list(fields), "outcome": outcome, **({"notation": notation} if notation is not None else {})}


def _partitions(examples: Any) -> tuple[tuple[TaskInstance, ...], tuple[TaskInstance, ...]]:
    if not isinstance(examples, dict):
        raise ValueError("The source needs a procedure example document.")
    schema = examples.get("schema")
    if schema == NAMED_EXAMPLES_SCHEMA:
        if examples.keys() - {"notation", "object_names"} != {"schema", "support", "checks", "fields", "outcome"}:
            raise ValueError("The named observations need input and outcome labels.")
        labels, outcome = examples["fields"], examples["outcome"]
        if (not isinstance(labels, list) or not 1 <= len(labels) <= MAX_SEMANTIC_PROGRAM_INPUTS
                or not all(valid_label(label) for label in labels) or labels != sorted(set(labels))
                or not valid_label(outcome) or outcome in labels):
            raise ValueError("The observation names must be distinct and ordered.")
    elif schema == PASSAGE_SCHEMA:
        verify_passage(examples)
    elif schema != EXAMPLES_SCHEMA or examples.keys() != {"schema", "support", "checks"}:
        raise ValueError("The source needs a procedure example document.")
    support, checks = _rows(examples["support"]), _rows(examples["checks"])
    if schema == NAMED_EXAMPLES_SCHEMA and len(support[0].inputs) != len(examples["fields"]):
        raise ValueError("The observation names must account for each input.")
    signatures = {(tuple(type(value) for value in row.inputs), type(row.output)) for row in (*support, *checks)}
    if len(signatures) != 1:
        raise ValueError("All example inputs and outputs must have the same respective types.")
    if len({row.inputs for row in (*support, *checks)}) != len(support) + len(checks):
        raise ValueError("The support and check inputs must be distinct and disjoint.")
    if "notation" in examples:
        from core.learning.learned_layout import restore_layout

        restore_layout(examples)
    if "object_names" in examples:
        if "notation" in examples:
            raise ValueError("The observations must supply one representation of the object lists.")
        validate_object_examples((*support, *checks), examples["object_names"])
    return support, checks


def _check(program: Program, inputs: tuple[SemanticValue, ...], source_sha: str) -> tuple[SemanticValue, str]:
    inputs = handed_to(program, inputs)
    compiled = compile_source_independent_program_to_floor(
        program, inputs, provenance_receipt_sha256=source_sha,
    )
    try:
        exact = execute_semantic_floor_program(compiled)
    except Stuck as exc:
        raise ValueError(f"The procedure {program.describe()} cannot produce a checked value for these inputs.") from exc
    native = normalize_semantic_value(program.run(inputs))
    if native != exact.result:
        raise ValueError("The native procedure and Floor disagree.")
    return exact.result, exact.receipt["receipt_sha256"]


def _check_rows(
    program: Program, rows: tuple[TaskInstance, ...], source_sha: str, names: list[str] | None = None,
) -> list[str]:
    check_object_program(program, rows, names)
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


def _acquire(
    examples: Any, source_sha: str, *, inducer: ProcedureInducer | None = None,
    prior_artifacts: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    support, checks = _partitions(examples)
    names = examples.get("object_names")
    prior = _reusable_program(examples, support, prior_artifacts)
    if prior is None:
        fitting = object_rows(support, names)
        fitted = inducer.induce(fitting) if inducer is not None else shortest_rule(fitting, MAX_DEPTH)
        if fitted.program is None:
            raise ValueError(fitted.refusal)
        program = fitted.program
    else:
        program, _, _ = prior
    # Reproduce both branches independently. A failed check cannot be used
    # to adapt the candidate on this run.
    if program.depth > MAX_SEMANTIC_PROGRAM_STEPS:
        raise ValueError("The fitted procedure exceeds the instruction budget.")
    evidence = _check_rows(program, checks, source_sha, names)
    fitted_evidence = _check_rows(program, support, source_sha, names)
    body = {
        "schema": ARTIFACT_SCHEMA,
        "source_sha256": source_sha,
        "examples": examples,
        "program": program.to_dict(),
        "support_receipts": fitted_evidence,
        "check_receipts": evidence,
    }
    if prior is not None:
        _, kind, relationship = prior
        body[kind] = relationship
    if program.n_inputs != len(support[0].inputs):
        body["together"] = True
    return {**body, "receipt_sha256": _digest(body)}


def _read_retained(artifact: Any) -> tuple[Program, tuple[TaskInstance, ...], tuple[TaskInstance, ...]]:
    """Decode an inert candidate. This does not establish that it passed its checks."""
    if not isinstance(artifact, dict) or artifact.keys() - {"transfer", "composition", "together"} != {
        "schema", "source_sha256", "examples", "program", "support_receipts", "check_receipts", "receipt_sha256",
    } or artifact["schema"] != ARTIFACT_SCHEMA:
        raise ValueError("The application needs a checked procedure artifact.")
    body = {key: value for key, value in artifact.items() if key != "receipt_sha256"}
    if _digest(body) != artifact["receipt_sha256"]:
        raise ValueError("The procedure receipt does not match its contents.")
    support, checks = _partitions(artifact["examples"])
    if "transfer" in artifact:
        _validate_transfer(artifact["transfer"], artifact["examples"])
    if "composition" in artifact:
        from core.learning.composed_procedure import composition_steps

        examples = artifact["examples"]
        if "transfer" in artifact or examples["schema"] != NAMED_EXAMPLES_SCHEMA:
            raise ValueError("Invalid composed procedure references.")
        composition_steps(artifact["composition"], tuple(examples["fields"]), examples["outcome"])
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
    given = support[0].inputs
    if "together" in artifact:
        if artifact["together"] is not True or artifact.keys() & {"transfer", "composition"} or not (given := taken_together(given)):
            raise ValueError("The procedure takes measurements together that cannot be.")
    program = Program(len(given), tuple(instructions), projection=spec.get("projection"))
    if semantic_program_structural_key(program) is None or program.to_dict() != spec:
        raise ValueError("The procedure does not match its declared computation.")
    return program, support, checks


def _restore(artifact: Any) -> tuple[Program, tuple[TaskInstance, ...]]:
    program, support, checks = _read_retained(artifact)
    # A digest checks integrity. Evaluation checks the actual computation
    # and confirms the receipt's declared coverage under this runtime.
    for rows, key in ((support, "support_receipts"), (checks, "check_receipts")):
        if _check_rows(program, rows, artifact["source_sha256"],
                       artifact["examples"].get("object_names")) != artifact[key]:
            raise ValueError("The procedure's earlier checks could not be reproduced.")
    return program, (*support, *checks)


PROCEDURE_COMPARISON_SCHEMA = "aura.observed_procedure_comparison.v1"


def reindex_inputs(program: Program, new_index_for_old: tuple[int, ...]) -> Program:
    """Move input registers through a bijection, leaving intermediate registers intact."""
    if (any(type(index) is not int for index in new_index_for_old)
            or sorted(new_index_for_old) != list(range(program.n_inputs))):
        raise ValueError("Each original input needs one distinct destination.")

    def move(slot: int) -> int:
        return new_index_for_old[slot] if slot < program.n_inputs else slot

    return Program(
        program.n_inputs,
        tuple(Instruction(step.op, tuple(map(move, step.args))) for step in program.instructions),
        projection=move(program.projection) if program.projection is not None else None,
    )


class _RoleAlignment(NamedTuple):
    right_for_left: tuple[int, ...]
    by_structure: bool
    by_polynomial: bool
    unique: bool


def compatible_input_orders(
    left_names: tuple[str, ...], right_names: tuple[str, ...],
) -> Iterator[tuple[int, ...]]:
    """Only unnamed correspondences are free. A shared field keeps its role."""
    if len(left_names) != len(right_names):
        raise ValueError("Input correspondence needs equally many fields.")
    fixed = {i: right_names.index(name) for i, name in enumerate(left_names) if name in right_names}
    free = [i for i in range(len(right_names)) if i not in fixed.values()]
    for order in permutations(free):
        remaining = iter(order)
        yield tuple(fixed[i] if i in fixed else next(remaining) for i in range(len(left_names)))


def _validate_transfer(transfer: Any, examples: dict[str, Any]) -> None:
    """A retained child replays on its own. Origin claims need the parent at acquisition."""
    if (not isinstance(transfer, dict) or transfer.keys() != {"parent", "mapping"}
            or not isinstance(transfer["parent"], str) or len(transfer["parent"]) != 64
            or any(c not in "0123456789abcdef" for c in transfer["parent"])
            or examples.get("schema") != NAMED_EXAMPLES_SCHEMA):
        raise ValueError("Invalid procedure transfer reference.")
    mapping = transfer["mapping"]
    if mapping is not None and (
        not isinstance(mapping, dict) or not all(valid_label(name) for name in mapping)
        or not all(valid_label(name) for name in mapping.values())
        or sorted(mapping.values()) != examples["fields"]
    ):
        raise ValueError("Invalid transferred input correspondence.")


def _transfer_candidate(
    names: tuple[str, ...], outcome: str | None, support: tuple[TaskInstance, ...],
    prior_artifacts: tuple[ParentCandidate, ...],
) -> tuple[Program, dict[str, Any]] | None:
    """Propose one computation from support alone. Only replayed parents may establish a transfer."""
    if not prior_artifacts or not names or not outcome:
        return None
    signature = tuple(map(type, support[0].inputs))
    found = None
    work = 0
    for parent in prior_artifacts:
        old, previous = parent.program, parent.fields
        if (len(names) != len(previous) or old.n_inputs != len(previous) or parent.outcome_type is not type(support[0].output)
                or parent.outcome == outcome):
            continue
        for order in compatible_input_orders(previous, names):
            work += len(names) + (1 + old.depth) * len(support)
            if work > _MAX_ALIGNMENT_WORK:
                return None
            if any(parent.types[name] is not signature[i] for name, i in zip(previous, order, strict=True)):
                continue
            program = reindex_inputs(old, order)
            if any(program.run(row.inputs) != row.output for row in support):
                continue
            key = semantic_program_structural_key(program)
            if key is None:
                continue
            if found is None:
                mapping = {name: names[i] for name, i in zip(previous, order, strict=True)}
                found = program, {"parent": parent.receipt, "mapping": mapping}
            elif semantic_program_structural_key(found[0]) != key:
                # Competing computations have no priority over a fresh induction.
                return None
            elif parent.receipt == found[1]["parent"]:
                # A symmetric computation need not identify a unique naming.
                found[1]["mapping"] = None
    return found


def _reusable_program(
    examples: dict[str, Any], support: tuple[TaskInstance, ...], priors: tuple[dict[str, Any], ...],
) -> tuple[Program, str, dict[str, Any]] | None:
    if examples["schema"] == PASSAGE_SCHEMA:
        # Anonymous column numbers provide no shared semantic role across procedures.
        return None
    fields = tuple(examples.get("fields", ()))
    outcome = examples.get("outcome")
    parents = replay_parents(priors)
    names = examples.get("object_names")
    observed = object_rows(support, names)
    # Prefer a connection whose roles are explicitly shared across the
    # observations. Transfer through renamed roles remains a separate search.
    for search, kind in ((composition_candidate, "composition"), (_transfer_candidate, "transfer")):
        if candidate := search(fields, outcome, observed, parents):
            program, relationship = candidate
            try:
                check_object_program(program, support, names)
            except ValueError:
                continue
            return program, kind, relationship
    return None


def _identify_roles(
    first: Program, second: Program, left_names: tuple[str, ...], right_names: tuple[str, ...],
    left_types: tuple[type, ...], right_types: tuple[type, ...], result_type: type,
) -> _RoleAlignment:
    """Prove equivalence under a type-preserving renaming of the input slots."""
    structure = semantic_program_structural_key(first)
    first_poly = semantic_program_polynomial_key(first) if all(kind is int for kind in (*left_types, result_type)) else None
    second_poly = semantic_program_polynomial_key(second) if first_poly is not None else None
    have_polynomial = (first_poly is not None and second_poly is not None
                       and len(first_poly[1]) == len(second_poly[1]))
    terms = dict(first_poly[1]) if have_polynomial else {}
    work = 0
    found = None
    for order in compatible_input_orders(left_names, right_names):
        if any(left_types[index] is not right_types[other] for index, other in enumerate(order)):
            continue
        work += 1 + len(second.instructions) + len(terms) * len(order)
        if work > _MAX_ALIGNMENT_WORK:
            raise ValueError("The input correspondence could not be resolved within the comparison budget.")
        moved = reindex_inputs(second, tuple(sorted(range(len(order)), key=order.__getitem__)))
        by_structure = structure == semantic_program_structural_key(moved)
        by_polynomial = (not by_structure and have_polynomial and terms == {
            tuple(powers[other] for other in order): coefficient for powers, coefficient in second_poly[1]
        })
        if by_structure or by_polynomial:
            if found is not None:
                return found._replace(unique=False)
            found = _RoleAlignment(order, by_structure, by_polynomial, True)
    if found is None:
        raise ValueError("No type-preserving input correspondence could be proved for the named procedures.")
    return found


def compare_checked_procedures(left: Any, right: Any) -> tuple[str, str, dict[str, Any]]:
    """Replay both learned procedures and cross-check their observed domains."""
    try:
        if any(len(json.dumps(artifact, allow_nan=False).encode()) > MAX_SOURCE_BYTES for artifact in (left, right)):
            raise ValueError("A retained procedure exceeds the comparison input budget.")
        first, first_rows = _restore(left)
        second, second_rows = _restore(right)
        first_objects = left["examples"].get("object_names")
        second_objects = right["examples"].get("object_names")
        if (first_objects is None) != (second_objects is None):
            raise ValueError("One procedure was observed on named objects and the other on numeric measurements.")
        comparison_objects = list(dict.fromkeys((first_objects or []) + (second_objects or [])))
        first_signature = tuple(map(type, first_rows[0].inputs)), type(first_rows[0].output)
        second_signature = tuple(map(type, second_rows[0].inputs)), type(second_rows[0].output)
        left_names = tuple(left["examples"].get("fields", ()))
        right_names = tuple(right["examples"].get("fields", ()))
        renamed = bool(left_names and right_names and left_names != right_names)
        if (len(first_signature[0]) != len(second_signature[0]) or first_signature[1] is not second_signature[1]
                or (not renamed and first_signature != second_signature)):
            raise ValueError("The procedures have different observed input or output types.")
        input_digests = [canonical_request_hash(artifact) for artifact in (left, right)]
        source = canonical_request_hash({"procedures": input_digests})
        alignment = None
        right_for_left = tuple(range(len(second_signature[0])))
        if renamed:
            if first.n_inputs != len(left_names) or second.n_inputs != len(right_names):
                raise ValueError("A rule over measurements taken together is compared only under the same names.")
            alignment = _identify_roles(
                first, second, left_names, right_names, first_signature[0], second_signature[0], first_signature[1],
            )
            right_for_left = alignment.right_for_left
            same_structure, same_polynomial = alignment.by_structure, alignment.by_polynomial
        else:
            same_structure = semantic_program_structural_key(first) == semantic_program_structural_key(second)
            same_polynomial = False
            if not same_structure and all(kind is int for kind in (*first_signature[0], first_signature[1])):
                polynomial = semantic_program_polynomial_key(first)
                same_polynomial = polynomial is not None and polynomial == semantic_program_polynomial_key(second)
        left_for_right = tuple(sorted(range(len(right_for_left)), key=right_for_left.__getitem__))
        common = {name: index for index, name in enumerate(comparison_objects)}
        observed = [reindex_objects(row.inputs, first_objects, common) if first_objects else row.inputs
                    for row in first_rows]
        for row in second_rows:
            values = reindex_objects(row.inputs, second_objects, common) if second_objects else row.inputs
            observed.append(tuple(values[index] for index in right_for_left))

        checked = []
        counterexample = None
        for inputs in dict.fromkeys(observed):
            a, proof_a = _check(first, inputs, source)
            b, proof_b = _check(second, tuple(inputs[index] for index in left_for_right), source)
            if type(a) is not first_signature[1] or type(b) is not first_signature[1]:
                raise ValueError("An observed input produced a different output type.")
            checked.append([proof_a, proof_b])
            if a != b and counterexample is None:
                left_witness, right_witness = object_rows(
                    (TaskInstance(inputs, a), TaskInstance(inputs, b)), comparison_objects or None,
                )
                def displayed(value: Any) -> Any:
                    return list(value) if isinstance(value, tuple) else value

                counterexample = {"inputs": list(map(displayed, left_witness.inputs)),
                                  "left": displayed(left_witness.output), "right": displayed(right_witness.output)}
        if (same_structure or same_polynomial) and counterexample is not None:
            raise ValueError("The structural correspondence failed the cross-check.")
        if counterexample is not None:
            summary = (f"The procedures differ on {json.dumps(counterexample['inputs'])}: "
                       f"the first produced {json.dumps(counterexample['left'])} and "
                       f"the second produced {json.dumps(counterexample['right'])}.")
        elif same_structure:
            summary = f"The procedures have the same canonical computation structure and agree on {len(checked)} distinct observed inputs."
        elif same_polynomial:
            summary = f"The integer procedures have the same exact polynomial and agree on {len(checked)} distinct observed inputs."
        else:
            summary = f"The procedures agree on {len(checked)} distinct observed inputs. Their structures differ, so general equivalence remains open."
        shared_source = left["source_sha256"] == right["source_sha256"]
        if shared_source:
            summary += " Both derivations used the same source observation."
        body = {"schema": PROCEDURE_COMPARISON_SCHEMA, "status": "proved", "inputs": input_digests,
                "shared_source": shared_source,
                "same_structure": same_structure, "same_integer_polynomial": same_polynomial,
                "checked_inputs": len(checked), "cross_checks": checked,
                "counterexample": counterexample}
        if alignment is not None:
            body["role_alignment_unique"] = alignment.unique
            if alignment.unique:
                body["role_alignment"] = {
                    name: right_names[index] for name, index in zip(left_names, right_for_left, strict=True)
                }
                paired = ", ".join(f"{name} with {other}" for name, other in body["role_alignment"].items())
                summary += f" The proved input correspondence pairs {paired}."
            else:
                summary += " More than one input correspondence satisfies the proof."
        return "checked", summary, {**body, "receipt_sha256": canonical_request_hash(body)}
    except (ValueError, TypeError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return "open", (str(exc) or type(exc).__name__)[:240], {"status": "unresolved"}


def check_labelled_program(
    program: Program, request: LabelledApplication, output_type: type, source_sha: str,
) -> tuple[str, str | int | tuple[str, ...], list[str]]:
    """Check a name-preserving computation with the same Floor used for numbers."""
    kind = result_kind(program, request.arguments)
    native = program.run(request.arguments)
    receipts = []
    # Re-number in reverse as a second execution check. The type argument
    # above covers arbitrary permutations, including ones we never test.
    for alphabet in dict.fromkeys((request.alphabet, request.alphabet[::-1])):
        value, proof = _check(program, request.number(alphabet), source_sha)
        if type(value) is not output_type or decode(kind, alphabet, value) != native:
            raise ValueError("Renaming the objects changed the result.")
        receipts.append(proof)
    return kind, native, receipts


def _apply_labels(request: LabelledApplication, source_sha: str) -> tuple[str, dict[str, Any]]:
    program, previous = _restore(request.artifact)
    if tuple(map(type, request.arguments)) != tuple(map(type, previous[0].inputs)):
        raise ValueError("The supplied object lists do not match the retained fields.")
    kind, native, receipts = check_labelled_program(program, request, type(previous[0].output), source_sha)
    names = request.artifact["examples"].get("object_names")
    body = {"schema": APPLICATION_SCHEMA, "source_sha256": source_sha,
            "procedure_receipt_sha256": request.artifact["receipt_sha256"],
            "execution_sha256": receipts[0], "renaming_checks": receipts, "result_kind": kind,
            "result": list(native) if isinstance(native, tuple) else native,
            "input_previously_checked": names is not None and any(
                row.inputs == request.arguments for row in object_rows(previous, names)
            )}
    return f"The procedure on named objects computed {json.dumps(body['result'])}.", {
        **body, "receipt_sha256": _digest(body),
    }


def _apply(request: Any, source_sha: str) -> tuple[str, dict[str, Any]]:
    if isinstance(request, LabelledApplication):
        return _apply_labels(request, source_sha)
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
            "input_previously_checked": ("object_names" not in request["artifact"]["examples"]
                                         and any(row.inputs == inputs for row in previous))}
    summary = f"The checked procedure computed {json.dumps(body['result'])} on these inputs."
    return summary, {**body, "receipt_sha256": _digest(body)}


def read_application_inputs(text: str, *, examples: dict | None = None) -> NamedValues | LabelValues:
    """Read only explicit roles and values in the current application."""
    if text.lstrip().startswith("(") and examples is not None and "notation" in examples:
        from core.learning.learned_layout import bind_record

        _partitions(examples)
        return bind_record(text, examples)
    try:
        spoken = sequence_speech(text)
        return read_named_values(spoken.text if spoken else text, allow_sequences=True)
    except ValueError:
        if "[" not in text:
            raise
        return read_labelled_inputs(text)


def matches_application_inputs(artifact: dict[str, Any], values: NamedValues | LabelValues) -> bool:
    """The recorded input roles and types must cover the entire request."""
    examples = artifact.get("examples")
    if not isinstance(examples, dict) or examples.get("schema") != NAMED_EXAMPLES_SCHEMA:
        return False
    fields = examples.get("fields")
    if not isinstance(fields, list) or not all(isinstance(name, str) for name in fields):
        return False
    if values.keys() != set(fields):
        return False
    try:
        support, _ = _partitions(examples)
    except (TypeError, ValueError, KeyError):
        return False
    return all(type(values[name]) is type(given)
               for name, given in zip(examples["fields"], support[0].inputs, strict=True))


def _read_source(text: str, *, apply: bool, retained_artifact: dict[str, Any] | None) -> Any:
    if apply and isinstance(retained_artifact, dict):
        saved = retained_artifact.get("examples")
        if isinstance(saved, dict) and saved.get("schema") == PASSAGE_SCHEMA:
            # A positional JSON vector would skip all the fixed conditions.
            inputs = passage_inputs(text, saved)
            return {"schema": APPLICATION_SCHEMA, "artifact": retained_artifact, "inputs": list(inputs)}
    try:
        request = json.loads(text, object_pairs_hook=_unique_object)
    except json.JSONDecodeError:
        # Malformed structured input never changes meaning by falling back
        # to another representation.
        if text.lstrip().startswith(("{", "[")):
            raise
        if not apply:
            request, _ = read_procedure_examples(text, allow_sequences=True)
        elif isinstance(retained_artifact, dict):
            examples = retained_artifact.get("examples")
            if not isinstance(examples, dict) or examples.get("schema") != NAMED_EXAMPLES_SCHEMA:
                raise ValueError("A procedure needs retained input names to accept a prose application.") from None
            support, _ = _partitions(examples)
            fields = examples["fields"]
            values = read_application_inputs(text, examples=examples)
            if values.keys() != set(fields):
                missing = [
                    f"“{name}” ({'integer list' if type(value) is tuple else 'whole number'})"
                    for name, value in zip(fields, support[0].inputs, strict=True) if name not in values
                ]
                extra = sorted(values.keys() - set(fields))
                detail = "The new statement must account for each retained input name."
                if missing:
                    detail += " Supply " + ", ".join(missing) + "."
                if extra:
                    detail += " Unrecognized " + ("input " if len(extra) == 1 else "inputs ")
                    detail += ", ".join(f"“{name}”" for name in extra) + "."
                raise ValueError(detail) from None
            if labelled := labelled_application(retained_artifact, values, fields):
                return labelled
            request = {"schema": INPUTS_SCHEMA, "inputs": [semantic_value_to_json(values[name]) for name in fields]}
        else:
            raise
    if retained_artifact is None:
        return request
    if (not apply or not isinstance(request, dict) or request.keys() != {"schema", "inputs"}
            or request["schema"] != INPUTS_SCHEMA):
        raise ValueError("A retained procedure needs a document containing the new inputs.")
    return {"schema": APPLICATION_SCHEMA, "artifact": retained_artifact, "inputs": request["inputs"]}


def verifies_observed_procedure_source(
    text: str, path: str, receipt: Any, *, apply: bool, retained_artifact: dict[str, Any] | None,
    prior_artifacts: tuple[dict[str, Any], ...] = (),
) -> bool:
    """Verify the source mapping and exact computation without fitting again."""
    source_sha = canonical_request_hash({"path": path, "text": text})
    try:
        if (len(text.encode()) > (MAX_SOURCE_BYTES if apply else MAX_EXAMPLES_BYTES)
                or not observed_receipt_matches(receipt, source_sha, apply=apply)):
            return False
        request = _read_source(text, apply=apply, retained_artifact=retained_artifact)
        if apply:
            _, checked = _apply(request, source_sha)
            return _digest(checked) == _digest(receipt)
        if _digest(receipt.get("examples")) != _digest(request):
            return False
        program, _ = _restore(receipt)
        support, _ = _partitions(request)
        prior = _reusable_program(request, support, prior_artifacts)
        if prior is None:
            # Matching every row does not establish how the candidate was
            # selected. Reproduce the fitting choice without the checks.
            if "transfer" in receipt or "composition" in receipt:
                return False
            fitting = object_rows(support, request.get("object_names"))
            return shortest_rule(fitting, MAX_DEPTH).program == program
        verified, kind, relationship = prior
        return program == verified and receipt.get(kind) == relationship
    except (ValueError, TypeError, KeyError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck):
        return False


def work_observed_procedure(
    text: str, path: str, *, apply: bool, retained_artifact: dict[str, Any] | None = None,
    prior_artifacts: tuple[dict[str, Any], ...] = (),
) -> tuple[str, str, dict[str, Any]]:
    """Return a typed disposition, a scoped report and any checked artifact."""
    source_sha = canonical_request_hash({"path": path, "text": text})
    try:
        budget = MAX_SOURCE_BYTES if apply else MAX_EXAMPLES_BYTES
        if len(text.encode()) > budget:
            raise ValueError("The observed document exceeds the procedure input budget.")
        request = _read_source(text, apply=apply, retained_artifact=retained_artifact)
        if apply:
            summary, artifact = _apply(request, source_sha)
        else:
            artifact = _acquire(request, source_sha, prior_artifacts=prior_artifacts)
            summary = (f"Derived {artifact['program']['expression']}. It reproduced "
                       f"{len(artifact['support_receipts'])} supplied examples and "
                       f"{len(artifact['check_receipts'])} distinct checks.")
        return "checked", summary, artifact
    except (ValueError, TypeError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return "open", (str(exc) or type(exc).__name__)[:240], {"source_sha256": source_sha}
