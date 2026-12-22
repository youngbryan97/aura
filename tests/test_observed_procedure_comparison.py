"""Cross-check two separately retained exact computations."""

import hashlib

from core.learning.observed_procedure import (
    ARTIFACT_SCHEMA,
    EXAMPLES_SCHEMA,
    _check_rows,
    _digest,
    _partitions,
    compare_checked_procedures,
)
from core.learning.procedure_induction import Instruction, Program


def _artifact(program, source, inputs):
    rows = [{"inputs": list(values), "output": program.run(values)} for values in inputs]
    examples = {"schema": EXAMPLES_SCHEMA, "support": rows[:2], "checks": rows[2:]}
    support, checks = _partitions(examples)
    source_digest = hashlib.sha256(source.encode()).hexdigest()
    body = {"schema": ARTIFACT_SCHEMA, "source_sha256": source_digest, "examples": examples,
            "program": program.to_dict(), "support_receipts": _check_rows(program, support, source_digest),
            "check_receipts": _check_rows(program, checks, source_digest)}
    return {**body, "receipt_sha256": _digest(body)}


def test_polynomial_equivalence_is_stronger_than_agreement_on_observations():
    a = Program(3, (Instruction("add", (0, 1)), Instruction("add", (3, 2))))
    b = Program(3, (Instruction("add", (1, 2)), Instruction("add", (0, 3))))
    left = _artifact(a, "first", [(0, 4, 1), (5, 2, 7), (2, 1, 9), (3, 4, 5)])
    right = _artifact(b, "second", [(2, 9, 10), (1, 2, 3), (-2, 1, 7), (-1, 0, 5)])
    status, summary, evidence = compare_checked_procedures(left, right)
    assert status == "checked" and "same exact polynomial" in summary
    assert not evidence["same_structure"] and evidence["same_integer_polynomial"]
    assert evidence["checked_inputs"] == 8 and evidence["counterexample"] is None
    assert not evidence["shared_source"]

    # Recompute the digest after changing a recorded result. The earlier
    # observations still have to reproduce against the actual program.
    right["examples"]["checks"][0]["output"] += 1
    right["receipt_sha256"] = _digest({k: v for k, v in right.items() if k != "receipt_sha256"})
    assert compare_checked_procedures(left, right)[0] == "open"


def test_comparing_one_observation_twice_reports_the_shared_source():
    program = Program(2, (Instruction("mul", (0, 1)),))
    observed = _artifact(program, "source", [(1, 2), (3, 4), (5, 6), (7, 8)])
    status, summary, evidence = compare_checked_procedures(observed, observed)
    assert status == "checked" and evidence["same_structure"]
    assert evidence["shared_source"] and "same source observation" in summary
    assert evidence["checked_inputs"] == 4
