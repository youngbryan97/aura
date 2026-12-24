"""Reuse two checked procedures through a shared measured role."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.learning.procedure_induction import Instruction, Program, TaskInstance
from core.learning.semantic_program_floor import semantic_program_structural_key
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_STEPS


@dataclass(frozen=True, slots=True)
class _CheckedProcedure:
    fields: tuple[str, ...]
    types: dict[str, type]
    outcome: str
    outcome_type: type
    receipt: str
    program: Program


def _embed(program: Program, registers: list[int], inputs: int, steps: list[Instruction]) -> int:
    """Insert a checked program into a larger register file."""
    for instruction in program.instructions:
        args = tuple(registers[index] for index in instruction.args)
        registers.append(inputs + len(steps))
        steps.append(Instruction(instruction.op, args))
    return registers[program.result_register]


def _compose_checked(
    inner: Program, outer: Program, fields: tuple[str, ...], early: tuple[str, ...],
    late: tuple[str, ...], link: str,
) -> Program:
    steps: list[Instruction] = []
    intermediate = _embed(inner, [fields.index(key) for key in early], len(fields), steps)
    registers = [intermediate if key == link else fields.index(key) for key in late]
    _embed(outer, registers, len(fields), steps)
    return Program(len(fields), tuple(steps))


def composition_candidate(
    fields: tuple[str, ...], outcome: str | None, support: tuple[TaskInstance, ...],
    prior: tuple[dict[str, Any], ...],
) -> tuple[Program, dict[str, Any]] | None:
    """Try exact role connections. Only training outcomes may select a candidate."""
    from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
    from core.learning.observed_procedure import _restore

    if not fields or not outcome or len(prior) < 2:
        return None
    target_signature = dict(zip(fields, map(type, support[0].inputs), strict=True))
    candidates = []
    for artifact in prior[:4]:
        try:
            program, examples = _restore(artifact)
        except (ValueError, TypeError, KeyError, IndexError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck):
            continue
        specification = artifact["examples"]
        if not program.instructions or "fields" not in specification:
            continue
        names = tuple(specification["fields"])
        types = dict(zip(names, map(type, examples[0].inputs), strict=True))
        candidates.append(_CheckedProcedure(
            names, types, specification["outcome"], type(examples[0].output),
            artifact["receipt_sha256"], program,
        ))

    found = None
    found_key = None
    for earlier in candidates:
        link = earlier.outcome
        if link in fields or link == outcome or not set(earlier.fields) <= target_signature.keys():
            continue
        if any(earlier.types[key] is not target_signature[key] for key in earlier.fields):
            continue
        for later in candidates:
            if (later.outcome != outcome or later.outcome_type is not type(support[0].output)
                    or earlier.receipt == later.receipt or later.types.get(link) is not earlier.outcome_type
                    or earlier.program.depth + later.program.depth > MAX_SEMANTIC_PROGRAM_STEPS):
                continue
            independent = set(later.fields) - {link}
            if set(fields) != set(earlier.fields).union(independent):
                continue
            if any(later.types[key] is not target_signature[key] for key in independent):
                continue
            program = _compose_checked(earlier.program, later.program, fields, earlier.fields, later.fields, link)
            key = semantic_program_structural_key(program)
            if key is None or any(program.run(row.inputs) != row.output for row in support):
                continue
            if found_key is not None and found_key != key:
                # Role labels and supplied results underdetermine the connection.
                return None
            if found is None:
                found_key = key
                found = program, {
                    "upstream": earlier.receipt, "downstream": later.receipt, "intermediate": link,
                }
    return found
