"""Reuse two checked procedures through a shared measured role."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core.learning.procedure_induction import Instruction, Program, TaskInstance
from core.learning.semantic_program_floor import semantic_program_structural_key
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_STEPS


MAX_PARENTS = 4


@dataclass(frozen=True, slots=True)
class _Roles:
    fields: tuple[str, ...]
    types: dict[str, type]
    outcome: str
    outcome_type: type

    def connects(self, later: _Roles, target: _Roles) -> bool:
        link = self.outcome
        return (
            link not in target.fields and link != target.outcome
            and later.outcome == target.outcome and later.outcome_type is target.outcome_type
            and later.types.get(link) is self.outcome_type
            and set(target.fields) == set(self.fields).union(set(later.fields) - {link})
            and all(target.types.get(k) is v for k, v in self.types.items())
            and all(target.types.get(k) is v for k, v in later.types.items() if k != link)
        )


@dataclass(frozen=True, slots=True)
class CheckedParent(_Roles):
    receipt: str
    program: Program


def _roles(examples: dict[str, Any], row: TaskInstance) -> _Roles:
    fields = tuple(examples["fields"])
    return _Roles(fields, dict(zip(fields, map(type, row.inputs), strict=True)),
                  examples["outcome"], type(row.output))


def candidate_records(source: str, records: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    """Find whole connections before spending the bounded parent replay budget."""
    from core.learning.observed_procedure import MAX_EXAMPLES_BYTES, _partitions, _read_source

    if len(records) <= MAX_PARENTS:
        return records
    if len(source.encode()) > MAX_EXAMPLES_BYTES:
        return ()
    try:
        query = _read_source(source, apply=False, retained_artifact=None)
        target = _roles(query, _partitions(query)[0][0])
    except (KeyError, TypeError, ValueError, RecursionError):
        return ()
    available = {}
    for index, record in enumerate(records):
        try:
            examples = record["examples"]
            available[index] = _roles(examples, _partitions(examples)[0][0])
        except (KeyError, TypeError, ValueError, RecursionError):
            continue
    needed = set()
    for j, late in available.items():
        if late.outcome != target.outcome:
            continue
        for i, early in available.items():
            if i != j and early.connects(late, target):
                needed.update((i, j))
                if len(needed) > MAX_PARENTS:
                    # Truncating a competing pair could create false uniqueness.
                    return ()
    pool = [records[i] for i in sorted(needed)]
    related = []
    for i, record in available.items():
        if (i not in needed and record.outcome != target.outcome
                and record.outcome_type is target.outcome_type
                and len(record.fields) == len(target.fields)
                and Counter(record.types.values()) == Counter(target.types.values())
                and all(record.types[k] is target.types[k] for k in record.types.keys() & target.types.keys())):
            related.append(records[i])
    # Do not hide a rival calculation merely because it was learned earlier.
    return tuple(pool if len(pool) + len(related) > MAX_PARENTS else pool + related)


def replay_parents(prior: tuple[dict[str, Any], ...]) -> tuple[CheckedParent, ...]:
    """Both searches share one replay per parent within this verification pass."""
    from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
    from core.learning.observed_procedure import _restore

    if len(prior) > MAX_PARENTS:
        return ()
    checked = []
    for artifact in prior:
        try:
            program, examples = _restore(artifact)
            roles = _roles(artifact["examples"], examples[0])
        except (ValueError, TypeError, KeyError, IndexError, RecursionError, FloorResourceLimit, OutOfFuel, Stuck):
            continue
        checked.append(CheckedParent(roles.fields, roles.types, roles.outcome, roles.outcome_type,
                                     artifact["receipt_sha256"], program))
    return tuple(checked)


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
    prior: tuple[CheckedParent, ...],
) -> tuple[Program, dict[str, Any]] | None:
    """Try exact role connections. Only training outcomes may select a candidate."""
    if not fields or not outcome or len(prior) < 2:
        return None
    target = _Roles(fields, dict(zip(fields, map(type, support[0].inputs), strict=True)),
                    outcome, type(support[0].output))
    found = None
    found_key = None
    for earlier in prior:
        link = earlier.outcome
        for later in prior:
            if (not earlier.program.instructions or not later.program.instructions
                    or earlier.receipt == later.receipt or not earlier.connects(later, target)
                    or earlier.program.depth + later.program.depth > MAX_SEMANTIC_PROGRAM_STEPS):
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
