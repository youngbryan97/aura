"""Connect checked procedures through named and typed measured roles."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import count
from typing import Any

from core.learning.procedure_induction import Instruction, Program, TaskInstance
from core.learning.semantic_program_floor import semantic_program_structural_key
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_STEPS


MAX_PARENTS = 4
_MAX_BINDING_VISITS = 2048


@dataclass(frozen=True, slots=True)
class _Roles:
    fields: tuple[str, ...]
    types: dict[str, type]
    outcome: str
    outcome_type: type


@dataclass(frozen=True, slots=True)
class ParentCandidate(_Roles):
    receipt: str
    program: Program


@dataclass(frozen=True, slots=True)
class CheckedParent(ParentCandidate):
    """A program whose support and check receipts were reproduced on the Floor."""


def _roles(examples: dict[str, Any], row: TaskInstance) -> _Roles:
    fields = tuple(examples["fields"])
    return _Roles(fields, dict(zip(fields, map(type, row.inputs), strict=True)),
                  examples["outcome"], type(row.output))


class _ConnectionLimit(Exception):
    pass


def _topological(available: Mapping[int, _Roles], selected: dict[str, int], target: _Roles) -> tuple[int, ...]:
    """Confirm that every intermediate has a producer before it is used."""
    present = set(target.fields)
    pending = sorted(selected.values(), key=lambda i: (available[i].outcome, i))
    ordered = []
    while pending:
        runnable = next((i for i in pending if present.issuperset(available[i].fields)), None)
        if runnable is None:
            return ()
        pending.remove(runnable)
        ordered.append(runnable)
        present.add(available[runnable].outcome)
    return tuple(ordered)


def _connections(available: Mapping[int, _Roles], target: _Roles) -> tuple[tuple[int, ...], ...] | None:
    """Find acyclic combinations covering the supplied roles, or report an incomplete search."""
    writers: dict[tuple[str, type], list[int]] = {}
    for i, provider in available.items():
        writers.setdefault((provider.outcome, provider.outcome_type), []).append(i)
    visits = 0
    found: set[tuple[int, ...]] = set()

    def visit(
        remaining: tuple[tuple[str, type], ...], selected: dict[str, int], used: frozenset[str],
    ) -> None:
        nonlocal visits
        visits += 1
        if visits > _MAX_BINDING_VISITS:
            raise _ConnectionLimit
        if not remaining:
            if len(selected) >= 2 and used == set(target.fields):
                if order := _topological(available, selected, target):
                    found.add(order)
            return
        (role, kind), *rest = remaining
        if role in target.types:
            if target.types[role] is kind:
                visit(tuple(rest), selected, used | {role})
            return
        if role in selected:
            if available[selected[role]].outcome_type is kind:
                visit(tuple(rest), selected, used)
            return
        if len(selected) >= MAX_PARENTS:
            return
        for i in writers.get((role, kind), ()):
            visit((*tuple(available[i].types.items()), *rest), {**selected, role: i}, used)

    try:
        visit(((target.outcome, target.outcome_type),), {}, frozenset())
    except _ConnectionLimit:
        return None
    return tuple(sorted(found, key=lambda order: (len(order), order)))


def _shortest_way_to_each(
    connections: tuple[tuple[int, ...], ...], records: tuple[dict[str, Any], ...], target: _Roles,
) -> tuple[tuple[int, ...], ...]:
    """One connection for each calculation, the shortest of those that make it.

    A kept composition names the receipts of the parts it was joined from. A
    way through it and a way through those parts are therefore one calculation
    and no rivals. Nothing else counts as the same: two procedures learned
    apart stay two, even where their programs agree.
    """
    kept = {record.get("receipt_sha256"): record for record in records}
    numbers = count()
    computed: dict[tuple[Any, tuple[int, ...]], int] = {}

    def follow(receipts: Any, known: dict[str, int]) -> dict[str, int]:
        for receipt in receipts:
            record, examples = kept[receipt], kept[receipt]["examples"]
            fields, outcome = tuple(examples["fields"]), examples["outcome"]
            given = receipt, tuple(known[role] for role in fields)
            if given not in computed:
                try:
                    parts = composition_steps(record["composition"], fields, outcome)
                    computed[given] = follow([part for _, part in parts], dict(zip(fields, given[1], strict=True)))[outcome]
                except (KeyError, ValueError, RecursionError):
                    # It was not joined from kept parts, or not all of them are here.
                    computed[given] = next(numbers)
            known[outcome] = computed[given]
        return known

    ways: dict[int, tuple[int, ...]] = {}
    for path in connections:
        start = {role: -1 - at for at, role in enumerate(target.fields)}
        ways.setdefault(follow([records[i].get("receipt_sha256") for i in path], start)[target.outcome], path)
    return tuple(ways.values())


def _shortlist_transfer(
    target: _Roles, support: tuple[TaskInstance, ...], records: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Reject incompatible records before replay. Return only a reference to the original record.

    The native computation can eliminate candidates but cannot supply a proof.
    replay_parents must still reproduce the selected record's original receipts,
    then the ordinary transfer search has to rediscover and check the mapping.
    """
    from core.learning.observed_procedure import _read_retained, _transfer_candidate

    candidates = []
    try:
        for record in records:
            program, prior, _ = _read_retained(record)
            roles = _roles(record["examples"], prior[0])
            candidates.append(ParentCandidate(roles.fields, roles.types, roles.outcome, roles.outcome_type,
                                              record["receipt_sha256"], program))
        choice = _transfer_candidate(target.fields, target.outcome, support, tuple(candidates))
    except (KeyError, TypeError, ValueError, IndexError, RecursionError):
        return ()
    if choice is None:
        return ()
    return (next(record for record in records if record["receipt_sha256"] == choice[1]["parent"]),)


def candidate_records(source: str, records: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
    """Find whole connections before spending the bounded parent replay budget."""
    from core.learning.object_observations import object_rows
    from core.learning.observed_procedure import MAX_EXAMPLES_BYTES, _partitions, _read_source

    if len(records) <= MAX_PARENTS:
        return records
    if len(source.encode()) > MAX_EXAMPLES_BYTES:
        return ()
    try:
        query = _read_source(source, apply=False, retained_artifact=None)
        support, _ = _partitions(query)
        target = _roles(query, support[0])
    except (KeyError, TypeError, ValueError, RecursionError):
        return ()
    available = {}
    for index, record in enumerate(records):
        try:
            examples = record["examples"]
            available[index] = _roles(examples, _partitions(examples)[0][0])
        except (KeyError, TypeError, ValueError, RecursionError):
            continue
    connections = _connections(available, target)
    if connections is None:
        return ()
    needed = {index for connection in connections for index in connection}
    if len(needed) > MAX_PARENTS:
        needed = {index for way in _shortest_way_to_each(connections, records, target) for index in way}
    if len(needed) > MAX_PARENTS:
        # Truncating competing connections could create false uniqueness.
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
    if not pool and len(related) > MAX_PARENTS:
        return _shortlist_transfer(target, object_rows(support, query.get("object_names")), related)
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


def _compose_checked(ordered: tuple[CheckedParent, ...], fields: tuple[str, ...]) -> Program:
    steps: list[Instruction] = []
    n_inputs = len(fields)
    registers = {name: slot for slot, name in enumerate(fields)}
    packed: dict[tuple[int, ...], int] = {}
    for part in ordered:
        operands = tuple(registers[name] for name in part.fields)
        arguments = list(operands)
        if part.program.n_inputs == len(operands) + 1:
            # The parent derives the list in its own input order. Either
            # external inputs or earlier results can supply those registers.
            if operands not in packed:
                sequence = n_inputs + len(steps)
                steps.append(Instruction("pair_integers", operands[-2:]))
                for register in reversed(operands[:-2]):
                    steps.append(Instruction("prepend_integer", (register, sequence)))
                    sequence += 1
                packed[operands] = sequence
            arguments.append(packed[operands])
        registers[part.outcome] = _embed(part.program, arguments, n_inputs, steps)
    return Program(n_inputs, tuple(steps))


def composition_steps(chain: Any, fields: tuple[str, ...], outcome: str) -> tuple[tuple[str, str], ...]:
    """Read older two-parent receipts and ordered multi-parent receipts."""
    from core.learning.prose_observations import valid_label

    if isinstance(chain, dict) and chain.keys() == {"upstream", "downstream", "intermediate"}:
        rows = ((chain["intermediate"], chain["upstream"]), (outcome, chain["downstream"]))
    elif (isinstance(chain, dict) and chain.keys() == {"steps"} and isinstance(chain["steps"], list)
          and 3 <= len(chain["steps"]) <= MAX_PARENTS
          and all(isinstance(step, dict) and step.keys() == {"result", "receipt_sha256"} for step in chain["steps"])):
        rows = tuple((step["result"], step["receipt_sha256"]) for step in chain["steps"])
    else:
        raise ValueError("Invalid composed procedure references.")
    if (any(not valid_label(role) or role in fields or not isinstance(receipt, str) or len(receipt) != 64
            or any(ch not in "0123456789abcdef" for ch in receipt) for role, receipt in rows)
            or len({role for role, _ in rows}) != len(rows)
            or len({receipt for _, receipt in rows}) != len(rows) or rows[-1][0] != outcome):
        raise ValueError("Invalid composed procedure references.")
    return rows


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
    usable = {i: parent for i, parent in enumerate(prior)
              if parent.program.instructions and (
                  parent.program.n_inputs == len(parent.fields)
                  or (parent.program.n_inputs == len(parent.fields) + 1 and len(parent.fields) >= 2
                      and all(parent.types[field] is int for field in parent.fields))
              )}
    for path in _connections(usable, target) or ():
        ordered = tuple(usable[i] for i in path)
        if (len({part.receipt for part in ordered}) != len(ordered)
                or sum(part.program.depth for part in ordered) > MAX_SEMANTIC_PROGRAM_STEPS):
            continue
        program = _compose_checked(ordered, fields)
        if program.depth > MAX_SEMANTIC_PROGRAM_STEPS:
            continue
        key = semantic_program_structural_key(program)
        if key is None or any(program.run(row.inputs) != row.output for row in support):
            continue
        if found_key is not None and found_key != key:
            # Role labels and supplied results underdetermine the connection.
            return None
        if found is None:
            found_key = key
            if len(ordered) == 2:
                earlier, later = ordered
                relation = {"upstream": earlier.receipt, "downstream": later.receipt, "intermediate": earlier.outcome}
            else:
                relation = {"steps": [{"result": part.outcome, "receipt_sha256": part.receipt} for part in ordered]}
            found = program, relation
    return found
