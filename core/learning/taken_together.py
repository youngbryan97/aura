"""A row's whole numbers read as one list as well, so that a rule can be about all of them at once.

Her operations hold the largest, the smallest, the total and the order of a list. Measurements that come under names of their own were
handed to the search one by one, so "the larger of the two" had no rule it could be, and an odd formula was sometimes kept for it.
Here the search is also handed the list of them. Nothing is added to her operations, and the list is worked out from the
measurements each time a rule is used, so nobody is asked for it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core.learning.procedure_induction import (
    InductionOutcome,
    ProcedureInducer,
    Program,
    TaskInstance,
)
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS

#: Two rounds reach a spread (the largest less the smallest). The list makes a round wider, so it is not searched as deep.
_ROUNDS = 2
_EVALUATIONS = 400_000


def taken_together(inputs: Sequence[Any]) -> tuple[Any, ...] | None:
    """``inputs`` with the list of them added, or None where they are not all whole numbers or there is just one."""
    if 2 <= len(inputs) < MAX_SEMANTIC_PROGRAM_INPUTS and all(type(value) is int for value in inputs):
        return (*inputs, tuple(inputs))
    return None


def handed_to(program: Program, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    """What ``program`` is run on for these measurements."""
    if program.n_inputs == len(inputs) + 1 and (whole := taken_together(inputs)) is not None:
        return whole
    return inputs


def _give_the_same(apart: Program, together: Program, rows: tuple[TaskInstance, ...]) -> bool:
    """Whether two rules that fit the rows agree as well on what the rows' values make in other places and in other company."""
    given = [row.inputs for row in rows]
    turned = [(*row[at:], *row[:at]) for row in given for at in range(1, len(row))]
    mixed = [tuple(given[(at + slot) % len(given)][slot] for slot in range(len(given[0]))) for at in range(len(given))]
    return all(apart.run(probe) == together.run(handed_to(together, probe)) for probe in (*turned, *mixed))


def shortest_rule(rows: tuple[TaskInstance, ...], depth: int) -> InductionOutcome:
    """The rule over the single measurements, or the one over all of them together where that is shorter and says something else.

    A sum of three is the total of the list too. It is kept as the sum, which can be joined with other rules.
    """
    views = [taken_together(row.inputs) for row in rows]
    if None not in views:
        together = ProcedureInducer(max_depth=min(depth, _ROUNDS), max_evaluations=_EVALUATIONS).induce(
            [TaskInstance(view, row.output) for view, row in zip(views, rows, strict=True)])
        if together.program is not None:
            apart = ProcedureInducer(max_depth=min(depth, _ROUNDS)).induce(rows)
            if (apart.program is None or apart.program.depth > together.program.depth
                    and not _give_the_same(apart.program, together.program, rows)):
                return together
            return apart
    return ProcedureInducer(max_depth=depth).induce(rows)
