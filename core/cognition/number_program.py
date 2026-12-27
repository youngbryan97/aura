"""Lower a bound numeric operation tree into the shared semantic program."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from core.cognition.words_of_numbers import PendingNumberOperation
from core.learning.procedure_induction import Instruction, Program
from core.learning.semantic_program_floor import (
    SemanticFloorExecution,
    compile_source_independent_program_to_floor,
    execute_semantic_floor_program,
    semantic_primitive_type_signature,
)
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS, MAX_SEMANTIC_PROGRAM_STEPS


@dataclass(frozen=True)
class BoundNumberProgram:
    program: Program
    inputs: tuple[int, ...]

    def execute(self, source: str) -> SemanticFloorExecution:
        provenance = hashlib.sha256((self.program.sha() + "\n" + source).encode()).hexdigest()
        floor = compile_source_independent_program_to_floor(
            self.program, self.inputs, provenance_receipt_sha256=provenance,
        )
        return execute_semantic_floor_program(floor, fuel=50_000)


def lower_number_program(expression: PendingNumberOperation) -> BoundNumberProgram | None:
    """Preserve argument order and lower only matching integer semantics.

    The operations here are already bound by the reader. Primitive type
    signatures and execution come from the same vocabulary used by the
    semantic learner.
    """
    inputs: list[int] = []
    instructions: list[tuple[str, tuple[tuple[bool, int], ...]]] = []

    def emit(op: str, *args: tuple[bool, int]) -> tuple[bool, int]:
        if (signature := semantic_primitive_type_signature(op)) != (("integer",) * len(args), "integer"):
            raise ValueError("incompatible procedure")
        if len(instructions) >= MAX_SEMANTIC_PROGRAM_STEPS:
            raise ValueError("too many steps")
        result = (True, len(instructions))
        instructions.append((op, args))
        return result

    def lower(node: Any) -> tuple[bool, int]:
        if not isinstance(node, PendingNumberOperation):
            if not (type(node) is int or getattr(node, "is_Integer", False)):
                raise ValueError("not a closed integer")
            number = int(node)
            if number.bit_length() > 128 or len(inputs) >= MAX_SEMANTIC_PROGRAM_INPUTS:
                raise ValueError("input budget exceeded")
            position = len(inputs)
            inputs.append(number)
            return False, position
        args = tuple(lower(child) for child in node.operands)
        if node.name in ("sum", "product") and args:
            current = args[0]
            for other in args[1:]:
                current = emit("add" if node.name == "sum" else "mul", current, other)
            return current
        if node.name in ("square", "cube") and len(args) == 1:
            square = emit("mul", args[0], args[0])
            return square if node.name == "square" else emit("mul", square, args[0])
        primitive = {"difference": "sub", "opposite": "neg", "absolute value": "absv"}.get(node.name)
        if primitive is None:
            raise ValueError("operation is outside the common exact vocabulary")
        return emit(primitive, *args)

    try:
        result_kind, result_position = lower(expression)
        n_inputs = len(inputs)
        program = Program(
            n_inputs,
            tuple(Instruction(op, tuple(n_inputs + position if step else position for step, position in args))
                  for op, args in instructions),
            projection=None if result_kind else result_position,
        )
        return BoundNumberProgram(program, tuple(inputs))
    except (ValueError, TypeError, RecursionError):
        return None
