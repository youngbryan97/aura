"""Compile a property with unknown arguments into a checked relation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.cognition.words_of_numbers import Condition, PendingNumberOperation, is_value
from core.reasoning.numbers_described import OPERATIONS, operation_equation
from core.reasoning.numbers_that_fit import FURTHEST, NoOneValueError, Things


@dataclass(frozen=True)
class OperationEquality:
    operation: PendingNumberOperation
    expected: Any

    def constrain(self, domains: dict[Any, Things]) -> None:
        """Propagate necessary bounds only for an asserted equality.

        Every integer input divides its nonzero common multiple. Its
        magnitude is therefore bounded even if its sign is unknown.
        Restrict bare coordinates only. A bound on f(x) is not a bound
        on x, and a branch of a disjunction does not bind other branches.
        """
        if (self.operation.name != "least common multiple" or not self.expected.is_Integer
                or not 0 < self.expected <= FURTHEST // 2):
            return
        for operand in self.operation.operands:
            if operand.is_Symbol:
                domain = domains.get(operand, Things(operand, named_letter=True))
                domains[operand] = domain.also(whole=True, low=-self.expected, high=self.expected)

    def __call__(self, point: dict[Any, Any]) -> bool:
        """Replay with the original arguments, in the order they were supplied."""
        import sympy as sp

        args = tuple(v.xreplace(point) for v in self.operation.operands)
        expected = self.expected.xreplace(point)
        if any(v.free_symbols or v.is_finite is not True for v in (*args, expected)):
            raise NoOneValueError("unsettled operation arguments")
        # An undefined result must never become evidence for a negation.
        # In particular, failure to prove positivity or integrality does
        # not establish that this assignment violates the equality.
        try:
            actual = OPERATIONS[self.operation.name](*args)
        except ZeroDivisionError as exc:
            raise NoOneValueError("undefined operation") from exc
        if actual.is_finite is not True:
            raise NoOneValueError("nonfinite operation")
        difference = sp.simplify(actual - expected)
        if difference.is_zero is None:
            raise NoOneValueError("operation equality undecided")
        return bool(difference.is_zero)


def operation_condition(operation: PendingNumberOperation, expected: Any) -> Condition | None:
    """Only scalar arguments are bound here. A collection needs its own quantifier."""
    import sympy as sp

    args = operation.operands
    if (not 2 <= len(args) <= 8 or not all(is_value(x) and isinstance(x, sp.Expr)
                                          for x in (*args, expected))):
        return None
    variables = frozenset().union(*(x.free_symbols for x in (*args, expected)))
    if not variables or not all(isinstance(x, sp.Symbol) for x in variables):
        return None
    reduced = operation_equation(operation.name, args, expected)
    return Condition(() if reduced is None else (reduced,), ((variables, OperationEquality(operation, expected)),))
