"""Bind the roles of a collective arithmetic predicate to existing numeric operands."""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from core.cognition.words_of_numbers import Condition, operation_named, verb_is
from core.language.what_a_word_names import comes_of_doing
from core.reasoning.numbers_described import OPERATIONS


# These are result roles of operators. Inflected forms and related senses
# come from the grammar and dictionary. A factor introduced by "by" is
# never the result of multiplying.
_OPERATORS = (("sum", "sum"), ("product", "multiply"), ("mean", "average"))


@lru_cache(maxsize=512)
def result_role(verb: str, preposition: str) -> tuple[str, bool] | None:
    """Return the operation and whether its result has a preposition."""
    if preposition == "by" and "itself" in comes_of_doing("difference", verb):
        return "distance", True
    nominal = operation_named(verb)
    if preposition == "to":
        linked = [operation for operation, root in _OPERATORS if nominal == operation or verb_is(verb, root)
                  or "itself" in comes_of_doing(operation, verb)]
        return (linked[0], True) if len(linked) == 1 else None
    # A bare result needs a verb with that nominal result sense.
    if nominal in {"sum", "mean"} and any(nominal == operation and verb_is(verb, root)
                                         for operation, root in _OPERATORS):
        return nominal, False
    return None


def result_condition(operation: str, operands: Sequence[Any], value: Any) -> Condition | None:
    """An equation between an operator result and its result argument."""
    import sympy as sp

    if len(operands) < 2 or not all(isinstance(node, sp.Expr) for node in (*operands, value)):
        return None
    if operation == "distance":
        if len(operands) != 2 or any(node.is_real is False for node in (*operands, value)):
            return None
        # The roles are symmetric. The nonnegative result fixes the sign
        # lost by using a polynomial to describe the absolute distance.
        gap = operands[0] - operands[1]
        return Condition((sp.Eq(gap**2, value**2, evaluate=False), sp.Ge(value, 0, evaluate=False)))
    return Condition((sp.Eq(OPERATIONS[operation](*operands), value, evaluate=False),))
