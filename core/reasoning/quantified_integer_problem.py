"""Compile a complete quantified integer expression from ordinary math notation."""
from __future__ import annotations

import re
from typing import Any

from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression, integer_expression

# The grammar is a sequence of explicit binders followed by a colon and a
# complete integer expression. Bounds are inclusive. Binder order is play order.
_BINDER = re.compile(r"\s*(max|min)\s+([^\W\d]\w*)\s*(?:∈|\bin\b)\s*\[([^,\[\]]+),([^\[\]]+)\]\s*")
_MATH_OPERATORS = str.maketrans({"−": "-", "×": "*"})


def read_quantified_integer_problem(text: str) -> dict[str, Any] | None:
    """Read, for example, ``max x ∈ [0, 4] min y ∈ [1, 3]: x*y``."""
    if len(text) > 4096:
        return None
    notation = text.strip().rstrip("?").strip().translate(_MATH_OPERATORS).replace("^", "**")
    binders, separator, payoff_text = notation.partition(":")
    if not separator:
        return None
    decisions = []
    offset = 0
    while offset < len(binders):
        parsed = _BINDER.match(binders, offset)
        if parsed is None or len(decisions) >= 48:
            return None
        objective, name, start, end = parsed.groups()
        low, high = integer_expression(start.strip()), integer_expression(end.strip())
        if low is None or high is None or low > high or high.bit_length() > 4095 or low.bit_length() > 4095:
            return None
        decisions.append({"variable": name, "objective": objective, "choices": {"start": low, "stop": high + 1}})
        offset = parsed.end()
    if not decisions:
        return None
    payoff = compile_open_integer_expression(payoff_text.strip(), scope=tuple(move["variable"] for move in decisions))
    if payoff is None:
        return None
    from core.cognition.the_floor_she_stands_on import written_down

    return {"schema": "aura.floor_problem.v1",
            "problem": {"kind": "minimax", "decisions": decisions, "payoff": written_down(payoff.code)}}
