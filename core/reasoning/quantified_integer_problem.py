"""Compile a complete quantified integer expression from ordinary math notation."""
from __future__ import annotations

import ast
import re
from typing import Any

from core.cognition.the_floor_she_stands_on import Code, written_down
from core.reasoning.arithmetic_on_the_floor import (
    compile_open_integer_expression,
    integer_expression,
)

# The grammar is a sequence of explicit binders followed by a colon and a
# complete integer expression. Bounds are inclusive. Binder order is play order.
_BINDER = re.compile(r"\b(max|min)\s+([^\W\d]\w*)\s*(?:∈|\bin\b)\s*"
                     r"(?:\[([^,\[\]]+),([^\[\]]+)\]|\{([^{}]+)\})\s*")
_MATH_OPERATORS = str.maketrans({"−": "-", "×": "*", "≤": "<=", "≥": ">=", "≠": "!=", "∧": " and ", "∨": " or "})
_TRUE, _FALSE = Code("a number", value=1), Code("a number", value=0)


def _if(test: Code, yes: Code, no: Code) -> Code:
    return Code("if", (test, yes, no))


def _integer_predicate(text: str, name: str) -> Code | None:
    """Lower exact comparison and Boolean syntax over a single bound variable."""
    def operand(node: ast.AST) -> Code:
        term = compile_open_integer_expression(ast.unparse(node), scope=(name,))
        if term is None:
            raise ValueError("predicate operand is not an integer expression in this scope")
        return term.code

    def comparison(op: ast.cmpop, left: Code, right: Code) -> Code:
        if isinstance(op, (ast.Eq, ast.NotEq)):
            equal = Code("same as", (left, right))
            return equal if isinstance(op, ast.Eq) else _if(equal, _FALSE, _TRUE)
        if isinstance(op, (ast.Gt, ast.LtE)):
            left, right = right, left
        below = Code("below", (left, right))
        if isinstance(op, (ast.LtE, ast.GtE)):
            return _if(below, _FALSE, _TRUE)
        if isinstance(op, (ast.Lt, ast.Gt)):
            return below
        raise ValueError("unsupported integer comparison")

    def lower(node: ast.AST) -> Code:
        if isinstance(node, ast.Compare):
            values = [operand(part) for part in (node.left, *node.comparators)]
            checks = [comparison(op, values[index], values[index + 1]) for index, op in enumerate(node.ops)]
            result = _TRUE
            for check in reversed(checks):
                result = _if(check, result, _FALSE)
            return result
        if isinstance(node, ast.BoolOp):
            conjunction = isinstance(node.op, ast.And)
            result = _TRUE if conjunction else _FALSE
            for part in reversed(node.values):
                predicate = lower(part)
                result = _if(predicate, result, _FALSE) if conjunction else _if(predicate, _TRUE, result)
            return result
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return _if(lower(node.operand), _FALSE, _TRUE)
        raise ValueError("unsupported integer predicate")

    try:
        tree = ast.parse(text.strip(), mode="eval")
        return lower(tree.body) if sum(1 for _ in ast.walk(tree)) <= 128 else None
    except (SyntaxError, ValueError, RecursionError):
        return None


def quantified_integer_problem_start(text: str) -> int | None:
    """Find where written quantifiers begin without admitting a surrounding request."""
    if len(text) > 4096:
        return None
    found = _BINDER.search(text)
    return found.start() if found is not None else None


def read_quantified_integer_problem(text: str) -> dict[str, Any] | None:
    """Read, for example, ``max x ∈ [0, 4] min y ∈ [1, 3]: x*y``."""
    if len(text) > 4096 or "#" in text:
        # Python ignores comments even in expression mode. Their contents
        # would therefore be unconsumed obligations in a closed request.
        return None
    notation = text.strip().removesuffix("?").strip().translate(_MATH_OPERATORS).replace("^", "**")
    binders, separator, payoff_text = notation.partition(":")
    if not separator:
        return None
    decisions = []
    offset = 0
    while offset < len(binders):
        parsed = _BINDER.match(binders, offset)
        if parsed is None or len(decisions) >= 48:
            return None
        objective, name, start, end, condition = parsed.groups()
        move: dict[str, Any] = {"variable": name, "objective": objective}
        if condition is None:
            low, high = integer_expression(start.strip()), integer_expression(end.strip())
            if low is None or high is None or low > high or high.bit_length() > 4095 or low.bit_length() > 4095:
                return None
            move["choices"] = {"start": low, "stop": high + 1}
        else:
            guard = _integer_predicate(condition, name)
            if guard is None:
                return None
            move["where"] = written_down(guard)
        decisions.append(move)
        offset = parsed.end()
    if not decisions:
        return None
    payoff = compile_open_integer_expression(payoff_text.strip(), scope=tuple(move["variable"] for move in decisions))
    if payoff is None:
        return None
    return {"schema": "aura.floor_problem.v1",
            "problem": {"kind": "minimax", "decisions": decisions, "payoff": written_down(payoff.code)}}
