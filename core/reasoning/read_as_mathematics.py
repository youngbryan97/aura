"""Text read as mathematics, built part by part from what mathematics is made of, and never run as code.

SymPy's ``sympify`` reads text by handing it to Python to evaluate. Found on 29 November 2026: given
``__import__('builtins')...`` as an expression, the exact engine ran it, and what it is given comes from questions and
from answers being checked. Here text is parsed into a tree, and each part is built only where it is one of the parts
named below: a number, a name that stands for an unknown or a constant, an operation, or a function on the list.
Anything else is not mathematics and is refused. No attribute, string, index or call to anything else can be written.

How large a result may be is bounded before it is made, since ``9**9**9`` is a short thing to write and would hold her
process until it ran out of memory. The bound is the interpreter's own: a number longer than it will write out is
refused.
"""
from __future__ import annotations

import ast
import math
import re
import sys
from dataclasses import dataclass
from typing import Any

from core.reasoning.mechanisms import numeric_literal

__all__ = ["NonRationalExpressionError", "RationalExpression", "TooLargeError", "digits_allowed",
           "power_is_too_large", "read_expression", "read_rational_expression"]

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
#: The interpreter's bound where it has been turned off: its default.
_DEFAULT_DIGITS = 4300
_LOG10_2 = math.log10(2.0)
_LOG10_E = math.log10(math.e)


class TooLargeError(ValueError):
    """A result longer than may be written out."""


def digits_allowed() -> int:
    """How many digits a number may have: as many as the interpreter will write out."""
    return sys.get_int_max_str_digits() or _DEFAULT_DIGITS


def power_is_too_large(size: float, exponent: int) -> bool:
    """Whether raising a number of ``size`` digits to a whole ``exponent`` gives more digits than may be written out."""
    # Compared as a whole number, which cannot overflow as a product of floats can.
    return size > 0.0 and abs(exponent) > digits_allowed() / size


def _size(number: Any) -> float:
    """How many digits, about, a number of SymPy's takes, or how far its size is from one."""
    import sympy as sp

    if number.is_Rational:
        return math.log10(max(abs(int(number.p)), int(number.q)))
    value = sp.Abs(number).evalf(15)
    if not value.is_Float:
        raise TooLargeError("a number whose size cannot be told")
    _sign, _man, exp, bits = value._mpf_
    return abs(int(exp) + int(bits)) * _LOG10_2


def _bounded_power(base: Any, exponent: Any) -> Any:
    """``base ** exponent``, once it is known not to be too large."""
    if exponent.is_number:
        if exponent.is_Rational:
            # A fraction's parts are each raised: the numerator is what makes a result long.
            whole = max(abs(int(exponent.p)), 1)
        else:
            if _size(exponent) > math.log10(digits_allowed()):
                raise TooLargeError("a power too large to work out")
            whole = math.ceil(abs(float(abs(exponent.evalf(15)))))
        # A power of an unknown is as long as its exponent, and expands to as many parts.
        if power_is_too_large(_size(base) if base.is_number else 1.0, whole):
            raise TooLargeError("a power too large to work out")
    return base ** exponent


def _bounded_growth(argument: Any) -> Any:
    """An argument of a function that grows as ``e`` to its power, once that is known not to be too large."""
    if argument.is_number and (_size(argument) > math.log10(digits_allowed())
                               or power_is_too_large(_LOG10_E, math.ceil(float(abs(argument.evalf(15)))))):
        raise TooLargeError("a power of e too large to work out")
    return argument


def _bounded_count(*arguments: Any) -> None:
    """The arguments of a count of arrangements, once each is known not to give too large a one."""
    for argument in arguments:
        if argument.is_number and _size(argument) > math.log10(digits_allowed()):
            raise TooLargeError("a count too large to work out")
    first = arguments[0]
    if first.is_number and first.is_real and first > 0 and math.lgamma(float(first) + 1.0) * _LOG10_E > digits_allowed():
        raise TooLargeError("a count too large to work out")


def _functions() -> dict[str, tuple[Any, int, int]]:
    """Each function that may be written, with the fewest and the most things it takes."""
    import sympy as sp

    def counted(function: Any) -> Any:
        def count(*arguments: Any) -> Any:
            _bounded_count(*arguments)
            return function(*arguments)
        return count

    def grows(function: Any) -> Any:
        return lambda argument: function(_bounded_growth(argument))

    one = {name: (getattr(sp, name), 1, 1) for name in
           ("sin", "cos", "tan", "asin", "acos", "atan", "asinh", "acosh", "atanh", "tanh", "sqrt", "floor", "ceiling", "sign")}
    many = 16
    return {**one, "log": (sp.log, 1, 2), "ln": (sp.log, 1, 1), "abs": (sp.Abs, 1, 1), "Abs": (sp.Abs, 1, 1),
            "exp": (grows(sp.exp), 1, 1), "sinh": (grows(sp.sinh), 1, 1), "cosh": (grows(sp.cosh), 1, 1),
            "factorial": (counted(sp.factorial), 1, 1), "binomial": (counted(sp.binomial), 2, 2),
            "gcd": (sp.gcd, 2, 2), "lcm": (sp.lcm, 2, 2), "max": (sp.Max, 2, many), "Max": (sp.Max, 2, many),
            "min": (sp.Min, 2, many), "Min": (sp.Min, 2, many)}


class NonRationalExpressionError(ValueError):
    """This syntax needs a domain solver beyond rational functions."""


@dataclass(frozen=True, slots=True)
class RationalExpression:
    value: Any
    symbols: frozenset[Any]
    nonzero: tuple[Any, ...]


def read_expression(text: str) -> Any:
    """Read a mathematical expression with exact numeric literals."""
    return _read_expression(text)


def read_rational_expression(text: str) -> RationalExpression:
    """Compile arithmetic with every original denominator kept as a domain condition."""
    symbols: set[Any] = set()
    nonzero: list[Any] = []
    value = _read_expression(text, symbols=symbols, nonzero=nonzero)
    return RationalExpression(value, frozenset(symbols), tuple(dict.fromkeys(nonzero)))


def _read_expression(text: str, *, symbols: set[Any] | None = None, nonzero: list[Any] | None = None) -> Any:
    import sympy as sp

    written = str(text).strip().replace("^", "**")
    if len(written) > digits_allowed():
        raise TooLargeError("an expression too long to read")
    try:
        tree = ast.parse(written, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as why:
        raise ValueError(f"not an expression: {type(why).__name__}") from None
    functions = _functions()
    constants = {"pi": sp.pi, "E": sp.E, "I": sp.I, "oo": sp.oo}
    relations = {ast.Eq: sp.Eq, ast.NotEq: sp.Ne, ast.Lt: sp.Lt, ast.LtE: sp.Le, ast.Gt: sp.Gt, ast.GtE: sp.Ge}

    def built(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return sp.Integer(node.value)
        if isinstance(node, ast.Constant) and type(node.value) is float:
            value = numeric_literal(node, written)
            return sp.Rational(value.numerator, value.denominator)
        if isinstance(node, ast.Name) and _NAME.fullmatch(node.id) and node.id not in functions:
            if node.id in constants:
                if nonzero is not None:
                    raise NonRationalExpressionError("a rational function requires rational coefficients")
                return constants[node.id]
            symbol = sp.Symbol(node.id)
            if symbols is not None:
                symbols.add(symbol)
            return symbol
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = built(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            left, right = built(node.left), built(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div) and nonzero is not None:
                nonzero.append(right)
                if right.is_zero:
                    # The zero condition makes the entire original domain
                    # empty. Keep traversing the remaining syntax.
                    return sp.S.Zero
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right.is_zero:
                raise ValueError("a division by nothing")
            if isinstance(node.op, ast.Div):
                return left / right
            if nonzero is not None and not isinstance(node.op, ast.Pow):
                raise NonRationalExpressionError("the operation is outside rational functions")
            if isinstance(node.op, ast.FloorDiv):
                return sp.floor(left / right)
            if isinstance(node.op, ast.Mod):
                return sp.Mod(left, right)
            if isinstance(node.op, ast.Pow):
                if nonzero is not None:
                    if not right.is_Integer:
                        raise NonRationalExpressionError("the exponent is outside rational functions")
                    if right < 0:
                        nonzero.append(left)
                        if left.is_zero:
                            return sp.S.Zero
                return _bounded_power(left, right)
        if nonzero is not None:
            raise NonRationalExpressionError("the syntax is outside rational functions")
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in relations:
            return relations[type(node.ops[0])](built(node.left), built(node.comparators[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions and not node.keywords:
            function, fewest, most = functions[node.func.id]
            if fewest <= len(node.args) <= most:
                return function(*(built(argument) for argument in node.args))
        raise ValueError(f"not mathematics: {type(node).__name__}")

    try:
        return built(tree.body)
    except (TypeError, AttributeError, OverflowError, RecursionError) as why:
        raise ValueError(f"not an expression that can be built: {type(why).__name__}") from None
