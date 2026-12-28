"""Evaluate finite calls of explicitly defined numeric functions.

A case selects its body before evaluation. Closed calls have an identity
that includes their arguments, so repeated subproblems share a result
and a cycle cannot pass for a completed recursion.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class UnfinishedRule(ValueError):
    """The declared rule did not establish a value within the exact fragment."""


class _UnsupportedRule(Exception):
    pass


def evaluate_closed_rule(expression: Any, functions: Mapping[str, tuple[tuple[Any, ...], Any]]) -> Any | None:
    """Evaluate the rational fragment, or leave other expressions to the caller."""
    import sympy as sp
    from sympy.core.function import AppliedUndef

    pending: set[tuple[str, tuple[Any, ...]]] = set()
    known: dict[tuple[str, tuple[Any, ...]], Any] = {}
    fuel = 12_000

    def exact_number(node: Any) -> Any:
        if not isinstance(node, sp.Rational):
            raise _UnsupportedRule
        if max(int(node.p).bit_length(), int(node.q).bit_length()) > 4096:
            raise UnfinishedRule("the rule requires a number outside the arithmetic budget")
        return node

    def step(node: Any, bindings: Mapping[Any, Any]) -> Any:
        nonlocal fuel
        fuel -= 1
        if fuel < 0:
            raise UnfinishedRule("the rule evaluation exhausted its step budget")
        if isinstance(node, sp.Rational):
            return exact_number(node)
        if node in (sp.true, sp.false):
            return node
        if isinstance(node, sp.Symbol) and node in bindings:
            return bindings[node]
        if isinstance(node, sp.Piecewise):
            for value, condition in node.args:
                decided = step(condition, bindings)
                if decided is sp.true:
                    return step(value, bindings)
                if decided is not sp.false:
                    raise _UnsupportedRule
            raise UnfinishedRule("none of the cases applies to these inputs")
        if isinstance(node, AppliedUndef):
            name = node.func.__name__
            if name not in functions:
                raise _UnsupportedRule
            inputs = tuple(exact_number(step(arg, bindings)) for arg in node.args)
            key = name, inputs
            if key in known:
                return known[key]
            if key in pending or len(pending) >= 128 or len(pending) + len(known) >= 256:
                raise UnfinishedRule("the function calls repeat or exceed the recursion budget")
            parameters, body = functions[name]
            if len(parameters) != len(inputs):
                raise UnfinishedRule("the function needs a different number of inputs")
            pending.add(key)
            try:
                answer = exact_number(step(body, dict(zip(parameters, inputs, strict=True))))
            finally:
                pending.remove(key)
            known[key] = answer
            return answer
        if isinstance(node, (sp.And, sp.Or, sp.Not)):
            values = tuple(step(arg, bindings) for arg in node.args)
            if any(x not in (sp.true, sp.false) for x in values):
                raise _UnsupportedRule
            return node.func(*values)
        if isinstance(node, (sp.Add, sp.Mul, sp.Abs, sp.Pow, sp.Rel)):
            values = tuple(exact_number(step(arg, bindings)) for arg in node.args)
            if isinstance(node, sp.Pow):
                base, exponent = values
                if not exponent.is_Integer:
                    raise _UnsupportedRule
                scale = max(int(base.p).bit_length(), int(base.q).bit_length())
                if abs(int(exponent)) * scale > 4096:
                    raise UnfinishedRule("the rule requires a power outside the arithmetic budget")
                if not base and exponent < 0:
                    raise UnfinishedRule("this case divides by zero")
            value = node.func(*values)
            return value if isinstance(node, sp.Rel) else exact_number(value)
        raise _UnsupportedRule

    if not functions or getattr(expression, "free_symbols", None):
        return None
    calls = getattr(expression, "atoms", lambda *_: ())(AppliedUndef)
    if not any(call.func.__name__ in functions for call in calls):
        return None
    try:
        return step(expression, {})
    except _UnsupportedRule:
        return None
    except RecursionError as exc:
        raise UnfinishedRule("the rule evaluation reached its recursion limit") from exc
