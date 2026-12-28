"""Prove reflection laws by substituting x -> -x in a full expression."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def function_parity(expression: Any, signs: Mapping[str, int]) -> str | None:
    """Return a proved parity, or 'neither' with exact opposing witnesses."""
    import sympy as sp
    from sympy.core.function import AppliedUndef
    from sympy.core.traversal import bottom_up

    if not isinstance(expression, sp.Expr) or len(expression.free_symbols) != 1 or expression.count_ops() > 80:
        return None
    variable, = expression.free_symbols

    def rewrite(node: Any) -> Any:
        if (isinstance(node, AppliedUndef) and len(node.args) == 1 and node.func.__name__ in signs
                and node.args[0].could_extract_minus_sign()):
            return signs[node.func.__name__] * node.func(-node.args[0])
        return node

    first = bottom_up(expression, rewrite)
    reflected = bottom_up(expression.xreplace({variable: -variable}), rewrite)
    # The comparison is between entire expressions with their original
    # operators. A composition follows from the same law as a single call.
    even = reflected == first
    odd = reflected == -first
    if even and odd:
        return "both"
    if even:
        return "even"
    if odd:
        return "odd"
    if first.has(AppliedUndef) or reflected.has(AppliedUndef):
        return None
    disproved = set()
    for n in (0, 1, 2, 3, sp.Rational(1, 2)):
        a, b = first.subs(variable, n), reflected.subs(variable, n)
        if a.is_real is not True or a.is_finite is not True or b.is_real is not True or b.is_finite is not True:
            continue
        if (a-b).is_zero is False:
            disproved.add("even")
        if (a+b).is_zero is False:
            disproved.add("odd")
    return "neither" if len(disproved) == 2 else None
