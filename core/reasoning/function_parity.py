"""Prove reflection laws by substituting x -> -x in a full expression."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.reasoning.numbers_that_fit import Told


def parity_of(expression: Any, signs: Mapping[str, int], told: Told) -> str | None:
    """Classify a value in its declared domain, or a map in its free variable."""
    import sympy as sp

    from core.reasoning.numbers_described import known_outright
    from core.reasoning.numbers_that_fit import _holds
    from core.reasoning.periodic_projection import common_remainder

    if not isinstance(expression, sp.Expr):
        return None
    for name, sign in signs.items():
        if name in told.functions:
            arguments, body = told.functions[name]
            if len(arguments) != 1 or name in told.function_guards:
                return None
            proved = function_parity(told.with_functions_worked(body), {}, variable=arguments[0])
            if proved not in ("both", "odd" if sign < 0 else "even"):
                return None

    known = known_outright(told)
    value = told.with_functions_worked(expression.xreplace(known))
    if not expression.free_symbols or told.things or told.relations or told.tests:
        # A variable constrained by the premises is not a free function
        # parameter. Failure to settle its value cannot change its type.
        if value.is_Integer and told.things.keys() <= known.keys() and _holds(told, known) is True:
            residue = int(value) % 2
        else:
            residue = common_remainder(value, 2, told)
        return ("even", "odd")[residue] if residue is not None else None
    if len(expression.free_symbols) != 1 or expression.is_Symbol:
        return None
    variable, = expression.free_symbols
    return function_parity(value, signs, variable=variable)


def function_parity(expression: Any, signs: Mapping[str, int], *, variable: Any = None) -> str | None:
    """Return a proved parity, or 'neither' with exact opposing witnesses."""
    import sympy as sp
    from sympy.core.function import AppliedUndef
    from sympy.core.traversal import bottom_up

    if not isinstance(expression, sp.Expr) or expression.count_ops() > 80:
        return None
    if variable is None:
        if len(expression.free_symbols) != 1:
            return None
        variable, = expression.free_symbols
    if expression.free_symbols - {variable} or expression.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return None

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
