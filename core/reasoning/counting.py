"""How many there are, and how much they come to, worked out by theory rather than by going through them.

Going through every case takes as long as there are cases. Bryan, 29 November 2026: "Physically counting is a lot of
computation. Mentally counting or counting in a virtual space or calculator though?" Each of these takes about as long
for a million million as it does for a hundred:

- A far term of a sequence, each of whose terms is so many of the ones before it. Its terms are the coefficients of a
  fraction of two polynomials, and the one wanted is reached by halving how far off it is each time (Bostan and Mori).
- The ways to make a total from pieces. They are the coefficients of such a fraction too.
- The whole numbers in a range that fit a rule about remainders. Which of them fit repeats, so one stretch is counted.
- A sum, by a formula that is proved by induction: it is right at the first term, and each step adds the next one.

Where the same question is asked of something small enough to go through, it is gone through as well, and nothing is
said unless the two agree.
"""
from __future__ import annotations

import ast
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from core.reasoning.read_as_mathematics import TooLargeError, digits_allowed, read_expression

__all__ = ["Piece", "far_term", "how_many_fit", "rational_coefficient", "sum_by_formula", "ways_to_make"]

#: How much is gone through to check a count. The slowest of eight such checks took 0.024 s here on 29 November 2026.
_CHECKED_BOTH_WAYS = 60_000
_BITS_A_DIGIT = math.log2(10.0)


@dataclass(frozen=True, slots=True)
class Piece:
    """A kind of piece: its size, and how many of it there are, or None where there are as many as are wanted."""

    size: int
    at_most: int | None = None


def _times(a: Sequence[int], b: Sequence[int], modulo: int) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return [value % modulo for value in out] if modulo else out


def rational_coefficient(
    top: Sequence[int], bottom: Sequence[int], n: int, modulo: int = 0, *,
    charge: Callable[[int], None] | None = None, max_bits: int | None = None,
) -> int:
    """The coefficient of ``x ** n`` in ``top / bottom``, where ``bottom`` starts with 1.

    Both are multiplied by ``bottom`` with every other sign turned, which leaves only even powers below. Only the even
    or the odd ones above can then give the one wanted, so half of each is left, and it is half as far off.
    """
    if not bottom or bottom[0] != 1 or n < 0 or modulo < 0:
        raise ValueError("a rational series requires a unit denominator and a nonnegative index and modulus")
    if charge is not None:
        charge(1 + len(top) + len(bottom))
    # Intermediate coefficients can have more digits than the answer.
    most_bits = max_bits if max_bits is not None else digits_allowed() * _BITS_A_DIGIT * max(1, len(bottom) - 1)
    above, below = list(top) or [0], list(bottom)
    while n:
        if charge is not None:
            charge((len(above) + len(below) + 2) * len(below))
        turned = [-value if place % 2 else value for place, value in enumerate(below)]
        above = _times(above, turned, modulo)[n % 2::2] or [0]
        below = _times(below, turned, modulo)[::2]
        n //= 2
        if max(value.bit_length() for value in (*above, *below)) > most_bits:
            raise TooLargeError("a number too long to write out")
    return above[0] % modulo if modulo else above[0]


def _written(value: int) -> int:
    if value.bit_length() > digits_allowed() * _BITS_A_DIGIT:
        raise TooLargeError("a number too long to write out")
    return value


def far_term(first: Sequence[int], before: Sequence[int], n: int, *, plus: int = 0, modulo: int = 0) -> int:
    """Term ``n``, counted from 0, of the sequence that starts with ``first`` and goes on so: each term is ``before[0]``
    of the one before it, and ``before[1]`` of the one before that, and so on, and ``plus``. Where there is a ``modulo``
    it is the remainder on division by that."""
    if not before or len(first) != len(before) or n < 0 or modulo < 0:
        raise ValueError("not a sequence whose terms follow from those before them")
    order = len(before)
    bottom = [1, *(-value for value in before)]
    top = _times(first, bottom, 0)[:order]
    # ``plus`` at every term from the first that is worked out is one more fraction, over 1 - x.
    if plus:
        top = [a + b for a, b in zip([*top, 0], [0, *(-value for value in top)], strict=True)]
        top[order] += plus
        bottom = _times(bottom, [1, -1], 0)
    came = rational_coefficient(top, bottom, n, modulo)

    checked = min(n, _CHECKED_BOTH_WAYS // order)
    terms = [value % modulo if modulo else value for value in first]
    while len(terms) <= checked:
        value = sum(share * term for share, term in zip(before, reversed(terms[-order:]), strict=True)) + plus
        terms.append(value % modulo if modulo else value)
        if not modulo and value.bit_length() > digits_allowed() * _BITS_A_DIGIT:
            # Its terms are too long to go on with here, and the one wanted is no nearer.
            checked = len(terms) - 1
    if terms[checked] != (came if checked == n else rational_coefficient(top, bottom, checked, modulo)):
        raise ArithmeticError("the two ways of working it out disagree")
    return _written(came)


def ways_to_make(total: int, pieces: Sequence[Piece], *, in_order: bool, modulo: int = 0) -> int:
    """How many ways there are to make ``total`` from pieces, where the order they come in makes another way or does
    not. Two kinds of one size are two kinds. Where there is a ``modulo`` it is the remainder on division by that."""
    if total < 0 or modulo < 0 or not pieces or any(piece.size < 1 or (piece.at_most is not None and piece.at_most < 0) for piece in pieces):
        raise ValueError("not a total to be made from pieces")
    if in_order and any(piece.at_most is not None for piece in pieces):
        raise ValueError("pieces that run out cannot be counted here in every order")
    if in_order:
        bottom = [1] + [0] * max(piece.size for piece in pieces)
        for piece in pieces:
            bottom[piece.size] -= 1
    else:
        bottom = [1]
        for piece in pieces:
            bottom = _times(bottom, [1] + [0] * (piece.size - 1) + [-1], 0)

    def ways(of: int) -> int:
        # What takes more of a kind than there are is taken away, and what that takes away twice is put back.
        counted = {0: 1}
        for piece in pieces:
            if piece.at_most is None:
                continue
            over = piece.size * (piece.at_most + 1)
            for used, times in list(counted.items()):
                if used + over <= of:
                    counted[used + over] = counted.get(used + over, 0) - times
        came = sum(times * rational_coefficient([1], bottom, of - used, modulo) for used, times in counted.items() if times)
        return came % modulo if modulo else came

    checked = min(total, _CHECKED_BOTH_WAYS // len(pieces))
    if _gone_through(checked, pieces, in_order, modulo) != ways(checked):
        raise ArithmeticError("the two ways of counting them disagree")
    return _written(ways(total))


def _gone_through(total: int, pieces: Sequence[Piece], in_order: bool, modulo: int) -> int:
    """The ways to make ``total``, built up from the ways to make everything smaller."""
    def kept(value: int) -> int:
        return value % modulo if modulo else value

    made = [1] + [0] * total
    if in_order:
        for of in range(1, total + 1):
            made[of] = kept(sum(made[of - piece.size] for piece in pieces if piece.size <= of))
    else:
        for piece in pieces:
            with_it = list(made)
            for of in range(piece.size, total + 1):
                with_it[of] += with_it[of - piece.size]
                gone = of - piece.size * (piece.at_most + 1) if piece.at_most is not None else -1
                with_it[of] = kept(with_it[of] - (made[gone] if gone >= 0 else 0))
            made = with_it
    return kept(made[total])


def _same_after(node: ast.AST, name: str) -> int | None:
    """How far on ``node`` always comes to the same again, or None where that cannot be told."""
    if isinstance(node, ast.Constant):
        return 1
    if isinstance(node, ast.Name):
        return None
    if isinstance(node, ast.Call):
        return _all_same_after(node.args, name)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        by = node.right
        if isinstance(by, ast.Constant) and type(by.value) is int and by.value > 0:
            inside = _same_remainder_after(node.left, name)
            return None if inside is None else math.lcm(by.value, inside)
    return _all_same_after([child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)], name)


def _all_same_after(nodes: Sequence[ast.AST], name: str) -> int | None:
    after = [_same_after(node, name) for node in nodes]
    return None if any(one is None for one in after) else math.lcm(1, *(one for one in after if one is not None))


def _same_remainder_after(node: ast.AST, name: str) -> int | None:
    """How far on, besides the divisor, ``node`` always leaves the same remainder: it has to be whole numbers, the name
    and remainders, added, taken away and multiplied. A half of the name leaves the same one only twice as far on."""
    if isinstance(node, ast.Name):
        return 1 if node.id == name else None
    if isinstance(node, ast.Constant):
        return 1 if type(node.value) is int else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _same_remainder_after(node.operand, name)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _same_after(node, name)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left, right = _same_remainder_after(node.left, name), _same_remainder_after(node.right, name)
        return None if left is None or right is None else math.lcm(left, right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        power = node.right
        if isinstance(power, ast.Constant) and type(power.value) is int and power.value >= 0:
            return _same_remainder_after(node.left, name)
    return None


def _is_a_rule(node: ast.AST) -> bool:
    """Whether ``node`` is true or false of a number. A remainder by itself is a number, and what it would be taken to
    say of one is a guess."""
    if isinstance(node, ast.BoolOp):
        return all(_is_a_rule(value) for value in node.values)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, ast.Not) and _is_a_rule(node.operand)
    return isinstance(node, ast.Compare)


def how_many_fit(rule: str, name: str, first: int, last: int) -> tuple[int, int]:
    """How many whole numbers from ``first`` to ``last`` fit ``rule``, and how far on it repeats, 0 where they were all
    gone through. ``rule`` is written of ``name`` as core/reasoning/mechanisms.py reads it: n % 3 == 0 and n % 5 != 0"""
    from core.reasoning.mechanisms import holds

    tree = ast.parse(rule.strip(), mode="eval").body
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    if not _is_a_rule(tree) or {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and id(node) not in called} != {name}:
        raise ValueError("not a rule about it alone")
    there_are = last - first + 1
    if there_are <= 0:
        raise ValueError("there are none to count")

    def fitting(how_many: int, start: int = first) -> int:
        return sum(1 for n in range(start, start + how_many) if holds(rule, {name: n}))

    repeats = _same_after(tree, name)
    if repeats is None or repeats >= there_are:
        return fitting(there_are), 0
    in_one, left_over = 0, there_are % repeats
    in_what_is_left = 0
    for place in range(repeats):
        fits = holds(rule, {name: first + place})
        in_one += fits
        in_what_is_left += fits and place < left_over
    # The stretch after the first, or as much of it as there is, is counted as well: it is what the rest rests on.
    again = min(repeats, there_are - repeats)
    if again == repeats and fitting(repeats, first + repeats) != in_one:
        raise ArithmeticError("the two ways of counting them disagree")
    return there_are // repeats * in_one + in_what_is_left, repeats


def _is_nowhere_nothing(below: Any, index: Any, first: int, last: int | None) -> bool:
    """Whether what a term is divided by is never nothing, from ``first`` to ``last``, or for ever."""
    import sympy as sp

    for factor in sp.Mul.make_args(sp.factor(below)):
        base = factor.base if factor.is_Pow else factor
        if not factor.has(index):
            if not (factor.is_number and factor.is_nonzero):
                return False
        elif factor.is_Pow and factor.exp.has(index):
            if not (base.is_number and base.is_positive):
                return False
        elif base.is_polynomial(index) and base.free_symbols == {index}:
            roots = [int(root) for root in sp.roots(sp.Poly(base, index), filter="Z")]
            if any(root >= first and (last is None or root <= last) for root in roots):
                return False
        else:
            return False
    return True


def sum_by_formula(expression: str, index: str, first: int, last: str) -> str:
    """What ``expression`` comes to, added up for every whole ``index`` from ``first`` to ``last``, a whole number or a
    name. ValueError where no formula was found, or none that could be proved."""
    import sympy as sp

    i, end = sp.Symbol(index, integer=True), sp.Symbol("end_of_the_sum", integer=True)
    term, upper = read_expression(expression), read_expression(last)
    if not isinstance(term, sp.Expr) or not isinstance(upper, sp.Expr):
        raise ValueError("not something that can be added up")
    # A decimal is held only so closely, and a formula made of one is not exact.
    if term.atoms(sp.Function, sp.Float) or term.has(sp.oo, sp.zoo, sp.nan) or sp.Symbol("end_of_the_sum") in term.free_symbols:
        raise ValueError("not something that can be added up by a formula here")
    if not (upper.is_Integer or (upper.is_Symbol and upper.name != index)):
        raise ValueError("not somewhere it ends")
    if upper.is_Integer and int(upper) < first:
        raise ValueError("there is nothing to add up")
    term = term.subs(sp.Symbol(index), i)
    if not _is_nowhere_nothing(sp.denom(sp.together(term)), i, first, int(upper) if upper.is_Integer else None):
        raise ValueError("it may be divided by nothing on the way")
    total = sp.summation(term, (i, first, end))
    if total.has(sp.Sum, sp.Piecewise) or total.atoms(sp.Function):
        raise ValueError("no formula was found")
    steps = sp.simplify(total - total.subs(end, end - 1) - term.subs(i, end))
    starts = sp.simplify(total.subs(end, first) - term.subs(i, first))
    if steps != 0 or starts != 0:
        raise ValueError("the formula found could not be proved")
    # Read again with where it ends put in, so that how large it may come to is bounded as it is for anything read.
    formula = str(sp.factor(total) if upper.is_Symbol else total)
    return str(read_expression(formula.replace("end_of_the_sum", f"({upper})")))
