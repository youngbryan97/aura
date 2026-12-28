"""The pieces that mathematics written in TeX is cut into, and what a letter in it stands for."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

_TOKEN = re.compile(r"\\(?:text|mbox|textrm|mathrm|textbf|mathbf|bold|boldsymbol|mathcal|operatorname\*?)\s*\{[^{}]*\}"
                    r"|\d{1,3}(?:(?:,|\{,\}|,\\!|\\,)\d{3})+(?!\d)(?:\.\d+)?|\d*\.\d+|\d+\.(?=\\overline)|\d+|\\[A-Za-z]+|\\.|\s+|.", re.DOTALL)
_SPACE = {"\\,", "\\;", "\\:", "\\!", "\\ ", "\\quad", "\\qquad", "\\displaystyle", "\\textstyle", "\\limits", "\\left", "\\right", "\\big", "\\Big", "\\bigg", "\\Bigg",
          "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\biggl", "\\biggr", "\\$", "~", "&", "\\nonumber", "\\hspace", "\\dfrac@"}
#: The most digits a power is written out to.
_WRITTEN_OUT = 5000
_TERMS = 20_000


class NotReadError(ValueError):
    """The marks do not fit the grammar, or stand for something that is not known here."""


class ArraySumError(NotReadError):
    """One summand forces an array shape the other operands lack."""


@dataclass(frozen=True, slots=True)
class Named:
    """A name in capitals or with a mark over it that stands for a thing of geometry: "AB", "\\angle ABC"."""

    kind: str
    letters: str


_GREEK = frozenset(("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "phi", "varphi", "chi", "psi", "omega"))


def functions_named_in(text: str) -> frozenset[str]:
    """The letters a text uses for functions: one it defines by "f(x) =", one with a mark for its inverse, and f, g and h before a bracket."""
    found = {one[1] for one in re.finditer(r"(?<![A-Za-z\\])([A-Za-z])\s*(?:\^\{-1\})?\s*\(\s*[a-z](?:\s*,\s*[a-z])*\s*\)\s*=", text)}
    found |= {one[1] for one in re.finditer(r"(?<![A-Za-z\\])([fghFGH])\s*(?:\^\{?-?1?\}?)?\s*\(", text)}
    # A letter of the Greek alphabet is one only where the text defines it: "\\delta(x) = 3x + 8".
    found |= {one[1] for one in re.finditer(r"\\([a-z]+)\s*\(\s*[a-z]\s*\)\s*=", text) if one[1] in _GREEK}
    return frozenset(found)


def _pow(base: Any, exponent: Any) -> Any:
    import math

    import sympy as sp

    if base.is_Rational and exponent.is_Integer and base not in (0, 1, -1):
        size = max(abs(base.p), base.q)
        if abs(int(exponent)) * math.log10(size) > _WRITTEN_OUT:
            return sp.Pow(base, exponent, evaluate=False)
    if base.is_number and exponent.is_number and exponent.has(sp.Pow) and not exponent.is_Rational:
        return sp.Pow(base, exponent, evaluate=False)
    if base.is_number and base.is_negative and exponent.is_Rational and exponent.q > 1 and exponent.q % 2:
        # (-27)^{5/3} is the fifth power of the cube root of -27, which is -3.
        return sp.real_root(base, exponent.q) ** exponent.p
    return base ** exponent


def _split(text: str) -> list[str]:
    return [one for one in _TOKEN.findall(text) if not one.isspace() and one not in _SPACE]


def ratio_coordinates(tokens: list[str]) -> tuple[list[list[str]], int]:
    """Split only at coordinate boundaries, leaving grouped expressions intact."""
    current: list[list[str]] = [[]]
    closing = {"(": ")", "[": "]", "{": "}", "\\{": "\\}", "\\langle": "\\rangle", "\\lbrace": "\\rbrace"}
    stack: list[str] = []
    end = 0
    for token in tokens:
        if not stack:
            if token in (",", ";", ".", "\\\\", "=") or token in closing.values() or token.startswith(("\\text", "\\mbox")):
                break
            if token in (":", "\\colon"):
                current.append([])
                end += 1
                continue
        if token in closing:
            stack.append(closing[token])
        elif stack and token == stack[-1]:
            stack.pop()
        current[-1].append(token)
        end += 1
    return current, end


def proportion_layout(tokens: list[str]) -> tuple[list[list[str]], list[list[str]], int] | None:
    """Identify a proportion before a colon can be treated as scalar division."""
    left, at = ratio_coordinates(tokens)
    if at == len(tokens) or tokens[at] != "=":
        return None
    right, width = ratio_coordinates(tokens[at + 1:])
    if min(len(left), len(right)) >= 2 or max(len(left), len(right)) >= 3:
        return left, right, at + 1 + width
    return None


def _related(relation: Any, one: Any, other: Any) -> Any:
    import sympy as sp

    if isinstance(one, sp.MatrixBase) or isinstance(other, sp.MatrixBase):
        from core.reasoning.matrix_conditions import matrix_condition

        rows = matrix_condition("equal", one, other) if relation is sp.Eq else None
        if rows is None:
            raise NotReadError("matrix comparison needs two equal-shaped arrays")
        return rows
    if isinstance(one, (tuple, Named)) or isinstance(other, (tuple, Named)) \
            or getattr(one, "is_set", False) or getattr(other, "is_set", False):
        return "is", one, other
    try:
        return relation(one, other, evaluate=False)
    except TypeError as why:
        raise NotReadError("two things that are not compared") from why


def _base_of(written: str) -> int | None:
    from core.utils.english_cardinals import read_spoken_integer

    word = re.sub(r"\\(?:text|mbox|mathrm|textrm)\s*\{|\}|[{}\s]", "", written).lower()
    base = int(word) if word.isdigit() else read_spoken_integer(word)
    return base if base is not None and 2 <= base <= 36 else None


def _gone_on(inside: Sequence[Any], many: int) -> list[Any]:
    import sympy as sp

    if many < 2 or len(inside) != many + 1:
        raise NotReadError("too little is written to go on from")
    step = inside[1] - inside[0]
    count = sp.simplify((inside[-1] - inside[0]) / step + 1) if step != 0 else sp.S.NaN
    if not count.is_Integer or not many < count <= _TERMS or any(inside[k + 1] - inside[k] != step for k in range(many - 1)):
        raise NotReadError("what is listed does not go on evenly")
    return [inside[0] + step * at for at in range(int(count))]
