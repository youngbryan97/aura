"""Read complete written integer divisibility propositions for the Floor."""
from __future__ import annotations

import re
from typing import Any

from core.cognition.the_floor_she_stands_on import written_down
from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression


# Claim-parsing patterns for the response lane. Each maps natural-language phrasing
# to an exact integer-divisibility/congruence check.
_CLAIM_PATTERNS = (
    # "n^5 - n is divisible by 30" / "n**3 - n divisible by 6"
    ("expr_div_m", re.compile(
        r"(?P<expr>[-+*/^()0-9n\s*]+?)\s*(?:is\s+)?divisible\s+by\s+(?P<m>\d+)", re.I)),
    # "30 divides n^5 - n"
    ("m_div_expr", re.compile(
        r"(?P<m>\d+)\s+divides\s+(?P<expr>[-+*/^()0-9n\s*]+)", re.I)),
    # "n^5 ≡ n (mod 30)" / "n**5 congruent to n mod 30"
    ("congruence", re.compile(
        r"n\s*\^?\*?\*?\s*(?P<k>\d+)\s*(?:≡|=|congruent\s+to)\s*n\s*\(?\s*mod\s*(?P<m>\d+)\)?", re.I)),
)


def parse_integer_divisibility(text: str) -> tuple[str, int, str, str] | None:
    """Read the whole statement before admitting a universal integer claim."""
    if len(text) > 4096:
        return None
    text = re.sub(r"^is\s+", "", text.strip().removesuffix("?").strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s+for\s+(?:all|every)\s+(?:integers?\s+)?n$", "", text, flags=re.IGNORECASE)
    for kind, pattern in _CLAIM_PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        try:
            if kind == "congruence":
                k = int(match.group("k"))
                m = int(match.group("m"))
                if m < 1:
                    return None
                expr = f"n**{k} - n"
                formal = f"(n**{k} - n) % {m} == 0  ∀ n"
                statement = f"For every integer n, n^{k} ≡ n (mod {m})."
                return expr, m, formal, statement
            expr = match.group("expr").strip()
            m = int(match.group("m"))
            if m < 1 or not re.search(r"n", expr):
                return None
            formal = f"({expr}) % {m} == 0  ∀ n"
            statement = f"For every integer n, {m} divides {expr}."
            return expr, m, formal, statement
        except ValueError:
            return None
    return None


def read_integer_divisibility(text: str) -> dict[str, Any] | None:
    question = integer_divisibility_question(text)
    if question is None:
        return None
    expression, divisor, scope = question
    program = compile_open_integer_expression(expression.replace("^", "**"), scope=scope)
    if program is None:
        return None
    return {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "divisibility", "variables": list(program.scope),
        "polynomial": written_down(program.code), "divisor": divisor,
    }}


# A fixed-divisor question must name both the formula and its integer axes.
# The whole utterance belongs to this form, including the scope at the end.
_FIXED_DIVISOR_FORM = re.compile(
    r"(?:what(?: is|'s)|find|compute|calculate)\s+(?:the\s+)?"
    r"(?:greatest common divisor|gcd)\s+of\s+all\s+values\s+of\s+"
    r"(?P<expression>.+?)\s+for\s+(?:all\s+)?integers?\s+(?P<axes>.+?)\s*[?.]?$",
    re.IGNORECASE,
)
_AXIS_SEPARATOR = r"\s*,\s*(?:and\s+)?|\s+and\s+"
_INTEGER_AXES = re.compile(rf"[^\W\d]\w*(?:(?:{_AXIS_SEPARATOR})[^\W\d]\w*)*", re.IGNORECASE)


_EXPRESSION = r"[-+*/^()%\w \t]+?"
_SCOPED_DIVISIBILITY_FORMS = (
    re.compile(rf"(?P<expression>{_EXPRESSION})\s+(?:is\s+)?divisible\s+by\s+(?P<divisor>[0-9]+)", re.I),
    re.compile(rf"(?P<divisor>[0-9]+)\s+divides\s+(?P<expression>{_EXPRESSION})", re.I),
)
_DECLARED_INTEGER_DOMAIN = re.compile(
    r"(?P<claim>.+?)\s+for\s+(?:all|every)\s+integers?\s+(?P<axes>.+)", re.I,
)


def _named_integer_axes(axes: str) -> tuple[str, ...] | None:
    if not _INTEGER_AXES.fullmatch(axes):
        return None
    scope = tuple(re.split(_AXIS_SEPARATOR, axes, flags=re.IGNORECASE))
    if len(scope) > 48 or len(scope) != len(set(scope)) or any(len(name) > 80 for name in scope):
        return None
    return scope


def integer_divisibility_question(text: str) -> tuple[str, int, tuple[str, ...]] | None:
    """Read a complete claim with either named integer axes or the legacy n domain."""
    if len(text) > 4096:
        return None
    body = text.strip().removesuffix("?").removesuffix(".").rstrip()
    body = re.sub(r"^is\s+", "", body, flags=re.IGNORECASE)
    domain = _DECLARED_INTEGER_DOMAIN.fullmatch(body)
    if domain is not None:
        scope = _named_integer_axes(domain["axes"].strip())
        if scope is None:
            return None
        for form in _SCOPED_DIVISIBILITY_FORMS:
            match = form.fullmatch(domain["claim"].strip())
            if match is not None:
                divisor = int(match["divisor"])
                return (match["expression"].strip(), divisor, scope) if divisor > 0 else None

    legacy = parse_integer_divisibility(text)
    if legacy is None:
        return None
    expression, divisor, _, _ = legacy
    return expression, divisor, ("n",)


def fixed_divisor_question(text: str) -> tuple[str, tuple[str, ...]] | None:
    """Bind a complete greatest-divisor question to a named integer product domain."""
    if len(text) > 4096 or not (match := _FIXED_DIVISOR_FORM.fullmatch(text.strip())):
        return None
    expression = match["expression"].strip()
    if expression.startswith("`") and expression.endswith("`"):
        expression = expression[1:-1].strip()
    scope = _named_integer_axes(match["axes"].strip())
    return (expression, scope) if scope is not None else None


def read_fixed_divisor_question(text: str) -> dict[str, Any] | None:
    reading = fixed_divisor_question(text)
    if reading is None:
        return None
    expression, scope = reading
    program = compile_open_integer_expression(expression.replace("^", "**"), scope=scope)
    if program is None:
        return None
    return {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "fixed_divisor", "variables": list(scope), "polynomial": written_down(program.code),
    }}
