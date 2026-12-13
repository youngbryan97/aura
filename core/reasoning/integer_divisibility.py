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
    parsed = parse_integer_divisibility(text)
    if parsed is None:
        return None
    expression, divisor, _, _ = parsed
    program = compile_open_integer_expression(expression.replace("^", "**"), scope=("n",))
    if program is None:
        return None
    return {"schema": "aura.floor_problem.v1", "problem": {
        "kind": "divisibility", "variables": list(program.scope),
        "polynomial": written_down(program.code), "divisor": divisor,
    }}
