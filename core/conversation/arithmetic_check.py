"""core/conversation/arithmetic_check.py — the answer this runtime can check itself.

Extracted from ``response_reliability.py``, where it did not belong.

That module's job — and the job the lexical-debt ratchet watches it for — is
deciding what Aura may SAY. This code does something different in kind: it
reads the arithmetic a person asked for, computes the answer, and hands back a
number. It bans no phrase and suppresses no reply. It is the clearest example
of what that module's own docstring calls the checks that are "genuinely
causal — the arithmetic check recomputes the sum".

Living in the watched file, seventeen compiled patterns of arithmetic PARSING
were counted as output-filter debt, so a legitimate natural-language number
parser pushed a gate red that exists to catch phrase-banning. Deleting working
arithmetic to satisfy that count would have been optimising the measure
instead of the thing. Moving it puts it where it belongs and lets the ratchet
measure what it claims to.

Why the parser is this elaborate:

LIVE DEFECT, 2026-08-10. "what is 7919 times 6421? just the number." came back
50864799; the product is 50847899. The deterministic verifier that exists to
catch exactly this returned None, because the question pattern wanted a
lead-in verb AND symbol operators. It computed nothing for "times", nothing
for "multiply 7919 by 6421", and nothing for a bare "2+2" — so the check that
knows the right answer never ran, on any phrasing a person actually uses.

Bounded on purpose. Evaluation is an AST walk over a whitelisted node set, not
``eval``; exponents are capped; division by zero and non-finite results return
None. A wrong "computed" value injected as authoritative is worse than none,
so intent is required before anything is computed — numbers with operators
between them also appear in version strings, dates and ranges.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation

from core.conversation.computable_math import (
    computable_result,
    evaluate_closed_arithmetic,
    operation_outside as _operation_outside,
)
from typing import Any

ArithmeticResult = int | float

__all__ = [
    "ARITHMETIC_NUMBER_RE",
    "ArithmeticResult",
    "arithmetic_answer_matches",
    "requested_arithmetic_provenance",
    "requested_arithmetic_result",
]


ARITHMETIC_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

#: "multiply 7919 by 6421", "add 12 and 30" — the operator leads the operands.
_PREFIX_OPERATION_RES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bmultiply\s+([\d,.]+)\s+(?:by|and|with)\s+([\d,.]+)", re.IGNORECASE
        ),
        "*",
    ),
    (re.compile(r"\badd\s+([\d,.]+)\s+(?:to|and)\s+([\d,.]+)", re.IGNORECASE), "+"),
    (
        re.compile(r"\bdivide\s+([\d,.]+)\s+by\s+([\d,.]+)", re.IGNORECASE),
        "/",
    ),
    (
        re.compile(r"\bsubtract\s+([\d,.]+)\s+from\s+([\d,.]+)", re.IGNORECASE),
        "rsub",
    ),
)
# Word forms with exactly one mechanical answer. The bare-expression pattern
# covered 2 of the 8 math questions the 2026-07-25 probe actually asks; these
# two forms are the other computable ones. Everything left — rates, catch-up,
# pages-per-day — needs reasoning and is deliberately NOT claimed here.
_PERCENT_OF_RE = re.compile(
    r"what(?:'s| is)\s+([0-9]+(?:\.[0-9]+)?)\s*%\s+of\s+([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_POWER_RE = re.compile(
    r"what(?:'s| is)\s+([0-9]+)\s+to\s+the\s+([0-9]+)(?:st|nd|rd|th)?\s+power",
    re.IGNORECASE,
)
#: Rectangle area moved to computable_math as a self-checking form, where it
#: also answers "the area of a 3 by 4 rectangle" — the phrasing this pattern
#: refused, because it required the dimensions before the word "area".


def _resolve(text: str) -> tuple[ArithmeticResult, str] | None:
    """The answer and the name of the branch that produced it.

    One traversal serves both public entry points, so the account of the
    method cannot drift from the method.
    """

    # Named functions — factorials, primality, Fibonacci, roots, remainders,
    # gcd, binomials — are asked first because they are the narrower claim:
    # "how many digits are in 100 factorial" carries no operator for the
    # expression parser below, so it used to reach the model, which has no way
    # to know that the answer is 158.
    named = computable_result(text)
    if named is not None:
        return named.value, named.source

    match = _PERCENT_OF_RE.search(text)
    if match and _operation_outside(text, *match.span()) is None:
        try:
            return (
                float(match.group(1)) / 100.0 * float(match.group(2)),
                f"{__name__}._PERCENT_OF_RE",
            )
        # not a failure: a percentage that will not compute is not one this checks.
        except (ArithmeticError, ValueError):
            return None

    match = _POWER_RE.search(text)
    if match and _operation_outside(text, *match.span()) is None:
        try:
            base, exponent = int(match.group(1)), int(match.group(2))
        # not a failure: a value that is not a number is not one this can read.
        except ValueError:
            return None
        # Bounded: a runaway exponent must not become the check's own problem.
        if not (0 <= exponent <= 64) or abs(base) > 10_000:
            return None
        try:
            value = base**exponent
        # not a failure: a power out of range is not one this checks.
        except ArithmeticError:
            return None
        return value, f"{__name__}._POWER_RE"

    for pattern, operator in _PREFIX_OPERATION_RES:
        match = pattern.search(text)
        if match is None:
            continue
        if _operation_outside(text, *match.span()) is not None:
            return None
        left, right = match.groups()
        if operator == "rsub":
            left, operator, right = right, "-", left
        value = evaluate_closed_arithmetic(f"{left}{operator}{right}")
        if value is not None:
            return value, f"{evaluate_closed_arithmetic.__module__}.{evaluate_closed_arithmetic.__name__}"
    return None


def requested_arithmetic_result(user_message: Any) -> ArithmeticResult | None:
    """The single correct answer to a computable arithmetic question, if any."""
    from core.conversation.supporting_evidence import supporting_reply_evidence

    request = str(user_message or "")
    if supporting_reply_evidence(request, producer="rational_arithmetic"):
        return None
    resolved = _resolve(request)
    return resolved[0] if resolved is not None else None


def requested_arithmetic_provenance(user_message: Any) -> str | None:
    """What actually computed the answer, named so she can say it.

    A correct number with no account of its own mechanism gets an invented
    one: asked how she reversed a string she reported "a model capability",
    about a Python slice.
    """
    resolved = _resolve(str(user_message or ""))
    if resolved is None:
        return None
    return f"computed by {resolved[1]}, run as Python, not generated"


def arithmetic_answer_matches(expected: ArithmeticResult, candidate: Any) -> bool:
    """Compare exact integers exactly and decimal results with bounded tolerance."""

    token = str(candidate or "").strip().replace(",", "")
    if not ARITHMETIC_NUMBER_RE.fullmatch(token):
        return False
    if isinstance(expected, int):
        try:
            return Decimal(token) == Decimal(expected)
        # not a failure: a value that is not a number is not one this can read.
        except InvalidOperation:
            return False
    try:
        value = float(token)
    # not a failure: a value that is not a number is not one this can read.
    except (OverflowError, ValueError):
        return False
    if not math.isfinite(value):
        return False
    return math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-6)


def capability_vocabulary() -> tuple[str, ...]:
    """The words this reader answers to, from the forms behind it.

    It evaluates plain expressions and delegates the named forms — factorial,
    gcd, roots — to computable_math, so its vocabulary is that module's plus
    the arithmetic words a person writes in a sentence.
    """
    from core.conversation.computable_math import (
        capability_vocabulary as math_vocabulary,
    )

    return math_vocabulary() + (
        "arithmetic",
        "calculate",
        "compute",
        "add",
        "subtract",
        "multiply",
        "divide",
        "sum",
        "product",
        "percent",
        "what is 47 * 89",
    )
