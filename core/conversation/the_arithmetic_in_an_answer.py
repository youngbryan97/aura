"""The sums an answer does on its own numbers, recomputed.

``arithmetic_check`` recomputes the arithmetic a PERSON asked for — "what is
7919 times 6421" — and serves the computed value. That covers the question and
not the answer: the sums Aura performs inside a worked reply have never been
checked by anything.

LIVE, 2026-09-08. Asked for the daylight lost at 45°N between the solstice and
the equinox, she wrote the hour-angle formula correctly and then read the wrong
number off it three times running — 15h02m, 15h08m, 15h10m, where the formula
she had just stated gives 15h26m. One of those runs subtracted correctly from a
wrong input; another subtracted 926 − 720 and announced 105.

This never rejects a reply and never rewrites one. It recomputes the steps the
reply states, and hands back the ones that do not hold so the delivery can say
so in a line of its own. A wrong sum inside a good answer is worth a sentence,
not a refusal — and Bryan asked for exactly that: "shouldnt reject the whole
response ever."

Deliberately narrow. It checks arithmetic the reply spells out with both
operands and a result, in the units it spelled them out in. It does not check
a physical claim ("day length at 45°N is 15h10m"), because recomputing that
means owning a model of the world, and a checker that guesses is worse than
the error it is guessing about.
"""

from __future__ import annotations

import re
from fractions import Fraction
from itertools import pairwise
from typing import NamedTuple

#: `926 - 720 = 206`, `15.43 x 60 = 926`, `2 x 115.7 / 15 = 15.43`.
#:
#: The WHOLE expression, however many operands it has, and then the result.
#: A two-operand pattern read `115.7/15` out of `2 x 115.7/15 = 15.4` and
#: reported that a correct line was wrong by a factor of two — which is worse
#: than not checking, because a checker that fires on good arithmetic teaches
#: everyone to ignore it.
#: A comma belongs to a number between its thousands, so "0, 2 = 2" lists two things. An x is a times sign before a number,
#: and a letter in "2x - 5 = 1".
_AN_OPERAND = r"-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"
_AN_OPERATOR = r"(?:[-+*/×÷−–]|x(?=\s*\d))"
#: What says the number before it goes on: "6 1/3", "6½".
_GOES_ON = r"(?:,?\d|[ \t]+\d+[ \t]*/[ \t]*\d|[¼-¾⅐-⅞])"
_A_STATED_SUM = re.compile(
    r"(?<![\w.,])"
    rf"({_AN_OPERAND}(?:\s*{_AN_OPERATOR}\s*{_AN_OPERAND})+)\s*"
    r"(?:=|is|gives|comes to|equals|→|->)\s*"
    r"(?:about\s+|roughly\s+|approximately\s+|~\s*|≈\s*)?"
    rf"({_AN_OPERAND})(?!{_GOES_ON})(?![\d.]*(?:\s*{_AN_OPERATOR}\s*\d|\s*(?:\^|\*\*|[·⋅])|[²³¹⁰⁴-⁹(]))",
    re.IGNORECASE,
)

# A written equality may end in another arithmetic term, including a
# fraction. Read the entire chain before comparing any adjacent pair.
_EQUALITY_TERM = rf"{_AN_OPERAND}(?:[ \t]*{_AN_OPERATOR}[ \t]*{_AN_OPERAND})*"
_EQUALITY_CHAIN = re.compile(
    rf"(?<![\w.,])({_EQUALITY_TERM}(?:[ \t]*=[ \t]*{_EQUALITY_TERM})+)(?!{_GOES_ON})(?![\w.,/%]|[ \t]*[=+*/^×÷−–])",
    re.IGNORECASE,
)

#: What a sum is the tail of when it opens partway through a longer expression:
#: `2^61 - 1 = 2305843009213693951` is not `61 - 1`, and `10 / (2 + 3) * 4 - 1 = 7`
#: is not `4 - 1`. LIVE 18 November 2026: a correct 2^61 - 1 was served with a note
#: that it comes to 60. An operator opening its line is a list bullet, so something
#: has to stand before it.
_THE_EXPRESSION_BEGAN_EARLIER = re.compile(
    rf"(?:\S[ \t]*(?:{_AN_OPERATOR}|[*·⋅])|[\^)\]])[ \t]*\Z",
    re.IGNORECASE,
)

#: An expression this will evaluate: digits, the four operations, spaces.
#: Nothing else is admitted, so nothing else can be executed.
_ONLY_ARITHMETIC = re.compile(r"\A[\d\s.+*/x×÷−–()-]+\Z")


_EMPHASIZED_NUMBER = re.compile(
    rf"(?<![\w*])(?P<mark>\*\*|__){_AN_OPERAND}(?:[ \t]+[^\W\d_]+){{0,3}}(?P=mark)",
)
_TRAILING_ASIDE = re.compile(
    r"(?<=\d)[ \t]+\((?P<label>[^\W\d_]{2,}(?:[ \t]+[^\W\d_]+){0,5})\)(?=[ \t]*=)",
)


def _arithmetic_surface(body: str) -> str:
    """Read numeric emphasis and parenthetical labels without altering the reply."""
    from core.conversation.request_coverage import markdown_fences

    # Keep line positions and keep separate pieces of text from fusing into a sum.
    lines = list(body)
    for block in markdown_fences(body):
        lines[block.start:block.end] = ["\n" if char == "\n" else " " for char in body[block.start:block.end]]
    body = "".join(lines)
    body = _EMPHASIZED_NUMBER.sub(lambda match: "  " + match[0][2:-2] + "  ", body)

    if "(" in body:
        from core.engineering.units import DimensionError, rational_unit_scale

        def aside(match: re.Match[str]) -> str:
            # A parenthesis that may specify units is part of the measurement.
            for name in match["label"].split():
                try:
                    rational_unit_scale(name)
                except (DimensionError, KeyError):
                    continue
                return match[0]
            return " " * len(match[0])

        body = _TRAILING_ASIDE.sub(aside, body)
    return body

#: `15 h 10 m`, `15 hours 10 minutes`, `12h 0m`, `3h 8m`.
_A_DURATION = re.compile(
    r"(?<![\w.])(\d{1,3})\s*(?:h|hr|hrs|hour|hours)\s*"
    r"(?:and\s*)?(\d{1,2})?\s*(?:m|min|mins|minute|minutes)?(?![\w.])",
    re.IGNORECASE,
)

#: `15h 10m - 12h 0m = 3h 10m`, written across the units.
_A_DURATION_SUM = re.compile(
    r"(\d{1,3}\s*(?:h|hr|hrs|hour|hours)[^=\n]{0,24}?)"
    r"\s*(?:-|−|–|minus|less)\s*"
    r"(\d{1,3}\s*(?:h|hr|hrs|hour|hours)[^=\n]{0,24}?)"
    r"\s*(?:=|is|gives|comes to|equals|→|->)\s*"
    r"(?:about\s+|roughly\s+|approximately\s+|~\s*|≈\s*)?"
    r"(\d{1,3}\s*(?:h|hr|hrs|hour|hours)[^.\n]{0,24}|\d[\d,]*(?:\.\d+)?\s*(?:minutes|mins|min))",
    re.IGNORECASE,
)

#: How the reply writes an operator, and what Python calls it.
_AS_PYTHON_WRITES_IT = {"x": "*", "×": "*", "÷": "/", "−": "-", "–": "-"}

#: How far a stated result may sit from the computed one before it is wrong.
#: A reply that says "roughly" has said it is rounding; one that does not has
#: still rounded its own intermediate values, so the floor is not zero.
_CLOSE_ENOUGH = Fraction(1, 200)
_CLOSE_ENOUGH_WHEN_HEDGED = Fraction(1, 20)
_A_HEDGE = re.compile(
    r"\b(?:roughly|approximately|about|around|circa|order of|ballpark)\b|~|≈",
    re.IGNORECASE,
)


class ASumThatDoesNotHold(NamedTuple):
    stated: str
    expected: str
    said: str


def _as_number(text: str) -> float | None:
    try:
        return float(str(text).replace(",", "").strip())
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        return None


def _as_minutes(text: str) -> float | None:
    plain = _as_number(re.sub(r"[^\d.,-]", "", str(text))) if "h" not in str(text).lower() else None
    if plain is not None and re.search(r"\b(?:minutes|mins|min)\b", str(text), re.I):
        return plain
    match = _A_DURATION.search(str(text))
    if not match:
        return None
    hours = _as_number(match.group(1))
    minutes = _as_number(match.group(2)) if match.group(2) else 0.0
    if hours is None:
        return None
    return hours * 60.0 + (minutes or 0.0)


def _value_of(expression: str) -> Fraction | None:
    """Work out a bounded expression using the shared exact arithmetic reader."""
    from core.reasoning.mechanisms import evaluate_numeric_term

    plain = expression.replace(",", "").translate(str.maketrans(_AS_PYTHON_WRITES_IT)).strip()
    if not _ONLY_ARITHMETIC.fullmatch(plain):
        return None
    try:
        return evaluate_numeric_term(plain)
    except (ArithmeticError, SyntaxError, ValueError, RecursionError):
        return None


def _is_wrong(expected: float | Fraction, said: float | Fraction, *, hedged: bool) -> bool:
    if (not hedged and isinstance(expected, Fraction) and isinstance(said, Fraction)
            and expected.denominator == said.denominator == 1):
        return expected != said
    scale = max(abs(expected), abs(said), 1)
    tolerance = (_CLOSE_ENOUGH_WHEN_HEDGED if hedged else _CLOSE_ENOUGH) * scale
    return abs(expected - said) > tolerance


def _pretty(value: float | Fraction) -> str:
    if isinstance(value, Fraction) and value.denominator == 1:
        return f"{value.numerator:,}"
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.4g}"


#: An array inside a formula: its cells stand side by side and make no sum.
_AN_ARRAY = re.compile(r"\\begin\{([A-Za-z]+\*?)\}(?:(?!\\begin\{)[^=])*?\\end\{\1\}")
_SETS_LINES_OUT = re.compile(r"\\(?:begin|end)\{[A-Za-z]+\*?\}(?:\{[^{}]*\})?")
#: Where a line of a formula breaks off to go on under it, and how it opens where it is what goes on.
_AN_OPERATION = r"(?:[-+*/×÷−–·⋅]|\\(?:cdot|times|div|pm|mp)(?![A-Za-z]))"
_OPENS_ON_AN_OPERATION = re.compile(rf"\s*(?:\\(?:q?quad|[ ,;:!])\s*)*{_AN_OPERATION}")
_ENDS_ON_AN_OPERATION = re.compile(rf"{_AN_OPERATION}\s*\Z")
#: Two numbers with only room between them are two things: "84 = 2^2 \\cdot 21 \\ \\ 144 = ...".
_SIDE_BY_SIDE = re.compile(r"\d(?:\\(?:q?quad|[ ,;:!])|[\s~])+\d")
#: What makes a side something other than a sum: a sign the question gives a meaning of its own ("5 \\ast 2 = 3(5) + 4(2)",
#: "6 \\& 3"), a dollar with no amount at it, a box round the end of a number.
_NO_SUM = re.compile(r"\*|\\ast(?![A-Za-z])|\\[&#]|\\\$(?![\d.])|\d\\boxed")
#: Room that parts two statements on one line: "20/2 = 10 \\qquad 10/2 = 5".
_ROOM_BETWEEN = re.compile(rf"(?<=[^\s=&])\s*(?:\\q?quad\s*)+(?!\s*(?:=|\Z|&|{_AN_OPERATION}))")
_A_MIXED_NUMBER = re.compile(r"(?<![\d.}])(\d+)\s*(\\[dt]?frac\s*(?:\d\s*\d|\{\d+\}\s*\{\d+\}))")


def _side(written: str) -> Fraction | None:
    """What one whole side of an equation comes to, or None where any of it is something other than arithmetic."""
    from core.reasoning.mathematics_as_written import TEX, typed

    if _NO_SUM.search(written) or _SIDE_BY_SIDE.search(written):
        return None
    try:
        plain = typed(_A_MIXED_NUMBER.sub(r"(\1+\2)", written.replace("\\boxed", " ")), reading=TEX)
    except (ValueError, IndexError, RecursionError):
        return None
    return None if re.search(r"[A-Za-z,]", plain) else _value_of(plain)


def _statements(shown: str) -> list[list[str]]:
    """The equations of a formula, each as its sides. A line that opens on "=" goes on from the last side of the line above.
    A side that starts on another line, or goes on under its own, is left empty: a part of a side is not what the side says."""
    # An array is a thing no side can hold and still be a sum.
    lines = re.split(r"\\\\(?:\[[^\]]*\])?", _SETS_LINES_OUT.sub(" ", _AN_ARRAY.sub(r"\\array ", shown)))
    # "&" lines the lines up where it opens one or stands at a relation. Anywhere else it parts the cells of a table.
    lines = [re.sub(r"(?<!\\)&", r"\\array ", re.sub(r"\A[\s&]*|(?<!\\)&\s*(?==)|(?<==)\s*&", " ", line)) for line in lines]
    found: list[list[str]] = []
    above = ""
    for at, line in enumerate(lines):
        under = next((one for one in lines[at + 1:] if one.strip()), "")
        parts = _ROOM_BETWEEN.split(line)
        for number, part in enumerate(parts):
            sides = part.split("=")
            if at and not number and _OPENS_ON_AN_OPERATION.match(sides[0]):
                sides[0] = ""
            if part is parts[-1] and (_OPENS_ON_AN_OPERATION.match(under) or _ENDS_ON_AN_OPERATION.search(part)):
                sides[-1] = ""
            if at and not number and len(sides) > 1 and not sides[0].strip():
                sides[0] = above
            above = sides[-1] if part is parts[-1] and line.strip() else above
            # "This gives 0 = 8, so there is none": two numbers and nothing worked out between them.
            if len(sides) > 2 or any(re.search(r"\d.*\D.*\d", re.sub(r"[\d.,]*\d", "1", side)) for side in sides):
                found.append([side.strip().rstrip(",.;\\ ") for side in sides])
    return found


def _check_marked_maths(body: str) -> tuple[str, list[ASumThatDoesNotHold]]:
    """The sums stated in formulas, each side read whole or not at all, and the text with the formulas blanked out.

    Before MATH-500, 24 December 2026: 181 of 7,500 published solutions were served with a line saying that a step of theirs
    did not hold, nearly all of them for a piece of a formula. "72\\cdot 2 + 6 = 150" was read from its 2, a column of a matrix
    as a sum, and "2x - 5 = 1" as two times minus five.
    """
    from core.conversation.escaped_controls import maths_blocks

    plain = list(body)
    wrong = []
    for start, end in maths_blocks(body):
        plain[start:end] = ["\n" if char == "\n" else " " for char in body[start:end]]
        line_start = body.rfind("\n", 0, start) + 1
        hedged = bool(_A_HEDGE.search(body, line_start, end))
        shown = re.sub(r"\A(?:\$\$?|\\[(\[])|(?:\$\$?|\\[)\]])\Z", "", body[start:end])
        for sides in _statements(shown):
            if len("=".join(sides)) > 2048 or re.search(r"[<>!]\Z|\\[pm]m\b|±|∓", "=".join(sides)):
                continue
            values = [_side(side) for side in sides]
            for (left, expected), (right, said) in pairwise(zip(sides, values, strict=True)):
                if expected is None or said is None or not _is_wrong(expected, said, hedged=hedged):
                    continue
                # A hundred times over is another unit: "0.4 = 40\\%", "3/5 = 60 percent", "$30.96 - $29.97 = 99$ cents".
                if not (_is_wrong(expected * 100, said, hedged=hedged) and _is_wrong(expected, said * 100, hedged=hedged)):
                    continue
                wrong.append(ASumThatDoesNotHold(f"{left} = {right}", _pretty(expected), _pretty(said)))
    return "".join(plain), wrong


def sums_that_do_not_hold(text: object) -> tuple[ASumThatDoesNotHold, ...]:
    """Every arithmetic step this reply states that its own numbers refute."""

    body = str(text or "")
    if not body.strip():
        return ()
    body = _arithmetic_surface(body)
    body, wrong = _check_marked_maths(body)

    for chain in _EQUALITY_CHAIN.finditer(body):
        sides = [term.strip() for term in chain[0].split("=")]
        if len(sides) < 3 and not any(operator in sides[-1] for operator in ("/", "÷")):
            continue  # The ordinary one-result reader owns this statement.
        line_start = body.rfind("\n", 0, chain.start()) + 1
        if _THE_EXPRESSION_BEGAN_EARLIER.search(body, line_start, chain.start()):
            continue
        values = [_value_of(term) for term in sides]
        if any(value is None for value in values):
            continue
        hedged = bool(_A_HEDGE.search(body, line_start, chain.end()))
        for (left, expected), (right, said) in pairwise(zip(sides, values, strict=True)):
            if expected is None or said is None:
                continue
            exact = not hedged and "." not in left + right
            if (expected != said if exact else _is_wrong(expected, said, hedged=hedged)):
                wrong.append(ASumThatDoesNotHold(f"{left} = {right}", str(expected), str(said)))

    for match in _A_STATED_SUM.finditer(body):
        expression, said_text = match.groups()
        line_start = body.rfind("\n", 0, match.start()) + 1
        if _THE_EXPRESSION_BEGAN_EARLIER.search(body, line_start, match.start()):
            continue
        expected = _value_of(expression)
        if expected is None or (body[match.end():match.end() + 1] == "%" and "%" not in expression):
            continue
        try:
            said = Fraction(said_text.replace(",", ""))
        except ValueError:
            continue
        hedged = bool(_A_HEDGE.search(body, line_start, match.end()))
        if _is_wrong(expected, said, hedged=hedged):
            wrong.append(
                ASumThatDoesNotHold(
                    stated=" ".join(match.group(0).split()),
                    expected=_pretty(expected),
                    said=_pretty(said),
                )
            )

    for match in _A_DURATION_SUM.finditer(body):
        first, second, said_text = match.groups()
        a, b, said = _as_minutes(first), _as_minutes(second), _as_minutes(said_text)
        if a is None or b is None or said is None:
            continue
        expected = a - b
        hedged = bool(_A_HEDGE.search(body, body.rfind("\n", 0, match.start()) + 1, match.end()))
        if _is_wrong(expected, said, hedged=hedged):
            wrong.append(
                ASumThatDoesNotHold(
                    stated=match.group(0).strip(),
                    expected=f"{_pretty(expected)} minutes",
                    said=f"{_pretty(said)} minutes",
                )
            )

    # One line, not a list of twenty: a reply that restates the same step in
    # three notations should be reported once.
    seen: set[tuple[str, str]] = set()
    unique: list[ASumThatDoesNotHold] = []
    for item in wrong:
        key = (item.expected, item.said)
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return tuple(unique)


def a_note_about_the_arithmetic(text: object) -> str:
    """One sentence naming the steps that do not hold, or empty when they do.

    Appended to a reply; never a replacement for one.
    """

    wrong = sums_that_do_not_hold(text)
    if not wrong:
        return ""
    if len(wrong) == 1:
        one = wrong[0]
        return (
            f"Checking my own arithmetic: “{one.stated}” does not hold — "
            f"that comes to {one.expected}, not {one.said}."
        )
    steps = "; ".join(f"“{item.stated}” comes to {item.expected}" for item in wrong[:3])
    return f"Checking my own arithmetic, {len(wrong)} steps do not hold: {steps}."
