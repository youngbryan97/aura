"""Check whether the operation announced in prose is present on the page.

Only a fully consumed calculation or a local step in displaying algebra
can qualify. A nearby equality says nothing about an act outside the reply.
"""
from __future__ import annotations

import operator
import re
import unicodedata
from fractions import Fraction

from core.language.typography import fold_typography

_NUMBER = r"[+-]?\d{1,48}(?:[./]\d{1,48})?"
_STEP = re.compile(
    rf"(?:(?P<add>add(?:ing)?)|(?P<subtract>subtract(?:ing)?)|"
    rf"(?P<multiply>multiply(?:ing)? by)|(?P<divide>divid(?:e|ing) by)) (?P<operand>{_NUMBER})", re.I,
)
_CALCULATE = re.compile(r"(?:comput(?:e|ing)|calculat(?:e|ing)) the (sum|difference|product|quotient)", re.I)
_EQUATION = re.compile(rf"({_NUMBER})\s*([-+*/])\s*({_NUMBER})\s*=\s*({_NUMBER})")
_OPERATIONS = {
    "+": ("add", "sum", operator.add),
    "-": ("subtract", "difference", operator.sub),
    "*": ("multiply", "product", operator.mul),
    "/": ("divide", "quotient", operator.truediv),
}
_INTRO = re.compile(r"^(?:I(?:'ll| will| shall)|let me) ", re.I)


def _opening(text: str) -> str:
    plain = " ".join(fold_typography(text).strip(" \n*#_.:").split())
    return _INTRO.sub("", plain)


def checked_arithmetic_step(sentence: str) -> bool:
    opening, colon, work = sentence.partition(":")
    if not colon:
        return False
    step = _opening(opening)
    # Preserve multiplication. Only remove paired markup around a numeral.
    work = work.strip().removesuffix(".").strip()
    work = re.sub(rf"(\*\*|__|\x60|\$)({_NUMBER})\1", r"\2", work)
    work = work.translate(str.maketrans("−×÷", "-*/"))
    equation = _EQUATION.fullmatch(work)
    if not equation:
        return False
    left, symbol, right, result = equation.groups()
    name, noun, operation = _OPERATIONS[symbol]
    try:
        a, b = Fraction(left), Fraction(right)
        if operation(a, b) != Fraction(result):
            return False
        if calculated := _CALCULATE.fullmatch(step):
            return calculated[1].lower() == noun
        if action := _STEP.fullmatch(step):
            operand = Fraction(action["operand"])
            return bool(action[name]) and (operand == b or (symbol in "+*" and operand == a))
    except (ValueError, ZeroDivisionError):
        return False
    return False


def says_something_in_words(text: str) -> bool:
    """Whether ``text`` has a word in it. One letter is a quantity, and so are letters from outside the Latin alphabet, and
    "sin" and "log" are the names of functions. LIVE 23 December 2026: her grammar read the "sin" in an equation as something
    somebody does, and the equation was taken out of a worked answer as an announcement of work.
    """
    return any(all("LATIN" in unicodedata.name(letter, "") for letter in run) and not _names_a_function(run)
               for run in re.findall(r"[^\W\d_]{2,}", text))


def _names_a_function(word: str) -> bool:
    from sympy import functions

    return any(callable(getattr(functions, name, None)) for name in (word, word.capitalize()))


def introduces_equation(opening: str, equation: str) -> bool:
    """Display and substitution are local textual claims. This does not prove algebra."""
    from core.conversation.escaped_controls import drawn_maths_spans

    if "=" not in equation:
        return False
    spans = drawn_maths_spans(opening)
    for start, end in reversed(spans):
        opening = opening[:start] + "□" + opening[end:]
    step = _opening(opening)
    return bool(re.fullmatch(
        r"(?:(?:re)?writ(?:e|ing) (?:(?:both|the|these) )?equations?(?: in standard form)?(?: \(□\))?"
        r"|substitut(?:e|ing) □(?: back)? into (?:the )?equation(?: \d+)?"
        r"|set(?:ting)? them equal|us(?:e|ing) the order of operations)", step, re.I,
    ))
