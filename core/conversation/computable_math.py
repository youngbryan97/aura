"""Questions with one exact answer that Python can produce.

Aura has Python. When a question has a single mechanical answer, generating
prose about it is strictly worse than computing it: the model is guessing at
something the machine can know.

`arithmetic_check` already computes expressions — 7919 * 6367, 2^31 - 1, 15%
of 240 — after a live miss where "7919 times 6421" came back 50864799 for a
product of 50847899. The same argument covers the named functions that were
still going to the model: a factorial's digit count, a primality test, the nth
Fibonacci number, a square root, a remainder, a gcd, a binomial coefficient.
Each is exact, and each is exactly what a person asks a machine rather than
work out by hand.

Every form declares the questions it claims WITH their answers, so the
registry checks itself: a pattern that stops matching its own example, or
computes a different number for it, fails the suite rather than quietly
returning None and handing the turn back to the model.

Bounded on purpose. Each form caps its input where the computation stops being
instant — measured, not guessed, in the test beside it — because a checker
that hangs the turn it was meant to answer is a worse failure than not
answering. Out-of-range questions return None and the ordinary path handles
them.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from core.reasoning.mechanisms import evaluate_numeric_term

__all__ = [
    "operation_outside",
    "evaluate_closed_arithmetic",
    "complete_integer_arithmetic",
    "contains_arithmetic_notation",
    "COMPUTABLE_FORMS",
    "ComputedNumber",
    "computable_result",
    "is_prime_answer",
    "ComputableForm",
    "computable_answer",
    "form_failures",
]


@dataclass(frozen=True)
class ComputedNumber:
    """An exact number together with the code object that produced it."""

    value: int | float
    form: str
    module: str
    function: str

    @property
    def source(self) -> str:
        return f"{self.module}.{self.function}"

    def provenance(self) -> str:
        return (
            f"computed by {self.source} (form {self.form!r}), "
            "run as Python, not generated"
        )


@dataclass(frozen=True, slots=True)
class ComputableForm:
    """One shape of question, and the computation that answers it."""

    name: str
    pattern: re.Pattern[str]
    #: Takes the match, returns the exact answer, or None when out of bounds.
    compute: Callable[[re.Match[str]], int | float | None]
    #: Questions it MUST answer, with the answer it must give.
    examples: tuple[tuple[str, int | float], ...] = ()
    #: Questions it must NOT claim — usually a neighbour form's.
    counter_examples: tuple[str, ...] = field(default=())
    #: True when the form decides for itself what may follow its match.
    #:
    #: The unconsumed-step check below reads the ORIGINAL text around the
    #: span. ``_ArithmeticPattern`` matches a normalised copy in which the
    #: word operators have already become symbols, so its offsets do not
    #: point at the same characters and the check would refuse every
    #: question written in words. It runs that check itself, against the
    #: body it actually matched.
    guards_its_own_remainder: bool = False

    def failures(self) -> list[str]:
        found: list[str] = []
        for question, expected in self.examples:
            got = computable_answer(question)
            if got is None:
                found.append(f"{self.name}: computed nothing for {question!r}")
            elif got != expected:
                found.append(
                    f"{self.name}: {question!r} -> {got!r}, expected {expected!r}"
                )
        for question in self.counter_examples:
            match = self.pattern.search(question)
            if match is not None and self.compute(match) is not None:
                found.append(f"{self.name}: wrongly claimed {question!r}")
        return found


# ── bounds ───────────────────────────────────────────────────────────────────
#
# These cap the WORK. What can actually be served is capped separately by
# _renderable, since CPython refuses to write down an integer past
# sys.get_int_max_str_digits(). The test beside this file measures that every
# in-range question finishes inside a turn.
_MAX_FACTORIAL = 10_000
_MAX_FIBONACCI = 100_000
_MAX_PRIMALITY = 2**64
_MAX_CHOOSE = 10_000


# ── ordinary arithmetic ──────────────────────────────────────────────────────
#
# LIVE DEFECT, 2026-08-19. `computable_answer("what is 17 * 4839")` returned
# None. Eight exotic forms were covered — primality, factorials, Fibonacci,
# gcd — and plain arithmetic was not, so the commonest computable question in
# existence depended entirely on the model getting it right. When it did not,
# `arithmetic_answer_missing` destroyed every draft and the turn ended in a
# canned apology, live and repeatedly.
#
_WORD_OPERATORS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bto\s+the\s+power\s+of\b", re.IGNORECASE), "**"),
    (re.compile(r"\braised\s+to\b", re.IGNORECASE), "**"),
    (re.compile(r"\b(?:multiplied\s+by|times)\b", re.IGNORECASE), "*"),
    (re.compile(r"\b(?:divided\s+by|over)\b", re.IGNORECASE), "/"),
    (re.compile(r"\b(?:plus|added\s+to)\b", re.IGNORECASE), "+"),
    (re.compile(r"\bminus\b", re.IGNORECASE), "-"),
    (re.compile(r"\bmodulo\b", re.IGNORECASE), "%"),
    (re.compile(r"(?<=[\d)])\s*[xX]\s*(?=[\d(])"), "*"),
    # A caret is exponentiation everywhere except Python. Without this,
    # "what is 2^31 - 1?" matched the FRAGMENT "31 - 1" and answered 30.
    (re.compile(r"\^"), "**"),
)

# Lex the complete notation before the AST checks precedence and grouping.
# Numbers with commas must have complete thousands groups. Decimal points
# belong to the number only when followed by digits.
_NUMBER = r"(?:(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?"
_ARITHMETIC_LIST_HEAD = re.compile(
    rf"(?:\b(?:what(?:'s|\s+is)\s+|(?:calculate|compute|find)\s+)?(?:the\s+)?"
    rf"(?P<aggregate>sum|total|product)\s+of|\b(?P<verb>add|multiply))\s+(?=[+-]?{_NUMBER})",
    re.IGNORECASE,
)
_SIGNED_LITERAL = re.compile(rf"[+-]?{_NUMBER}")
_ARITHMETIC_MARKS = r"[+*/%()^-]"
_ARITHMETIC_EXPRESSION_RE = re.compile(
    rf"(?<![\w./-])(?=(?:[+(\-]\s*)*(?:{_NUMBER}))"
    rf"(?:{_NUMBER}|{_ARITHMETIC_MARKS}|[ \t])+"
)
_EXPRESSION_NOTATION = str.maketrans({"−": "-", "×": "*", "÷": "/"})


def _normalize_notation(text: str) -> str:
    # Compatibility normalization over all of Unicode would silently convert
    # superscripts such as 2² to 22. Only full-width ASCII and decimal digits
    # have the same value in this grammar.
    return "".join(
        chr(ord(char) - 0xFEE0) if "！" <= char <= "～"
        else str(unicodedata.decimal(char)) if char.isdecimal()
        else char
        for char in text
    ).translate(_EXPRESSION_NOTATION)


def _exact_arithmetic(expression: str) -> Fraction | None:
    raw = expression.replace(",", "").strip().replace("^", "**")
    if not raw or len(raw) > 4096 or not re.fullmatch(r"[0-9Ee. +*/%()\t-]+", raw):
        return None
    try:
        return evaluate_numeric_term(raw, require_operation=True)
    # not a failure: out-of-domain expressions have no computed value to serve.
    except (SyntaxError, ValueError, ArithmeticError, RecursionError):
        return None


def evaluate_closed_arithmetic(expression: str) -> int | float | None:
    """Compute a literal expression exactly before projecting to the legacy number type."""
    value = _exact_arithmetic(expression)
    if value is None:
        return None
    if value.denominator == 1:
        return _renderable(value.numerator)
    try:
        return round(float(value), 10)
    # not a failure: the compatibility number type cannot represent this value.
    except OverflowError:
        return None


def _arithmetic(match: re.Match[str]) -> int | float | None:
    return evaluate_closed_arithmetic(match.group(0))


#: Asking for a sum, rather than containing one.
#:
#: Numbers with an operator between them are everywhere in ordinary prose:
#: "the 2015 - 2020 period" is -5, "call me at 555-1234" is -679, and "she
#: scored 9/10" is 0.9. A form that answers those is worse than one that
#: answers nothing, so the text has to ASK.
_NUMERIC_RESULT_NOUN = r"(?:result|value|sum|product|total|difference|quotient)"
_ASKS_TO_COMPUTE_RE = re.compile(
    rf"\b(?:what(?:'s|\s+is|\s+are)|how\s+much(?:\s+is)?)(?:\s+(?:the\s+)?{_NUMERIC_RESULT_NOUN}\s+of)?\b"
    rf"|\b(?:what\s+does|calculate|compute|work\s+out|evaluate|solve|equals?|"
    rf"(?:the\s+)?{_NUMERIC_RESULT_NOUN}\s+of)\b",
    re.IGNORECASE,
)


_POLITE_REQUEST_PREFIX = re.compile(
    r"^(?:(?:can|could|will|would)\s+you\s+(?:please\s+)?|please\s+)",
    re.IGNORECASE,
)


def _polite_math_body(text: str) -> str:
    wrapper = _POLITE_REQUEST_PREFIX.match(text)
    if wrapper is not None:
        body = text[wrapper.end():]
        if _ASKS_TO_COMPUTE_RE.match(body) or _ARITHMETIC_LIST_HEAD.match(body):
            return body
    return text


#: How far an expression may sit from the words that ask for it.
_MAX_WORDS_BEFORE_EXPRESSION = 3


def _arithmetic_notation(text: str) -> str:
    body = _normalize_notation(text)
    for pattern, symbol in _WORD_OPERATORS:
        body = pattern.sub(symbol, body)
    return body.strip()


def contains_arithmetic_notation(text: str) -> bool:
    """Detect a potential written term before reading the request's question clauses."""
    if len(text) > 4096:
        return False
    return _ARITHMETIC_LIST_HEAD.search(_normalize_notation(text)) is not None or any(
        any(mark in match[0] for mark in "+-*/%")
        for match in _ARITHMETIC_EXPRESSION_RE.finditer(_arithmetic_notation(text))
    )


#: Verbs that name one operation, and the mark that writes it.
_WRITTEN_AS = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}


def _names_the_operation_written(verb: str, expression: str) -> bool:
    """Whether the verb says no more than the expression does ("Divide 1,000 / 8"). "Divide 6 + 3" asks for something
    the expression does not write."""
    mark = _WRITTEN_AS.get(verb.strip().lower())
    return mark is not None and set(re.findall(r"[-+*/%^]", expression)) == {mark}


class _ArithmeticPattern:
    """Normalises words to operators before looking for an expression.

    "2 to the power of 40" and "17 times 4839" are the same question as
    "2 ** 40" and "17 * 4839"; only the spelling differs.
    """

    def search(self, text: str, *, entire_request: bool = False) -> re.Match[str] | None:
        if len(text) > 4096:
            return None
        body = _arithmetic_notation(text)
        found = _ARITHMETIC_EXPRESSION_RE.search(body)
        if found is None:
            return None
        before = body[:found.start()].rstrip()
        after = body[found.end():].lstrip()
        if before.endswith("`") or after.startswith("`"):
            opening = len(before) - len(before.rstrip("`"))
            closing = len(after) - len(after.lstrip("`"))
            if opening != closing:
                return None
            before, after = before[:-opening].rstrip(), after[closing:].lstrip()
        if before.endswith("=") or _notation_touches(before[-1:]) or _notation_touches(after[:1]):
            return None
        if after and after[0] == "=":
            # An equals sign can be a blank for the result. A right-hand side
            # makes it a relation, not a request to evaluate one side.
            if after[1:].strip() not in ("", "?"):
                return None
        elif after and (after[0].isalnum() or after[0] == "_"):
            return None
        elif after.startswith((".", ",")) and (after[1:2].isdecimal() or _notation_touches(after[1:].lstrip()[:1])):
            return None
        if entire_request:
            # A bare date or identifier can share the arithmetic grammar.
            # A result slot or a complete arithmetic question frames the term.
            if before and _blank_result_suffix(after) and (
                _ASKS_TO_COMPUTE_RE.fullmatch(before) or _names_the_operation_written(before, found[0])
            ):
                return found
            if not before and after and after != "." and _blank_result_suffix(after):
                return found
            return None
        if not before and _blank_result_suffix(after):
            return found
        # A second written expression is another obligation even when it
        # follows a question mark. One number cannot discharge both.
        further_expression = _ARITHMETIC_EXPRESSION_RE.search(after)
        if further_expression is not None and _arithmetic(further_expression) is not None:
            return None
        asked = _ASKS_TO_COMPUTE_RE.search(before)
        if asked is None or len(before[asked.end():].split()) > _MAX_WORDS_BEFORE_EXPRESSION:
            return None
        # Embedded verbs can describe a hypothetical or a denied calculation.
        # A non-leading request has to be licensed by the clause that asks it.
        if not _ASKS_TO_COMPUTE_RE.fullmatch(_polite_math_body(before)):
            from core.language.english_grammar import parse
            from core.language.typography import quotation_spans
            from core.language.what_she_is_asked_to_do import requested_predicates

            if any(first <= asked.start() < last for first, last in quotation_spans(body, include_unclosed=True)):
                return None
            document = parse(body)
            if document is None:
                return None
            predicates = tuple(
                document[index] for index in requested_predicates(document)
                if asked.start() <= document[index].idx < asked.end()
            )
            if not predicates:
                return None
            # In a copular question, an intervening subject like "the syntax
            # of" names what the question is about. The term it describes is
            # not the requested answer. Numeric result nouns belong to the
            # question marker and have already been consumed.
            if any(predicate.lemma_ == "be" for predicate in predicates) and any(
                word.pos_ in {"NOUN", "PROPN"} and asked.end() <= word.idx < found.start()
                for word in document
            ):
                return None
        if operation_outside(body, *found.span()) is not None:
            return None
        return found


#: One word called out before the question.
_AN_EXCLAMATION = re.compile(r"([^\W\d_]+)!\s+(?=\S)")


def _after_an_exclamation(text: str) -> str:
    """The question after a word called out before it ("Quick! ..."). A noun or a verb there may be part of it."""
    called = _AN_EXCLAMATION.match(text)
    if called is None:
        return text
    from core.language.english_grammar import parse

    document = parse(called[0].strip())
    if document is None or not len(document) or document[0].pos_ not in {"ADJ", "ADV", "INTJ"}:
        return text
    return text[called.end():]


#: An operator between two values, where a sum begins with it. A sign stands on its number, and an operator stands clear of it.
_GOES_ON = r"(?=[*/%]|[-+]\s)"


def _taken_up_again(text: str) -> str:
    """A sum with a pause in it as one sum: "14 * 6, - 9" is "14 * 6 - 9".

    What comes behind a pause is done to all that stands before it. Where that would come to something else than the same sum
    without the pause ("4 + 5, * 3"), two people could mean two things by it, and it is left as it was."""
    first, *steps = re.split(r",\s+(?:(?:and\s+)?then\s+)?" + _GOES_ON, _arithmetic_notation(text).strip().rstrip("?. "))
    if not steps or (begun := _ArithmeticPattern().search(first, entire_request=True)) is None:
        return text
    in_turn = begun[0].strip()
    for step in steps:
        in_turn = f"({in_turn}) {step}"
    together = " ".join((begun[0].strip(), *steps))
    value = _exact_arithmetic(in_turn)
    return first[:begun.start()] + together if value is not None and value == _exact_arithmetic(together) else text


def complete_arithmetic_term(question: str) -> tuple[str, Fraction] | None:
    """Read the full requested term together with its exact rational value."""
    if len(question) > 4096:
        return None
    text = _polite_math_body(_after_an_exclamation(_normalize_notation(question).strip()))
    if head := _ARITHMETIC_LIST_HEAD.match(text):
        # A single operator distributes over an explicit list of literals.
        # A unit, an unknown term or a condition leaves this reader open.
        literals = re.split(r"(?:,\s+(?:and\s+)?|\s+and\s+)", text[head.end():].rstrip("?."), flags=re.IGNORECASE)
        if 2 <= len(literals) <= 16 and all(_SIGNED_LITERAL.fullmatch(value) for value in literals):
            operator = " * " if (head["aggregate"] or head["verb"]).lower() in {"product", "multiply"} else " + "
            expression = operator.join(literals)
            value = _exact_arithmetic(expression)
            if value is not None:
                return expression, value
    match = _ArithmeticPattern().search(_taken_up_again(text), entire_request=True)
    if match is None:
        return None
    value = _exact_arithmetic(match[0])
    return (match[0].strip(), value) if value is not None else None


def complete_arithmetic_terms(question: str) -> tuple[tuple[str, Fraction], ...]:
    """Read coordinated closed terms under one direct mathematical request."""
    if len(question) > 4096:
        return ()
    text = _polite_math_body(question.strip())
    asked = _ASKS_TO_COMPUTE_RE.search(text)
    if asked is None:
        return ()
    prefix = text[:asked.start()].strip()
    if prefix:
        from core.language.english_grammar import parse

        # A fronted contextual preposition can locate the question. A
        # reporting predicate or an unresolved quantitative premise cannot.
        if not prefix.endswith(","):
            return ()
        context = parse(prefix[:-1])
        if context is None or not context or context[0].pos_ != "ADP" or any(
            token.pos_ in {"VERB", "AUX", "NUM"} for token in context
        ):
            return ()
    remainder = text[asked.end():].strip().rstrip("?.").strip()
    pieces = re.split(r"(?:,\s+(?:and\s+)?|\s+and\s+)", remainder, flags=re.IGNORECASE)
    if not 2 <= len(pieces) <= 16:
        return ()
    terms = []
    for piece in pieces:
        term = complete_arithmetic_term(f"What is {piece}?")
        # "- 9" goes on with the sum before it, and "-9" leaves nothing to work out.
        if (term is None or not contains_arithmetic_notation(piece) or _SIGNED_LITERAL.fullmatch(piece)
                or re.match(_GOES_ON, _arithmetic_notation(piece).strip())):
            return ()
        terms.append(term)
    return tuple(terms)


def complete_integer_arithmetic(question: str) -> ComputedNumber | None:
    """Return a result only when the entire request asks for one exact integer."""
    term = complete_arithmetic_term(question)
    if term is None:
        return None
    _, value = term
    if value.denominator != 1 or _renderable(value.numerator) is None:
        return None
    return ComputedNumber(
        value=value.numerator,
        form="complete arithmetic expression",
        module=evaluate_numeric_term.__module__,
        function=evaluate_numeric_term.__qualname__,
    )


def _notation_touches(character: str) -> bool:
    return bool(character) and (
        character in "+-*/%!^([{}])" or
        (character != "=" and unicodedata.category(character) == "Sm")
    )


def _blank_result_suffix(text: str) -> bool:
    return text in ("", "?", ".", "=") or (text.startswith("=") and text[1:].strip() == "?")



def _int(text: str) -> int:
    return int(str(text).replace(",", "").strip())


def _renderable(value: int) -> int | None:
    """The value, or None when this runtime cannot write it down.

    CPython refuses int-to-string conversion past sys.get_int_max_str_digits()
    (4300 by default), and it raises rather than truncating. 10000! is 35660
    digits, so asking for its digit count raised ValueError out of the answer
    path — a crash where a decline belonged. An answer that cannot be rendered
    is not an answer, so the render limit IS the bound.
    """
    try:
        str(value)
    # not a failure: the docstring above says it: an answer that cannot be rendered
    # is not an answer.
    except ValueError:
        return None
    return value


def _is_prime(number: int) -> bool:
    """Deterministic below 2**64 with these witnesses."""
    if number < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if number % small == 0:
            return number == small
    exponent, remainder = 0, number - 1
    while remainder % 2 == 0:
        remainder //= 2
        exponent += 1
    for witness in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        value = pow(witness, remainder, number)
        if value in (1, number - 1):
            continue
        for _ in range(exponent - 1):
            value = value * value % number
            if value == number - 1:
                break
        else:
            return False
    return True


def _fibonacci(index: int) -> int:
    """Fast doubling: F(100000) has 20899 digits and costs one pass."""
    def pair(n: int) -> tuple[int, int]:
        if n == 0:
            return (0, 1)
        a, b = pair(n >> 1)
        c = a * ((b << 1) - a)
        d = a * a + b * b
        return (d, c + d) if n & 1 else (c, d)

    return pair(index)[0]


# ── the forms ────────────────────────────────────────────────────────────────

def _factorial_digits(match: re.Match[str]) -> int | None:
    number = _int(match.group("n"))
    if not 0 <= number <= _MAX_FACTORIAL:
        return None
    computed = _renderable(math.factorial(number))
    return None if computed is None else len(str(computed))


def _factorial(match: re.Match[str]) -> int | None:
    number = _int(match.group("n") or match.group("n2"))
    if not 0 <= number <= _MAX_FACTORIAL:
        return None
    return _renderable(math.factorial(number))


def is_prime_answer(question: str) -> bool | None:
    """Whether a primality question is true, or None if it is not one.

    Deliberately NOT one of the numeric forms below. Those feed a channel that
    checks the reply CONTAINS the computed number, and the honest answer to
    "is 1000003 prime?" is "yes" — which contains no 1, so serving a 1 here
    would have the reply rejected for missing its own answer. The computation
    is exact and ready for a channel that can carry a boolean.
    """
    match = _PRIMALITY_RE.search(str(question or ""))
    if match is None:
        return None
    number = _int(match.group("n"))
    if not 0 <= number < _MAX_PRIMALITY:
        return None
    return _is_prime(number)


def _nth_fibonacci(match: re.Match[str]) -> int | None:
    index = _int(match.group("n") or match.group("n2"))
    if not 0 <= index <= _MAX_FIBONACCI:
        return None
    return _renderable(_fibonacci(index))


def _square_root(match: re.Match[str]) -> int | None:
    """Perfect squares only.

    The checker that consumes this asks whether the reply contains the value.
    sqrt(2) is 1.4142135623730951 and a good answer says "about 1.414", which
    would be scored as the wrong number — so an irrational root is left to the
    ordinary path, where a rounded answer is correct.
    """
    text = match.group("n").replace(",", "")
    if not text.isdigit():
        return None
    number = int(text)
    root = math.isqrt(number)
    return root if root * root == number else None


def _remainder(match: re.Match[str]) -> int | None:
    divisor = _int(match.group("d") or match.group("d2"))
    if divisor == 0:
        return None
    return _int(match.group("n") or match.group("n2")) % divisor


#: Two or more whole numbers, however they are joined.
_WHOLE = r"[0-9]+(?:,[0-9]{3}(?![0-9]))*"
_A_LIST_OF_NUMBERS = rf"(?P<list>{_WHOLE}(?:\s*(?:,\s*(?:and\b|&)?|and\b|&)\s*{_WHOLE})+)"


def _listed(match: re.Match[str]) -> list[int]:
    return [_int(number) for number in re.findall(_WHOLE, match.group("list"))]


def _gcd(match: re.Match[str]) -> int:
    return math.gcd(*_listed(match))


def _lcm(match: re.Match[str]) -> int | None:
    return _renderable(math.lcm(*_listed(match)))


def _choose(match: re.Match[str]) -> int | None:
    total, taken = _int(match.group("n")), _int(match.group("k"))
    if not 0 <= taken <= total <= _MAX_CHOOSE:
        return None
    return _renderable(math.comb(total, taken))


def _choose_from(match: re.Match[str]) -> int | None:
    total = _int(match.group("n") or match.group("n2"))
    taken = _int(match.group("k") or match.group("k2"))
    if not 0 <= taken <= total <= _MAX_CHOOSE:
        return None
    return _renderable(math.comb(total, taken))


_N = r"(?P<n>[0-9][0-9,]*)"
_PRIMALITY_RE = re.compile(r"\bis\s+(?P<n>[0-9][0-9,]*)\s+(?:a\s+)?prime\b", re.IGNORECASE)

def _rectangle_area(match: re.Match[str]) -> int | float | None:
    """Length times width, wherever the sentence puts the two numbers.

    The dimensions of a rectangle are written in whatever order the sentence
    wants — "the rectangle is 3 by 4, what is its area", "the area of a 3 by 4
    rectangle", "a 3 by 4 rectangle, area?". A single pattern that fixed the
    order answered the first and refused the rest.
    """
    left, right = (next((value for name, value in match.groupdict().items() if name[0] == side and value), "") for side in "ab")
    if not left or not right:
        return None
    try:
        if "." in left or "." in right:
            return float(left) * float(right)
        return int(left) * int(right)
    # not a failure: a value that is not a number is not one this can read.
    except (ArithmeticError, ValueError):
        return None


COMPUTABLE_FORMS: tuple[ComputableForm, ...] = (
    ComputableForm(
        "factorial_digits",
        re.compile(
            rf"how\s+many\s+digits?\b(?s:.){{0,40}}?\b{_N}\s*(?:!|factorial)",
            re.IGNORECASE,
        ),
        _factorial_digits,
        examples=(
            ("how many digits are in 100 factorial?", 158),
            ("how many digits does 20! have?", 19),
        ),
        counter_examples=("what is 5 factorial?",),
    ),
    ComputableForm(
        "factorial",
        re.compile(
            rf"what(?:'s| is)\s+{_N}\s*(?:!|factorial)\b|"
            r"\bfactorial\s+of\s+(?P<n2>[0-9][0-9,]*)\b",
            re.IGNORECASE,
        ),
        _factorial,
        examples=(
            ("what is 5 factorial?", 120),
            ("what is the factorial of 10", 3_628_800),
        ),
    ),
    ComputableForm(
        "nth_fibonacci",
        re.compile(
            rf"{_N}(?:st|nd|rd|th)?\s+fibonacci|"
            r"fibonacci\s+(?:number\s+)?(?P<n2>[0-9][0-9,]*)\b",
            re.IGNORECASE,
        ),
        _nth_fibonacci,
        examples=(
            ("what is the 10th fibonacci number?", 55),
            (
                "what is the 200th fibonacci number?",
                280571172992510140037611932413038677189525,
            ),
        ),
    ),
    ComputableForm(
        "square_root",
        re.compile(
            rf"(?:square\s+root|sqrt)\s+of\s+{_N}\b", re.IGNORECASE
        ),
        _square_root,
        examples=(
            ("what is the square root of 144?", 12),
            ("what is the square root of 1000000?", 1000),
        ),
    ),
    ComputableForm(
        "remainder",
        re.compile(
            # `mod`/`modulo` spelled out is unambiguous. The bare `%` SYMBOL is
            # not — "what is 10 % 3" reads as a percentage at least as
            # naturally as a remainder, and arithmetic_check refuses modulo for
            # exactly that reason: an operator that cannot be honoured
            # unambiguously must be declined, because refusing costs a fallback
            # and answering costs a confident wrong number. Accepting the
            # symbol here reached past that refusal and answered 1.
            rf"what\s+is\s+{_N}\s*mod(?:ulo)?\s*(?P<d>[0-9][0-9,]*)|"
            r"remainder\s+(?:of|when)\s+(?P<n2>[0-9][0-9,]*)\s+"
            r"(?:is\s+)?(?:divided\s+by|/)\s*(?P<d2>[0-9][0-9,]*)",
            re.IGNORECASE,
        ),
        _remainder,
        examples=(
            ("what is 17 mod 5?", 2),
            ("what is the remainder when 123456 is divided by 7", 4),
        ),
    ),
    ComputableForm(
        "gcd",
        re.compile(
            r"(?:gcd|hcf|(?:greatest|highest|largest)\s+common\s+(?:divisor|factor))\s+of\s+"
            + _A_LIST_OF_NUMBERS,
            re.IGNORECASE,
        ),
        _gcd,
        examples=(
            ("what is the gcd of 462 and 1071?", 21),
            ("greatest common divisor of 48 and 180", 12),
            ("what is the highest common factor of 54 and 24", 6),
            ("What is the greatest common factor of 30, 90 and 75?", 15),
        ),
    ),
    ComputableForm(
        "lcm",
        re.compile(
            r"(?:lcm|(?:least|lowest|smallest)\s+common\s+multiple)\s+of\s+"
            + _A_LIST_OF_NUMBERS,
            re.IGNORECASE,
        ),
        _lcm,
        examples=(
            ("what is the lcm of 4 and 6?", 12),
            ("lowest common multiple of 21 and 6", 42),
            ("least common multiple of 8 and 12", 24),
            ("lcm of 6, 8, and 10", 120),
        ),
    ),
    ComputableForm(
        "choose",
        re.compile(
            r"(?:how\s+many\s+ways(?s:.){0,40}?choose\s+(?P<k>[0-9][0-9,]*)"
            r"(?s:.){0,20}?\bfrom\s+(?P<n>[0-9][0-9,]*)"
            r"|(?P<n2>[0-9][0-9,]*)\s+choose\s+(?P<k2>[0-9][0-9,]*))",
            re.IGNORECASE,
        ),
        _choose_from,
        examples=(
            ("52 choose 5", 2_598_960),
            ("how many ways are there to choose 3 from 10?", 120),
        ),
    ),
)


COMPUTABLE_FORMS = COMPUTABLE_FORMS + (
    ComputableForm(
        "arithmetic",
        _ArithmeticPattern(),  # type: ignore[arg-type]
        _arithmetic,
        guards_its_own_remainder=True,
        examples=(
            ("what is 17 * 4839", 82_263),
            ("what is 2 to the power of 40", 1_099_511_627_776),
            ("what's 1024 / 8?", 128),
            ("how much is 12,500 + 3,750", 16_250),
            ("what is 7 times 6", 42),
        ),
        counter_examples=(
            "what is 5 factorial?",
            "is 97 prime",
            "tell me about the year 1984",
        ),
    ),
)


COMPUTABLE_FORMS = COMPUTABLE_FORMS + (
    ComputableForm(
        "rectangle_area",
        # The word "area" is part of what is matched: a rectangle's two sides also answer to its perimeter, its
        # diagonal, and how many tiles cover it.
        re.compile(
            "|".join(
                shape.format(sides=rf"(?P<a{at}>[0-9]+(?:\.[0-9]+)?)\s*(?:by|x|\u00d7|\*)\s*(?P<b{at}>[0-9]+(?:\.[0-9]+)?)",
                             some=r"(?s:.){0,60}?", few=r"(?s:.){0,30}?")
                for at, shape in enumerate((
                    r"\barea\b{some}\brectangl\w*\b{some}{sides}",
                    r"\barea\b{some}{sides}{few}\brectangl\w*\b",
                    r"\brectangl\w*\b{some}{sides}{some}\barea\b",
                    r"{sides}{few}\brectangl\w*\b{some}\barea\b",
                ))
            ),
            re.IGNORECASE,
        ),
        _rectangle_area,
        examples=(
            ("the rectangle is 3 by 4, what is its area?", 12),
            ("what is the area of a 3 by 4 rectangle", 12),
            ("area of a rectangle 2.5 by 4", 10.0),
        ),
        counter_examples=(
            "what is the area of a circle with radius 3",
            "how many rectangles are on the screen",
            "what is the perimeter of a 3 by 4 rectangle?",
        ),
    ),
)


#: A step of the question no form consumed.
#:
#: LIVE DEFECT, 2026-09-20. "17 x 23 then subtract the letters in the word
#: probability" was answered "391.". The brainstem had already generated the
#: whole correct answer — 391, eleven letters, 380 — and the computed value
#: replaced it, because the first step parses and the second does not. The
#: same half-reading answers "what is the square root of 16 plus 9" with 4
#: and "what is 5 factorial minus 20" with 120.
#:
#: A form matches a PHRASE, and everything outside that phrase is a step it
#: did not compute. Answering one step of a two-step question with the
#: authority of "run as Python, not generated" is worse than declining: the
#: decline costs a fallback, the answer destroys a correct reply.
#:
#: Words rather than symbols. A trailing symbol operator is already caught
#: where the expression itself is parsed; a step spelled out in English was
#: what nothing looked for.
_UNCONSUMED_OPERATION_RE = re.compile(
    r"\b(?:plus|minus|times|multiplied|multiply|divided|divide|"
    r"subtract(?:ed|ing)?|add(?:ed|ing)?|squared|cubed|modulo|"
    r"taken?\s+away)\b",
    re.IGNORECASE,
)


def operation_outside(text: str, start: int, end: int) -> str | None:
    """An arithmetic step in the turn that the matched span did not consume.

    The word is returned rather than a flag so a refusal can name what it saw.
    """
    text = str(text or "")
    before = _normalize_notation(text[:start]).rstrip()
    after = _normalize_notation(text[end:]).lstrip()
    for adjacent in (before[-1:], after[:1]):
        if _notation_touches(adjacent):
            return adjacent
    for found in _UNCONSUMED_OPERATION_RE.finditer(text):
        if found.end() <= start or found.start() >= end:
            return found.group(0)
    for outside in (before, after):
        if (quantity := _A_QUANTITY_RE.search(outside)) is not None:
            return quantity.group(0)
    asks = _polite_math_body(before.rstrip("` "))
    if not after.strip("` ?.!=") and (not asks or _ASKS_TO_COMPUTE_RE.fullmatch(re.sub(r"\s+the$", "", asks))):
        return None
    return _left_unread(text, start, end)


#: A number, or a TeX command: either one beside the match is mathematics the match did not take in.
_A_QUANTITY_RE = re.compile(r"[0-9]+|\\[A-Za-z]+")
#: Words that name the answer and leave it as it is, and verbs that call for it. A noun or a verb outside these may
#: change what is asked for ("the perimeter of", "half", "round it"), and a reading that passes over it answers another
#: question.
_NAMES_THE_ANSWER = frozenset({"answer", "number", "result", "value", "figure"})
_CALLS_FOR_IT = frozenset({
    "be", "do", "can", "could", "will", "would", "calculate", "compute", "evaluate", "solve", "work", "find", "tell",
    "give", "say", "know", "need", "want", "like", "wonder", "help", "get", "equal", "please", "thank", "have",
})


def _left_unread(text: str, start: int, end: int) -> str | None:
    """A word of the question that the match did not take in and that may change what is asked, or None.

    MEASURED, 21 December 2026, on the 7,500 published problems of MATH's training set: of the 44 these forms answered,
    15 were wrong, and each had read one piece and passed over the rest. "The greatest common factor of 30, 90 and 75"
    was 30, a sum of two such numbers was the first of them, and the perimeter of a 3 by 4 rectangle was its area.
    """
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    document = parse(text)
    if document is None:
        return "the question could not be read"
    asked = requested_predicates(document)
    for sentence in document.sents:
        holds_the_match = sentence.start_char < end and sentence.end_char > start
        words = [word for word in sentence if word.idx + len(word.text) <= start or word.idx >= end]
        if not holds_the_match:
            # Another request of the same turn, unless it only says how to give this answer ("just the number").
            said = {word.lemma_.lower() for word in words if word.pos_ in {"NOUN", "NUM", "VERB", "AUX", "ADJ"}}
            if any(word.i in asked for word in words) and not said & _NAMES_THE_ANSWER and said - _CALLS_FOR_IT:
                return sentence.text
            continue
        for word in words:
            # Whoever is spoken to, set off by a comma, is no part of what is asked.
            if word.dep_ in {"npadvmod", "vocative"} and word.nbor().text == "," and all(c.pos_ == "INTJ" for c in word.lefts):
                continue
            lemma = word.lemma_.lower()
            changes_it = (
                word.pos_ == "NUM"
                or (word.pos_ == "NOUN" and lemma not in _NAMES_THE_ANSWER)
                or (word.pos_ in {"VERB", "AUX"} and lemma not in _CALLS_FOR_IT)
                # "twice the gcd", "half the area": said of what the match names.
                or (word.pos_ == "ADJ" or word.dep_ == "predet") and start <= word.head.idx < end
            )
            if changes_it:
                return word.text
    return None


def _form_answering(text: str) -> "tuple[ComputableForm, int | float] | None":
    """The first form that answers the question, having read all of it.

    A form whose match leaves a step unread ends the search rather than
    passing the question along. The leftover step is still there for whatever
    matched next, and the next form is narrower in shape, not wider in reach:
    "the gcd of 12 and 18 times 3" is 18, and letting the plain-expression
    form have it after the gcd form declined answered 54.
    """
    for form in COMPUTABLE_FORMS:
        match = form.pattern.search(text)
        if match is None:
            continue
        if not form.guards_its_own_remainder and (
            operation_outside(text, *match.span()) is not None
        ):
            return None
        answer = form.compute(match)
        if answer is None:
            # Out of bounds for this form; a later one may still be in range.
            continue
        return form, answer
    return None


def computable_result(question: str) -> "ComputedNumber | None":
    """The exact answer and the code object that produced it.

    Same reason as the text side: an answer with no account of its own
    mechanism gets one invented for it when the person asks how it was done.
    """
    text = str(question or "")
    if not text.strip():
        return None
    answered = _form_answering(text)
    if answered is None:
        return None
    form, answer = answered
    return ComputedNumber(
        value=answer,
        form=form.name,
        module=getattr(form.compute, "__module__", __name__),
        function=getattr(form.compute, "__qualname__", form.name),
    )


def computable_answer(question: str) -> int | float | None:
    """The exact answer, or None when no form claims the question.

    The first matching form wins, and the forms are ordered so a narrower one
    is asked first: "how many digits are in 100 factorial" is a question about
    the digit count, not about 100!.
    """
    text = str(question or "")
    if not text.strip():
        return None
    answered = _form_answering(text)
    return None if answered is None else answered[1]


def form_failures() -> list[str]:
    """Every declared example a form gets wrong."""
    return [failure for form in COMPUTABLE_FORMS for failure in form.failures()]


def capability_vocabulary() -> tuple[str, ...]:
    """The words a person uses to ask for these, taken from the forms.

    See the note on the text side: derived, so a form added later is a
    capability she knows she has without anyone writing it down twice.
    """
    words: list[str] = []
    for form in COMPUTABLE_FORMS:
        words.append(form.name.replace("_", " "))
        words.extend(question for question, _answer in form.examples)
    return tuple(words)
