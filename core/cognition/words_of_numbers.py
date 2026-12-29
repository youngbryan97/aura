"""The words a question of numbers is made of, and what each says of a number: that it is prime, that 7 goes into it, how far it reaches.

Her grammar says what part of speech a word is, and WordNet says which operation or which kind of number a noun names. What is written in
TeX is read by its own grammar (``core/reasoning/mathematics_in_tex.py``).
"""
from __future__ import annotations

import functools
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.reasoning.inline_notation import inline_formulas, whole_formula
from core.reasoning.integer_region import RemainderTest
from core.reasoning.mathematics_in_tex import Written, read_tex
from core.reasoning.numbers_described import OPERATIONS, all_of
from core.reasoning.numbers_that_fit import NoOneValueError, Test, Things, Told, _fits
from core.reasoning.radix_projection import RadixCount
from core.reasoning.tex_and_its_words import Named, NotReadError, functions_named_in
from core.utils.english_cardinals import read_spoken_integer

__all__ = ["BOUNDS", "ORDINALS", "PLACE", "PLACES", "SAME_THING", "TESTS", "Condition", "LeftError", "State", "Way", "Word", "asks_for", "compared", "counted", "definitions", "divides", "end_of_two", "gone_on", "holds_where", "is_a_collection", "is_a_power", "is_power_of", "is_prime", "is_value", "kind_named", "member_of", "moved_to", "names_what_is_written", "not_so", "number_in", "operation_named", "tex_of", "verb_is", "which_end", "with_this", "words_of"]


_MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$((?:\\\$|[^$])+?)(?<!\\)\$|(\\begin\{(?:align|equation|gather)\*?\}.+?\\end\{(?:align|equation|gather)\*?\})", re.DOTALL)


ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth")


PLACES = {"unit": 0, "one": 0, "ten": 1, "hundred": 2, "thousand": 3}


def place_exponent(name: str) -> int | None:
    """Resolve a decimal place to the exponent of its exact weight."""
    singular = name.removesuffix("s")
    if singular in PLACES:
        return PLACES[singular]
    if singular.endswith("th") and (place := PLACES.get(singular[:-2])):
        return -place
    return None


#: How the letters begin that stand for things a text describes and gives no letter to.
PLACE = "n__"


class LeftError(ValueError):
    """Something in the question is not followed."""


@dataclass(frozen=True, slots=True)
class Word:
    """A word as her grammar reads it: how it is written, its dictionary form, its part of speech, and the mathematics it stands for."""

    text: str
    lemma: str
    tag: str
    tex: str = ""
    begins: bool = False
    #: A number that the word itself stands for, where no mathematics is written for it.
    stands: Any = None
    #: The original source also admits this ordinary word as a mathematical name.
    can_name: bool = False

    @property
    def low(self) -> str:
        return self.text.lower()


@dataclass(frozen=True)
class Condition:
    """Something said to hold: relations between expressions, and tests of numbers put in for letters. ``whole`` where only a whole
    number, and no less than ``low``, can pass them."""

    relations: tuple[Any, ...] = ()
    tests: tuple[tuple[frozenset[Any], Test], ...] = ()
    whole: bool = False
    low: Any | None = None

    def __add__(self, other: Condition) -> Condition:
        lows = [one for one in (self.low, other.low) if one is not None]
        return Condition(self.relations + other.relations, self.tests + other.tests, self.whole or other.whole, max(lows) if lows else None)

    def as_test(self) -> tuple[frozenset[Any], Test]:
        """Check an entire branch, keeping the letters required by every part."""
        letters = frozenset().union(*(one.free_symbols for one in self.relations), *(one for one, _ in self.tests))

        predicates = (*map(StatedNumberRelation, self.relations), *(test for _, test in self.tests))

        def tried(known: dict[Any, Any]) -> bool:
            # This conjunction can be negated. A failed necessary
            # relation cannot hide an undefined operation under "not".
            outcomes = tuple(test(known) for test in predicates)
            return all(outcomes)

        return letters, tried

    def __or__(self, other: Condition) -> Condition:
        """Each alternative keeps its own conjunction and its own tests."""
        import sympy as sp

        relations: tuple[Any, ...] = ()
        if self.relations and other.relations:
            # A necessary region even for tested branches, e.g. a divisor of either of two numbers.
            relations = (sp.Or(sp.And(*self.relations), sp.And(*other.relations)),)
        tests: tuple[tuple[frozenset[Any], Test], ...] = ()
        if self.tests or other.tests:
            first, left = self.as_test()
            second, right = other.as_test()

            def either(known: dict[Any, Any]) -> bool:
                # Test both even when the first passes. An unresolved operand
                # must not disappear when the alternatives change places.
                return any((left(known), right(known)))

            tests = ((first | second, either),)
        low = min(self.low, other.low) if self.low is not None and other.low is not None else None
        return Condition(relations, tests, self.whole and other.whole, low)


@dataclass(frozen=True)
class State:
    """What has been read so far."""

    relations: tuple[Any, ...] = ()
    tests: tuple[tuple[frozenset[Any], Test], ...] = ()
    things: Mapping[Any, Things] = field(default_factory=dict)
    functions: Mapping[str, Any] = field(default_factory=dict)
    division: tuple[Any, Any] | None = None
    spoken: tuple[tuple[str, tuple[Any, ...]], ...] = ()
    asked: tuple[Any, ...] | None = None
    form: tuple[str, Any] | None = None
    #: A description of the result, kept separately from its presentation.
    answer_domains: tuple[Things, ...] = ()
    #: The sequence spoken of: which kind it is, its first term, and what is added or multiplied by each time.
    row: tuple[str, Any, Any] | None = None
    #: The figures spoken of, the last named last, and the units their measures were told in.
    figures: tuple[Any, ...] = ()
    units: frozenset[str] = frozenset()
    fresh: int = 0
    earlier: tuple[State, ...] = ()
    required_nonzero: tuple[Any, ...] = ()
    case_base: State | None = None
    #: The counterpart of a locally bound member of a pair.
    counterpart: Any | None = None
    #: The roots or the solutions are asked for by that name, so the ones that are not real are among them.
    every_root: bool = False
    #: The expression before reduction. An omitted question can be rebound in
    #: a new case even when simplification erased one of its arguments.
    focus: tuple[Word, ...] = ()
    collections: Mapping[Any, NumberCollection] = field(default_factory=dict)
    #: Only a typed reader asks for the operands of dimension-preserving operations.
    dimension_pairs: tuple[tuple[Any, Any], ...] | None = None
    function_guards: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    function_guard_words: frozenset[Word] = frozenset()
    source_function_calls: tuple[Any, ...] = ()
    function_parities: Mapping[str, int] = field(default_factory=dict)
    digit_names: frozenset[str] = frozenset()

    def equal_dimensions(self, left: Any, right: Any) -> State:
        """Retain a type obligation even if algebra later erases both operands."""
        if self.dimension_pairs is None or left == right or (left, right) in self.dimension_pairs:
            return self
        return replace(self, dimension_pairs=(*self.dimension_pairs, (left, right)))

    def requiring_nonzero(self, *divisors: Any) -> State:
        """Keep divisors at the point of application, before cancellation."""
        required = list(self.required_nonzero)
        for divisor in divisors:
            if getattr(divisor, "is_zero", None) is False:
                continue
            if getattr(divisor, "is_zero", None) is True:
                raise NoOneValueError("division by zero")
            if not is_value(divisor):
                raise NoOneValueError("unbound divisor")
            # An inner quotient already recorded its own denominator. Its
            # numerator must also be nonzero before we can take its inverse.
            numerator, _ = divisor.as_numer_denom()
            if numerator not in required and numerator.is_zero is not False:
                required.append(numerator)
        return self if len(required) == len(self.required_nonzero) else replace(self, required_nonzero=tuple(required))

    def next_question(self) -> State:
        """Retain the earlier question with the facts and output form it had."""
        if self.asked is None:
            return self
        if len(self.earlier) >= 7:
            raise LeftError("too many requests in a single reading")
        return replace(self, earlier=(*self.earlier, replace(self, earlier=(), case_base=None, focus=())),
                       asked=None, form=None, answer_domains=(), focus=())

    def opening_case(self) -> State:
        """Begin a separate qualification while retaining the completed questions."""
        opened = self.next_question()
        if self.case_base is None:
            return opened
        return replace(self.case_base, earlier=opened.earlier)

    def under_case(self, base: State) -> State:
        # The context before the qualification holds shared facts only.
        return replace(self, case_base=replace(base, earlier=(), case_base=None))

    def told(self) -> Told:
        relations, tests = list(self.relations), list(self.tests)
        for letter, domain in self.things.items():
            # A relative clause on a named number supplies equations as
            # well as a membership test. Only lift its own coordinate,
            # never a placeholder belonging to a different collection.
            local = [row for row in domain.said if getattr(row, "free_symbols", ()) == {letter} and row not in relations]
            if local and domain.letter == letter:
                relations.extend(local)
                # Substitution alone cannot discharge the constraints
                # on a candidate (e.g. a root must be a positive integer).
                tests.extend(member_of(letter, domain).tests)
        domains = dict(self.things)
        if tests:
            from core.cognition.operation_conditions import OperationEquality

            for _, test in tests:
                if isinstance(test, OperationEquality):
                    test.constrain(domains)
        return Told(relations, domains, tests, dict(self.functions), self.every_root,
                    dict(self.function_guards))

    def holding(self, cond: Condition) -> State:
        return replace(self, relations=self.relations + tuple(one for one in cond.relations if one not in self.relations), tests=self.tests + cond.tests)

    def given(self, cond: Condition) -> State:
        """The named subjects of an assignment are available to a later pronoun.

        An equation between expressions does not name its free variables
        as a group. Keep the existing owner in that case.
        """
        after = self.holding(cond)
        if cond.tests or not cond.relations or not all(
            getattr(row, "is_Equality", False) and row.lhs.is_Symbol
            and not row.lhs.name.startswith(PLACE) and row.rhs.is_number
            for row in cond.relations
        ):
            return after
        owners = tuple(row.lhs for row in cond.relations)
        if len(set(owners)) != len(owners) or self.spoken and self.spoken[-1][1] == owners:
            return after
        return replace(after, spoken=(*self.spoken, ("number", owners)))


@dataclass(frozen=True)
class PendingNumberOperation:
    """An operation still waiting for what it is of."""

    name: str
    operands: tuple[Any, ...]


@dataclass(frozen=True)
class NumberCollection:
    """A numeric collection and whether repeated equal values count once."""

    members: Any
    distinct: bool


@dataclass(frozen=True)
class OrderedNumbers:
    """An ordered tuple in mathematical notation."""

    coordinates: tuple[Any, ...]


@dataclass(frozen=True)
class NumberSolutionSet:
    """A locally bound coordinate and the conditions that define its values."""

    letter: Any
    conditions: Condition
    domain: Things
    direction: int = 0

    def in_state(self, state: State) -> State:
        # The least or the greatest is of the real ones: the others have no order.
        return replace(state.holding(self.conditions), things={**state.things, self.letter: self.domain}, every_root=not self.direction)


# ---- words

_REFERENCE = re.compile(r"(?<![\w\\'’$.-])\d*([a-zA-Z])(?:\([^()\s]{1,12}\))?(?![\w'’$-])")
_Span = tuple[int, int, str]


def _between(text: str, pattern: re.Pattern[str], spans: Sequence[_Span]) -> Iterator[re.Match[str]]:
    """Scan the gaps in source order. An explicit formula owns its entire interval."""
    start = 0
    for low, high, _ in spans:
        yield from pattern.finditer(text, start, low)
        start = high
    yield from pattern.finditer(text, start)


# Only a whole equality can bind a name. The last factor of a product
# and the first summand of an expression each have a surrounding scope.
_IS_A_MATRIX = re.compile(
    r"(?P<name>\\(?:mathbf|bold|boldsymbol|vec|overrightarrow)\s*\{\s*[A-Za-z]\s*\}|[A-Z])\s*=\s*"
    r"(?P<matrix>\\begin\{(?P<kind>[pb]matrix)\}(?:(?!\\(?:begin|end)\b).)*\\end\{(?P=kind)\})", re.S)


def _with_their_columns(formulas: list[_Span]) -> list[_Span]:
    """"Let A = (1 2; 0 3)": wherever A is written, that matrix is meant. A letter told twice is left as it is, for what is said of it to settle."""
    told: dict[str, str] = {}
    for _, _, tex in formulas:
        one = _IS_A_MATRIX.fullmatch(tex.strip().rstrip(" .,;?"))
        if one is None:
            continue
        name = re.sub(r"\s", "", one["name"])
        told[name] = "" if name in told else one["matrix"]
    if not told:
        return formulas
    names = [r"\s*".join(map(re.escape, name)) for name, matrix in told.items() if matrix]
    if not names:
        return formulas
    written = re.compile(r"(?<![\\A-Za-z{])(?:" + "|".join(names) + r")(?![A-Za-z}])")
    if any(written.search(matrix) for matrix in told.values()):
        raise LeftError("interdependent matrix declarations")

    def expand(match: re.Match[str]) -> str:
        matrix = told[re.sub(r"\s", "", match[0])]
        return f"\\left( {matrix} \\right)"

    result = []
    for low, high, tex in formulas:
        expanded = written.sub(expand, tex)
        if len(expanded) > 4096:
            raise LeftError("matrix expansion too long")
        result.append((low, high, expanded))
    return result


def _symbols_in(formulas: Iterator[str], functions: frozenset[str]) -> set[str]:
    """A command, bound index or unit abbreviation cannot introduce a free coordinate."""
    names = set()
    for tex in formulas:
        if (part := tex_of(tex, functions)) is None:
            continue
        pending = [*part.statements, *part.denominators]
        while pending:
            expr = pending.pop()
            if isinstance(expr, (tuple, list)):
                pending.extend(expr)
            else:
                names.update(s.name for s in getattr(expr, "free_symbols", ()) if getattr(s, "is_Symbol", False))
    return names


def _tex_spans(text: str, *, ambiguous: set[int] | None = None) -> Iterator[_Span]:
    marked = [(one.start(), one.end(), next(group for group in one.groups() if group is not None))
              for one in _MATH.finditer(text)]
    functions = functions_named_in(text)
    formulas = _with_their_columns(list(inline_formulas(text, marked, valid=lambda tex: tex_of(tex, functions) is not None)))
    possible = [one for one in _between(text, _REFERENCE, formulas) if whole_formula(text, *one.span())]
    if not possible:
        yield from formulas
        return
    declared = _symbols_in((tex for _, _, tex in formulas), functions)
    letters = set(declared)
    # A name can be introduced entirely in prose. Count independent mentions,
    # excluding the unit slot of a measurement, even beside a displayed value.
    ends = {high for _, high, _ in formulas}
    candidates = []
    measures = set()
    for one in possible:
        before = text[:one.start()].rstrip()
        if not before[-1:].isdigit() and len(before) not in ends:
            candidates.append(one)
        else:
            measures.add(one[1])
    mentions = Counter(one[1] for one in candidates)
    shared = {name for name, count in mentions.items() if count >= 2 and name not in measures}
    unmarked = (name for name in mentions if name not in measures and (name in shared or not formulas and shared))
    letters.update(_symbols_in(unmarked, functions))
    references = []
    for one in candidates:
        # Keep a possible determiner or pronoun available for both readings
        # in the sentence grammar. Marked operands have no such ambiguity.
        if one[1] in letters or (one[1] in functions and "(" in one[0]):
            if one[0] in ("a", "A", "I") and text[one.end():].lstrip()[:1] not in (".", ",", "?", "!", ";", ""):
                if ambiguous is None or one[1] not in shared and one[1] not in declared:
                    continue
                ambiguous.add(one.start())
            references.append((one.start(), one.end(), one[0].replace("*", " \\cdot ")))
    yield from sorted(formulas + references)


def words_of(text: str) -> list[list[Word]]:
    """The sentences of ``text`` as words, with each piece of mathematics standing as one of them."""
    from core.language.direct_address import direct_modal_shells
    from core.language.english_grammar import parse

    text = re.sub(r"\\\$\s*(\d)", r"\1", re.sub(r"\$\s*\\\$\s*([\d.,]+)\s*\$", r"\1 dollars", text))
    text = re.sub(r"\$\s*\\%\s*\$", "%", text)
    if re.search(r"(?<![A-Za-z\\])[a-z]\s*\\Delta\s*[a-z]\s*=", text):
        text = text.replace("\\Delta", "\\bowtie ")  # the text says what the mark does to two numbers, so it is no letter
    # "Solve for $x:\\ 3x + 5 = 20$" names the letter first and the equation after it.
    from core.reasoning.tex_and_its_words import _split, proportion_layout

    def named_equation(match: re.Match[str]) -> str:
        label, rest = match.groups()
        return match[0] if proportion_layout(_split(f"{label}:{rest}")) else f"${label}$: ${rest}$"

    text = re.sub(r"\$\s*([A-Za-z])\s*:(?:\s|\\[ ,;:!]|~)*([^$]+)\$", named_equation, text)
    stands: dict[str, str] = {}
    occupied = set(re.findall(r"X[a-j]+\b", text))
    out, last = [], 0
    ambiguous: set[int] = set()
    # A one-character marker preserves the exact offsets even when whitespace
    # is normalized. Restore the English surface before the grammar sees it.
    markers: dict[str, str] = {}
    for low, high, tex in _tex_spans(text, ambiguous=ambiguous):
        out.append(text[last:low])
        plain = tex.strip()
        after = text[high:high + 1]
        if low in ambiguous:
            mark = chr(0xE000 + len(markers))
            if mark in text:
                raise LeftError("a lexical marker collides with the source")
            markers[mark] = plain
            out.append(mark)
        elif re.fullmatch(r"\d+", plain):
            out.append(plain)
        else:
            # The mark a display ends with stands inside it: "\\begin{align*} ... = 5, \\end{align*} what is ...".
            shown = re.search(r"([.,;?])\s*\\end\{[a-z]+\*?\}$", plain)
            tail = plain[-1] if plain[-1:] in (".", ",", ";", "?") else shown[1] if shown else ""
            name = "X" + "".join(chr(97 + int(one)) for one in f"{len(stands) + 1}")
            while name in occupied or name in stands:
                name += "a"
            stands[name] = plain[:-1] if tail == "?" else plain
            out.append(f" {name} {tail} " if low == last and last or after.isalpha() or tail else name)
        last = high
    out.append(text[last:])
    whole = " ".join("".join(out).split())
    optional = {i for i, char in enumerate(whole) if char in markers}
    if markers:
        whole = whole.translate(str.maketrans(markers))
    # A word written large only because a sentence begins with it is read as it is written elsewhere.
    whole = re.sub(r"(^|[.?!:]\s+)([A-Z])(?=[a-z]+\b)(?!\w*\b(?<=X)[a-z])", lambda one: one[0] if re.match(r"X[a-j]+\b", whole[one.start(2):]) else one[1] + one[2].lower(), whole)
    read = parse(whole)
    if read is None:
        raise LeftError("no grammar")
    shells = direct_modal_shells(read) if any(one.tag_ == "MD" for one in read) else frozenset()
    sentences: list[list[Word]] = [[]]
    begins = True
    for one in read:
        if not one.text.strip() or one.i in shells:
            continue
        if one.text in stands:
            sentences[-1].append(Word(one.text, one.text, "MATH", stands[one.text], begins))
        else:
            sentences[-1].append(Word(one.text, one.lemma_.lower(), one.tag_, "", begins, can_name=one.idx in optional))
        begins = False
        if one.text in (".", "?", "!") or one.text == ";" and one.i + 1 < len(read) and read[one.i + 1].tag_ in ("VB", "WP", "WRB", "WDT"):
            sentences.append([])
            begins = True
    # A sentence said in brackets is a sentence: "(Give your answer in interval notation.)"
    out_of_brackets = [one[1:] if one and one[0].tag == "-LRB-" and all(word.tag != "-RRB-" for word in one) else one for one in sentences]
    return [one for one in out_of_brackets if any(word.tag not in (".", ":", ",", "-LRB-", "-RRB-") for word in one)]


# ---- what a word means in mathematics

_OF_NUMBERS = ("number", "quantity", "statistic", "mathematical_relation", "mathematical_statement", "ratio", "mathematical_process", "set")


@functools.lru_cache(maxsize=4096)
def _senses(noun: str) -> frozenset[int]:
    """The senses of a noun that are of numbers."""
    from core.language.what_a_word_names import _nouns, is_a

    nouns = _nouns()
    return frozenset() if nouns is None else frozenset(one for one in nouns.senses(noun) if any(is_a(one, kind) for kind in _OF_NUMBERS))


@functools.lru_cache(maxsize=4096)
def operation_named(noun: str) -> str | None:
    """Which operation a noun names: "greatest common factor" names what "greatest common divisor" does, as WordNet has them for one."""
    name = noun.replace("_", " ")
    # WordNet groups the arithmetic mean with expectation. A distribution
    # would also need the weights, so keep this spelling an exact alias.
    if name == "arithmetic mean":
        return "mean"
    names = OPERATIONS.keys() or OPERATIONS["sum"] and OPERATIONS.keys()
    if name in names:
        return name
    mine = _senses(noun)
    if not mine:
        return None
    for one in names:
        if mine & _senses(one.replace(" ", "_")):
            return one
    # A compound such as "mean deviation" must match as a whole.
    return "mean" if any(noun in _defined_by(sense) for sense in _senses("mean")) else None


def _defined_by(sense: int) -> list[str]:
    from core.language.what_a_word_names import _nouns

    nouns = _nouns()
    return [] if nouns is None else re.findall(r"[a-z]+", nouns.definition_at(sense).split(" of ")[0].lower())


_KINDS = ("integer", "number", "prime", "digit", "multiple", "divisor", "power", "value", "solution", "square", "cube", "pair")


@functools.lru_cache(maxsize=4096)
def kind_named(noun: str) -> str | None:
    if noun in _KINDS:
        return noun
    mine = _senses(noun)
    for one in ("divisor", "solution", "integer", "prime", "multiple", "digit"):
        if mine & _senses(one):
            return one
    return None


@functools.lru_cache(maxsize=1024)
def verb_is(verb: str, other: str) -> bool:
    from core.language.what_a_word_names import _verbs

    verbs = _verbs()
    return verb == other or verbs is not None and bool(set(verbs.senses(verb)) & set(verbs.senses(other)))


@functools.lru_cache(maxsize=1024)
def asks_for(verb: str) -> bool:
    """Whether a verb asks for something to be found out or said."""
    from core.language.what_a_word_names import can_be_reckoning

    return any(verb_is(verb, one) for one in ("find", "determine", "calculate", "evaluate", "state")) or bool(can_be_reckoning(verb)) and any(verb_is(verb, one) for one in ("name", "give"))


@functools.lru_cache(maxsize=256)
def which_end(word: str) -> int:
    """1 for a word that asks for the greatest, -1 for one that asks for the least, 0 for another."""
    from core.language.what_a_word_names import degree_of, opposites

    if word in ("most", "maximum"):
        return 1
    if word in ("least", "minimum", "fewest"):
        return -1
    for base in degree_of(word) or ():
        if base in ("large", "great", "big", "high"):
            return 1
        if (opposites(base) or frozenset()) & {"large", "great", "big", "high", "many"}:
            return -1
    return 0


# ---- things that hold of a number

@dataclass(frozen=True, slots=True)
class NumberProperty:
    expression: Any
    test: Callable[[Any], bool]

    def __call__(self, known: dict[Any, Any]) -> bool:
        value = self.expression.subs(known) if self.expression.free_symbols else self.expression
        if value.free_symbols:
            raise NoOneValueError("a letter that is left open")
        return bool(self.test(value))


def holds_where(expression: Any, test: Callable[[Any], bool]) -> Condition:
    """That a test holds of what an expression comes to."""
    return Condition(tests=((frozenset(expression.free_symbols), NumberProperty(expression, test)),))


def divides(by: Any, number: Any) -> Condition:
    from core.reasoning.numbers_described import polynomials_divided

    if by.free_symbols and number.free_symbols and not by.is_Symbol and (left := polynomials_divided(by, number)) is not None:
        return Condition(tuple(left))
    if by.is_Integer and by != 0:
        test = RemainderTest(number, 0, int(abs(by)))
        return Condition(tests=((frozenset(number.free_symbols), test),), whole=number.is_Symbol)
    def tried(known: dict[Any, Any]) -> bool:
        one, other = by.subs(known), number.subs(known)
        if one.free_symbols or other.free_symbols:
            raise NoOneValueError("a letter that is left open")
        return bool(one != 0 and one.is_integer and (OPERATIONS["remainder"](other, abs(one)) == 0 if other.is_integer else False))
    reach: tuple[Any, ...] = ()
    if by.is_Symbol and number.is_Integer and number != 0:
        import sympy as sp

        reach = sp.Ge(by, -abs(number)), sp.Le(by, abs(number))  # nothing larger goes into it
    return Condition(reach, ((frozenset(by.free_symbols | number.free_symbols), tried),), whole=bool(reach or number.is_Symbol and not by.free_symbols))


def remainder_holds(expression: Any, divisor: Any, remainder: Any) -> Condition:
    """Keep an exact remainder test as data when divisor and remainder are fixed."""
    if divisor.is_Integer and remainder.is_Integer and 0 <= remainder < divisor:
        test = RemainderTest(expression, int(remainder), int(divisor))
        return Condition(tests=((frozenset(expression.free_symbols), test),), whole=expression.is_Symbol)
    return holds_where(expression, lambda value: value.is_integer and OPERATIONS["remainder"](value, divisor) == remainder)


def is_prime(value: Any) -> bool:
    import sympy as sp

    return bool(value.is_Integer and value > 1 and sp.isprime(int(value)))


def is_a_power(value: Any, by: int) -> bool:
    import sympy as sp

    if not value.is_Integer or value < 0 and by % 2 == 0:
        return False
    root, exact = sp.integer_nthroot(abs(int(value)), by)
    return bool(exact)


#: What an adjective says of a number. Each is the engine's own test under its own name.
TESTS: dict[str, Callable[[Any], bool]] = {
    "even": lambda one: one.is_Integer and one % 2 == 0, "odd": lambda one: one.is_Integer and one % 2 == 1, "prime": is_prime,
    "composite": lambda one: bool(one.is_Integer and one > 1 and not is_prime(one)), "whole": lambda one: bool(one.is_Integer), "integral": lambda one: bool(one.is_Integer),
    "rational": lambda one: bool(one.is_rational), "real": lambda one: bool(one.is_real),
}


BOUNDS = {"positive": (1, None), "negative": (None, -1), "nonnegative": (0, None), "nonpositive": (None, 0), "natural": (1, None)}


SAME_THING = frozenset({"possible", "distinct", "different", "such", "given", "following", "real", "total", "only", "quadratic", "above"})


def with_this(things: Things, cond: Condition) -> Things:
    """The same things with something said of the letter that stands for one of them."""
    import sympy as sp

    low = high = None
    tests: list[Test] = [test for _, test in cond.tests]
    for relation in cond.relations:
        if isinstance(relation, (sp.Lt, sp.Le, sp.Gt, sp.Ge, sp.Eq)) and relation.free_symbols == {things.letter}:
            try:
                region = relation.as_set() if not isinstance(relation, sp.Eq) else sp.solveset(relation, things.letter, sp.S.Reals)
                if region.inf.is_finite:
                    low = region.inf if low is None else max(low, region.inf)
                if region.sup.is_finite:
                    high = region.sup if high is None else min(high, region.sup)
            except (NotImplementedError, AttributeError, TypeError, ValueError):
                pass
        tests.append(StatedNumberRelation(relation))
    kept = things.also(*tests, low=low, high=high, said=things.said + cond.relations)
    if cond.low is not None:
        kept = kept.also(low=cond.low)
    return replace(kept, whole=True) if cond.whole else kept


@dataclass(frozen=True, slots=True)
class StatedNumberRelation:
    relation: Any

    def __call__(self, known: dict[Any, Any]) -> bool:
        from core.reasoning.numbers_that_fit import _so

        came = _so(self.relation.subs(known))
        if came is None:
            raise NoOneValueError("a letter that is left open")
        return came


def member_of(value: Any, things: Things) -> Condition:
    """That a value is one of the things described."""
    extra = set().union(*(row.free_symbols for row in things.said))
    if things.goes_into is not None:
        extra.update(getattr(things.goes_into, "free_symbols", ()))
    letters = frozenset(value.free_symbols | (extra - {things.letter}))
    if (things.listed is None and is_value(value) and not getattr(value, "is_Matrix", False)
            and things.whole and things.goes_into is None and things.many is None
            and not things.in_a_row and all(isinstance(test, (RemainderTest, StatedNumberRelation)) for test in things.tests)):
        import sympy as sp

        bounds = tuple(check(value, limit) for check, limit in ((sp.Ge, things.low), (sp.Le, things.high)) if limit is not None)
        tests: list[tuple[frozenset[Any], Test]] = [(letters, RemainderTest(value, 0, things.every))]
        for test in things.tests:
            transferred = moved_to(test, things.letter, value)
            evidence = transferred.relation if isinstance(transferred, StatedNumberRelation) else transferred.expression
            tests.append((frozenset(evidence.free_symbols), transferred))
        return Condition(bounds, tuple(tests), whole=bool(value.is_Symbol), low=things.low if value.is_Symbol else None)

    def tried(known: dict[Any, Any]) -> bool:
        one = value.subs(known)
        if one.free_symbols:
            raise NoOneValueError("a letter that is left open")
        return _fits(one, things, known)
    return Condition(tests=((letters, tried),), whole=things.whole and value.is_Symbol, low=things.low if value.is_Symbol else None)


# ---- the grammar

Way = tuple[Any, int, State]


# ---- helpers of the grammar

def is_value(one: Any) -> bool:
    import sympy as sp

    return isinstance(one, (sp.Expr, sp.MatrixBase))


@functools.lru_cache(maxsize=512)
def tex_of(tex: str, functions: frozenset[str], scalar_factors: frozenset[str] = frozenset()) -> Written | None:
    try:
        found = read_tex(tex.rstrip(" .,;?"), functions=functions, scalar_factors=scalar_factors)
    except NotReadError:
        return None
    if not found.units and any(one is ... for one in found.statements) and (whole := gone_on(found.statements)) is not None and len(whole) <= 1000:
        # "3, 6, 9, ..., 60": the ones the dots stand for are put in.
        found = replace(found, statements=list(whole))
    if found.units or any(isinstance(one, Named) or one is ... for one in found.statements):
        return None
    return found


def gone_on(found: Sequence[Any]) -> tuple[Any, ...] | None:
    """Values set side by side, with those that "..." stands for put in where they go on evenly."""
    if ... not in found:
        return tuple(found) if all(map(is_value, found)) else None
    at = found.index(...)
    before, after = found[:at], found[at + 1:]
    if at < 2 or not after or not all(one is not ... and is_value(one) and one.is_Integer for one in (*before, *after)):
        return None
    step = before[1] - before[0]
    many = (after[-1] - before[0]) / step + 1 if step != 0 else 0
    if not getattr(many, "is_Integer", False) or not len(before) + len(after) <= many <= 100_000:
        return None
    whole = tuple(before[0] + step * one for one in range(int(many)))
    return whole if whole[:at] == tuple(before) and whole[-len(after):] == tuple(after) else None


@functools.lru_cache(maxsize=1024)
def is_a_collection(noun: str) -> bool:
    from core.language.what_a_word_names import _nouns, is_a

    nouns = _nouns()
    return nouns is not None and any(is_a(one, kind) for one in nouns.senses(noun)[:3] for kind in ("collection", "list", "sequence"))


@functools.lru_cache(maxsize=1024)
def names_what_is_written(noun: str) -> bool:
    """Whether a noun can name a piece of mathematics that stands after it: "the expression ...", "the number ..."."""
    from core.language.what_a_word_names import _nouns, is_a

    nouns = _nouns()
    return nouns is not None and any(is_a(one, kind) for one in nouns.senses(noun)
                                     for kind in ("mathematical_statement", "number", "mathematical_relation", "variable", "quantity", "mathematical_notation", "set"))


def end_of_two(word: str) -> int:
    from core.language.what_a_word_names import degree_of, opposites

    if which_end(word):
        return which_end(word)
    for base in degree_of(word) or ():
        if base in ("large", "great", "big"):
            return 1
        if (opposites(base) or frozenset()) & {"large", "great", "big"}:
            return -1
    return 0


def number_in(words: Sequence[Word], at: int) -> tuple[int | None, int]:
    word = words[at]
    if word.text.isdigit():
        return int(word.text), at + 1
    many = read_spoken_integer(word.low) if word.tag == "CD" else None
    return many, at + 1


def is_power_of(one: Any, base: int) -> bool:
    if not one.is_Integer or one < 1:
        return False
    number = int(one)
    while number % base == 0:
        number //= base
    return number == 1


def not_so(cond: Condition) -> Condition:
    """That not all of what a condition says holds."""
    import sympy as sp

    if len(cond.relations) == 1 and not cond.tests and isinstance(cond.relations[0], (sp.Lt, sp.Le, sp.Gt, sp.Ge)):
        one = cond.relations[0]
        other = {sp.Lt: sp.Ge, sp.Le: sp.Gt, sp.Gt: sp.Le, sp.Ge: sp.Lt}[type(one)]
        return Condition((other(one.lhs, one.rhs, evaluate=False),))

    if not cond.tests:
        return Condition((sp.Not(sp.And(*cond.relations), evaluate=False),))
    letters, tried = cond.as_test()
    return Condition(tests=((letters, lambda known: not tried(known)),))


def moved_to(test: Test, old: Any, new: Any) -> Test:
    if isinstance(test, (RemainderTest, NumberProperty, RadixCount)):
        return replace(test, expression=test.expression.xreplace({old: new}))
    if isinstance(test, StatedNumberRelation):
        return replace(test, relation=test.relation.xreplace({old: new}))
    return lambda known: test({**known, old: known[new]})


def compared(size: int, sign: str, many: Any) -> bool:
    return {"==": size == many, ">=": size >= many, "<=": size <= many, ">": size > many, "<": size < many}[sign]


def counted(one: Any, things: Things, test: Callable[[int], bool]) -> Condition:
    """How many of the things there are where the letters stand for numbers."""
    def tried(known: dict[Any, Any]) -> bool:
        value = one.subs(known)
        if not value.is_Integer:
            return False
        bound = replace(things, high=abs(value) if things.high is None else things.high, low=things.low if things.low is not None else 1)
        return bool(test(len(all_of(bound, known))))
    return Condition(tests=((frozenset(one.free_symbols), tried),))


def definitions(cond: Condition, known: Mapping[str, Any]) -> tuple[dict[str, Any], Condition]:
    """Relations that define a function, apart from those that state something."""
    import sympy as sp

    functions, rest = {}, []
    for one in cond.relations:
        side = one.lhs if isinstance(one, sp.Eq) else None
        if isinstance(side, sp.core.function.AppliedUndef) and all(each.is_Symbol for each in side.args) and len(set(side.args)) == len(side.args) \
                and side.func.__name__ not in functions and side.func.__name__ not in known:
            functions[side.func.__name__] = (side.args, one.rhs)
        else:
            rest.append(one)
    return functions, replace(cond, relations=tuple(rest))
