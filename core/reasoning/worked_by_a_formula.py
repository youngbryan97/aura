"""A quantity somebody asks for, worked out by a formula from the quantities they gave.

She had 23 reviewed formulas of physics, chemistry and geometry (core/reasoning/computational_models.py), each with its units,
what it supposes and a cited reference, and no question ever reached them: until 27 December 2026 only an experiment and its
tests used them. "What is the kinetic energy of a 0.15 kg ball at 40 m/s?" went to her language model, which did the sum itself.

Nothing here knows a subject. A question's numbers are read with their units (core/engineering/units.py). A formula fits where
the quantities given are exactly what it takes, each measuring what that input measures, so a mass never stands for a length and
a number that nothing uses means the formula is not the one. It may be turned round to work out any of its letters. What the
question asks for has to be what the formula works out, by her entailment reader. An input nobody gave may be a constant of
nature where one alone measures it and is named for what the formula is about. Where two readings give two answers, there is none.
"""
from __future__ import annotations

import functools
import itertools
import logging
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.engineering.units import Dimension, dimension_of, named_dimension, parse_quantity
from core.utils.english_cardinals import read_spoken_integer

logger = logging.getLogger("Aura.Reasoning.WorkedByAFormula")

__all__ = ["Given", "Relation", "WorkedByAFormula", "quantities_given", "reviewed_relations", "worked_by_a_formula"]

#: How sure her reader has to be that a question asks for what a formula works out: more likely than not.
MORE_LIKELY_THAN_NOT = 0.5
#: How sure it has to be which of several things was asked for: nineteen times in twenty.
SURE = 0.95
#: The longest question read for a formula, in characters.
LONGEST = 1200
#: The most words after a number that can be its unit: "kilograms per cubic meter".
_UNIT_WORDS = 6

_NUMBER = re.compile(r"(?<![\w.,^/])[-−]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[x×]\s*10\s*\^?\s*\(?([-−]?\d+)\)?|[eE][-+]?\d+)?")
_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
Follows = Callable[[str, list[str]], list[float] | None]


@dataclass(frozen=True)
class Given:
    """A number as it was written, in SI base units, and what it measures."""

    written: str
    value: float
    measures: Dimension
    span: tuple[int, int]
    #: Its scale does not start at zero, as Celsius does not.
    offset: bool = False


@dataclass(frozen=True)
class Relation:
    """One formula that works out one quantity from others."""

    target: str
    expression: Any
    units: dict[str, str]
    words: dict[str, tuple[str, ...]]
    written: str
    about: str
    supposes: tuple[str, ...]
    where: str
    nonnegative: frozenset[str] = frozenset()

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(sorted(s.name for s in self.expression.free_symbols))


@dataclass(frozen=True)
class WorkedByAFormula:
    """What the formula comes to, and what it rests on."""

    asked: str
    span: tuple[int, int]
    what: str
    value: float
    unit: str
    written: str
    given: tuple[tuple[str, str], ...]
    supposes: tuple[str, ...]
    where: str
    option: str = ""
    sure: float = field(default=0.0, compare=False)

    @property
    def amount(self) -> str:
        return f"{self.value:.6g} {self.unit}".strip()

    @property
    def answer(self) -> str:
        return f"The {self.what} is {self.amount}." + (f" That is option ({self.option})." if self.option else "")

    @property
    def scope(self) -> str:
        told = ", ".join(f"{name} = {said}" for name, said in self.given)
        held = f" It holds for {' and '.join(self.supposes)}." if self.supposes else ""
        return f"Worked out by {self.written}, with {told}.{held}"


def _in_symbols(words: str) -> str:
    """A unit as words write it ("kilograms per cubic meter", "m s⁻²"), as symbols do."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda raised: "^" + raised[0].translate(_RAISED), words.replace("−", "-"))
    text = re.sub(r"\b(square|cubic)\s+(\w+)", lambda m: f"{_singular(m[2])}^{2 if m[1] == 'square' else 3}", text)
    text = re.sub(r"\s+(squared|cubed)\b", lambda m: "^2" if m[1] == "squared" else "^3", text)
    text = re.sub(r"\s+per\s+", "/", text).replace("°C", "degC").replace("°F", "degF").replace("Ω", "ohm").replace("Ω", "ohm")
    return re.sub(r"\s*([/·*^])\s*", r"\1", re.sub(r"[A-Za-z]{3,}", lambda word: _singular(word[0]), text)).strip()


@functools.lru_cache(maxsize=512)
def _is_a_unit(symbol: str) -> bool:
    try:
        dimension_of(symbol)
    # not a failure: letters that are no unit measure nothing.
    except (KeyError, ValueError, ZeroDivisionError):
        return False
    return True


def _singular(word: str) -> str:
    lowered = word if _is_a_unit(word) else word.lower()
    return lowered[:-1] if lowered.endswith("s") and not _is_a_unit(lowered) and _is_a_unit(lowered[:-1]) else lowered


def _unit_after(rest: str, begins: int = 0, small: Collection[int] = ()) -> tuple[str, int]:
    """The unit that ``rest`` begins with, in symbols, and how many characters it takes; ("", 0) where it begins with none.
    ``small`` holds the places in the text where one of the sentence's own small words begins, ``rest`` beginning at ``begins``."""
    hit = re.match(r"[ \u00a0-]?(?=[A-Za-zµμΩΩ°%])", rest)
    if hit is None:
        return "", 0
    ends = [m.end() for m in itertools.islice(re.finditer(r"\S+", rest), _UNIT_WORDS)]
    for end in reversed(ends):
        words = rest[hit.end():end].rstrip(".,;:!?")
        while words and words.count(")") > words.count("("):
            words = words[:-1].rstrip(".,;:!?")
        if words.count("(") != words.count(")") or re.search(r"[,;:!?]|\.\s", words):
            continue
        # A small word of the sentence is no unit, alone or beside one: "5 in a row", "6 m in".
        if any(begins + hit.end() + word.start() in small and _is_a_unit(word[0]) for word in re.finditer(r"\S+", words)):
            continue
        symbol = _in_symbols(words)
        if not re.fullmatch(r"[A-Za-zµμ%0-9^/·*() -]+", symbol):
            continue
        if _is_a_unit(symbol):
            return symbol, hit.end() + len(words)
    return "", 0


def quantities_given(said: str) -> tuple[Given, ...] | None:
    """Every number written in digits in ``said``, with its unit; one without a unit measures nothing. None where one cannot
    be read as a quantity."""
    from core.language.english_grammar import parse

    doc = parse(said)
    if doc is None:
        return None
    # "5 in a row" gives no length: a small word of English that is spelled like a unit is the word where the grammar has it so.
    small = {word.idx for word in doc if word.is_stop and word.pos_ in {"ADP", "DET", "SCONJ", "CCONJ", "PART", "AUX", "PRON", "ADV"}}
    out: list[Given] = []
    for number in _NUMBER.finditer(said):
        digits = number[0].replace(",", "").replace("−", "-")
        power = 0
        if number[1]:
            digits, power = re.split(r"\s*[x×]", digits)[0], int(number[1].replace("−", "-"))
        value = float(digits) * 10.0 ** power
        rest = said[number.end():]
        symbol, taken = _unit_after(rest, number.end(), small)
        try:
            read = parse_quantity(f"{value!r} {symbol}")
        except (KeyError, ValueError):
            return None
        out.append(Given((number[0] + rest[:taken]).strip(), read.value, read.dimension, (number.start(), number.end() + taken),
                         symbol in {"degC", "degF"}))
    return tuple(out)


def _words_of(name: str) -> str:
    return name.partition(".")[0].replace("_", " ")


@functools.lru_cache(maxsize=1)
def reviewed_relations() -> tuple[Relation, ...]:
    """Her reviewed formulas, each turned round to work out every letter of it that can be told from the rest."""
    import sympy as sp

    from core.reasoning.computational_models import MODEL_CELLS
    from core.reasoning.read_as_mathematics import read_expression

    out: list[Relation] = []
    for cell in MODEL_CELLS.values():
        if all(dimension_of(unit if unit != "count" else "").dimensionless for _, unit in cell.inputs):
            continue  # sums of bare numbers are read by those of her readers that read what the numbers count
        letters = {name: sp.Symbol(name) for name, _ in cell.inputs}
        said = _words_of(cell.identity)
        target = sp.Symbol("it")
        expression = read_expression(cell.expression)
        units = {**dict(cell.inputs), "it": cell.output_unit}
        plain = {name: named_dimension(dimension_of(unit if unit != "count" else "")) for name, unit in units.items()}
        words = {name: tuple(dict.fromkeys([*([name] if len(name) > 2 and name.isalpha() else []), measured]))
                 for name, measured in plain.items() if name != "it"}
        words["it"] = (said, said.split()[-1], plain["it"])
        shared = dict(units=units, words=words, written=f"{said} = {cell.expression.replace('**', '^')}", about=said,
                      supposes=tuple(_words_of(one) for one in cell.assumptions), where=cell.reference,
                      nonnegative=frozenset((*cell.nonnegative, *cell.positive)))
        out.append(Relation("it", expression, **shared))
        for name, letter in letters.items():
            if sp.Eq(target, expression).count(letter) != 1:
                continue
            solved = [one for one in sp.solve(sp.Eq(target, expression), letter) if not one.has(sp.I)]
            # A square has two roots; of a quantity that is never below zero, one of them.
            if len(solved) == 2 and name in shared["nonnegative"] | _never_negative(cell, name):
                solved = [one for one in solved if one.subs({s: 1 for s in one.free_symbols}) > 0]
            if len(solved) == 1:
                out.append(Relation(name, solved[0], **shared))
    return tuple(out)


def _never_negative(cell: Any, name: str) -> set[str]:
    """A speed asked for is how fast, whichever way: the root above zero is meant where only its square enters."""
    return {name} if re.search(rf"\b{name}\*\*2\b", cell.expression) else set()


@functools.lru_cache(maxsize=1)
def _constants() -> dict[Dimension, tuple[tuple[str, float], ...]]:
    """The constants of nature by what they measure (CODATA, as SciPy has them), without those defined for one system of units."""
    from scipy.constants import physical_constants

    found: dict[Dimension, list[tuple[str, float]]] = {}
    for name, (value, unit, _uncertain) in physical_constants.items():
        if not unit or re.search(r"unit|\bin\b|relationship|conventional|temperature|pressure\)|atmosphere|state", name):
            continue
        symbol = "*".join(re.sub(r"\^", "^", part) for part in unit.split())
        try:
            read = parse_quantity(f"{value!r} {symbol.replace('*', ' ')}")
        except (KeyError, ValueError):
            continue
        found.setdefault(read.dimension, []).append((name, read.value))
    return {measures: tuple(all_of_them) for measures, all_of_them in found.items()}


def _stem(word: str) -> str:
    return word.lower()[:6]


def _the_constant(relation: Relation, name: str) -> tuple[str, float] | None:
    """The one constant of nature an input nobody gave can be: alone in what it measures, and named for what the formula is of."""
    measures = dimension_of(relation.units[name])
    known = _constants().get(measures, ())
    if len(known) != 1:
        return None
    measured = {_stem(word) for word in named_dimension(measures).split()}
    about = {_stem(word) for words in (relation.about, *relation.supposes) for word in words.split()} - measured
    return known[0] if about & ({_stem(word) for word in known[0][0].split()} - measured) else None


def _worked(relation: Relation, given: Sequence[Given]) -> list[tuple[float, tuple[tuple[str, str], ...]]]:
    """What ``relation`` comes to for each way the quantities given can be its inputs, every one of them used."""
    import math

    import sympy as sp

    inputs = relation.inputs
    if not 0 <= len(inputs) - len(given) <= 1:
        return []
    out: list[tuple[float, tuple[tuple[str, str], ...]]] = []
    needs = {name: dimension_of(relation.units[name] if relation.units[name] != "count" else "") for name in inputs}
    for taken in itertools.permutations(inputs, len(given)):
        pairs = list(zip(taken, given, strict=True))
        if any(needs[name] != one.measures for name, one in pairs):
            continue
        # A difference of temperatures is no reading of a thermometer: "30 °C warmer" and "at 30 °C" are written alike.
        if any(one.offset and name != "T" for name, one in pairs) or any(
                one.value < 0 and name in relation.nonnegative for name, one in pairs):
            continue
        values = {name: one.value for name, one in pairs}
        told = [(relation.words["it"][1] if name == "it" else name, one.written) for name, one in pairs]
        for name in set(inputs) - set(taken):
            constant = _the_constant(relation, name)
            if constant is None:
                break
            values[name] = constant[1]
            told.append((name, f"{constant[1]:.6g} {relation.units[name]} (the {constant[0]})"))
        if len(values) != len(inputs):
            continue
        try:
            came = complex(relation.expression.evalf(subs={sp.Symbol(name): value for name, value in values.items()}))
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            continue
        if abs(came.imag) < 1e-12 and math.isfinite(came.real):
            out.append((came.real, tuple(told)))
    return out


def _alike(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b), 1e-300)


def named_in(question: str) -> str:
    """The noun a question names what it wants by: "resistance" of "What is the resistance of the lamp?", "force" of "What net
    force acts on it?", "work" of "How much work is done?". "" where it names none ("How far does it go?")."""
    from core.language.english_grammar import parse

    doc = parse(question)
    asks = next((word for word in doc or () if word.tag_ in {"WDT", "WP", "WRB"}), None)
    if asks is None:
        root = next((word for word in doc or () if word.dep_ == "ROOT"), None)
        wanted = next((word for word in root.children if word.dep_ in {"dobj", "obj"}), None) if root is not None else None
    elif asks.tag_ == "WRB":
        much = asks.head if asks.head.lemma_ in {"much", "many"} else None
        wanted = much.head if much is not None and much.head.pos_ == "NOUN" else None
    elif asks.head.pos_ in {"NOUN", "PROPN"}:
        wanted = asks.head
    else:
        wanted = next((word for word in asks.head.children if word.dep_ == "nsubj" and word.i != asks.i), None)
    return wanted.lemma_.lower() if wanted is not None and wanted.pos_ in {"NOUN", "PROPN"} else ""


def _head_of(name: str) -> str:
    """What a name is the name of: a "drag force" is a force, and the distance gone at an average speed is no speed."""
    return next(iter(name.split(" of ")[0].split()[-1:]), "")


def _figures_in(said: str) -> set[str]:
    """The figures and solids ``said`` names: "pyramid" in "one face of a right pyramid"."""
    from core.language.what_a_word_names import first_sense_is_a

    return {word for word in re.findall(r"[a-z]+", said.lower()) if len(word) > 3 and first_sense_is_a(_singular(word), "plane_figure", "solid")}


def _is_of_such(figures: Collection[str], relation: Relation) -> bool:
    """Whether a formula that holds for one kind of figure is put to that kind. Width times height is not the area of a pyramid's face."""
    from core.language.what_a_word_names import first_sense_is_a

    holds_for = _figures_in(" ".join(relation.supposes))
    return not (figures and holds_for) or any(first_sense_is_a(_singular(one), *holds_for) or _singular(one) in holds_for for one in figures)


def _the_question(said: str, given: Sequence[Given]) -> tuple[str, tuple[int, int]] | None:
    """The one thing asked in ``said``: its question, or the act that asks for a figure; None where it asks more or nothing.
    Its units are read as one word, since her grammar takes the full stop of "at 6 m/s." for an abbreviation's."""
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )

    plain, places, at = "", [], 0
    for one in given:
        for piece, start in ((said[at:one.span[0]], at), ("7 units", None)):
            places += [start + n if start is not None else one.span[0] for n in range(len(piece))]
            plain += piece
        at = one.span[1]
    places += [*range(at, len(said) + 1)]
    plain += said[at:]
    asked = [*(the_questions_put_to_her(plain) or ()), *(the_acts_asked_of_her(plain) or ())]
    if len(asked) != 1 or (begins := plain.lower().find(asked[0].lower())) < 0:
        return None
    ends = begins + len(asked[0])
    span = places[begins], next((one.span[1] for one in given if one.span[0] == places[ends - 1]), places[ends - 1] + 1)
    return said[slice(*span)], span


def _in_the_unit_wanted(value: float, relation: Relation, question: str) -> tuple[float, str]:
    """The value in the unit a question names ("in kilojoules"), else in the unit the formula was reviewed in."""
    from core.engineering.units import convert

    own = relation.units[relation.target]
    measures = dimension_of(own if own != "count" else "")
    for named in re.finditer(r"\bin\s+(?=[A-Za-zµμΩ°])", question):
        symbol, _ = _unit_after(question[named.end():])
        if symbol and dimension_of(symbol) == measures and symbol not in {"degC", "degF"}:
            return value / convert(1.0, symbol)[0], symbol
    return value / convert(1.0, own if own != "count" else "")[0], own if own != "count" else ""


def worked_by_a_formula(request: str, follows: Follows, *, relations: Sequence[Relation] | None = None) -> WorkedByAFormula | None:
    """The quantity ``request`` asks for, where one formula works it out from every quantity it gives; else None. ``follows``
    says how likely each of some statements follows from another. Not on the event loop: her grammar and that reader may load."""
    from core.language.options_offered import options_offered

    if not request.strip() or len(request) > LONGEST or not re.search(r"\d", request):
        return None
    offered = options_offered(request)
    said = request if offered is None else request[:offered.span[0]] + " " * (offered.span[1] - offered.span[0]) + request[offered.span[1]:]
    given = quantities_given(said)
    if not given or all(one.measures.dimensionless for one in given) or (question := _the_question(said, given)) is None:
        return None
    asked, span = question
    # Two quantities can be measured alike and be different things, as work and torque are. A question that names its quantity
    # is answered only by a formula for what bears that name.
    named = named_in(asked)
    # "75 square meters" names no square, so the quantities are taken out before the figures are looked for.
    beside = functools.reduce(lambda text, one: text[:one.span[0]] + " " * (one.span[1] - one.span[0]) + text[one.span[1]:], given, said)
    if any(read_spoken_integer(word) not in (None, 1) for word in re.findall(r"[a-z]+", beside.lower())):
        return None  # "for three and a half hours" is a quantity as well, and it was not taken in
    figures = _figures_in(beside)
    came = [(relation, value, told) for relation in (reviewed_relations() if relations is None else relations)
            if (not named or any(named == _head_of(words) for words in relation.words[relation.target])) and _is_of_such(figures, relation)
            for value, told in _worked(relation, given)]
    if not came:
        return None
    hypotheses = {relation.words[relation.target]: [f"The question asks for the {words}." for words in relation.words[relation.target]]
                  for relation, _, _ in came}
    flat = list(dict.fromkeys(one for many in hypotheses.values() for one in many))
    chances = follows(asked, flat)
    if chances is None:
        return None
    chance = dict(zip(flat, chances, strict=True))
    wanted = [(max((chance[h], -at, words) for at, (h, words) in enumerate(zip(hypotheses[relation.words[relation.target]],
                                                                               relation.words[relation.target], strict=True))),
               relation, value, told) for relation, value, told in came]
    (sure, _, what), relation, value, told = best = max(wanted, key=lambda one: one[0][:2])
    others = [chance[0] for chance, other, came_to, _ in wanted
              if not _alike(value, came_to) or other.units[other.target] != relation.units[relation.target]]
    # One thing is asked for. How sure it is this one, beside what else the same quantities would come to.
    odds = [p / max(1.0 - p, 1e-6) for p in (best[0][0], *others)]
    if sure <= MORE_LIKELY_THAN_NOT or odds[0] / sum(odds) < SURE:
        logger.info("%d readings of the quantities given fit a formula, and which was asked for is not sure; none was taken", len(came))
        return None
    amount, unit = _in_the_unit_wanted(value, relation, said)
    option = ""
    if offered is not None:
        says = [one.label for one in offered.options if _says(one.says, value, dimension_of(relation.units[relation.target]))]
        if len(says) != 1:
            return None
        option, = says
    return WorkedByAFormula(asked, span, what, amount, unit, relation.written, told, relation.supposes, relation.where, option, sure)


def _says(words: str, value: float, measures: Dimension) -> bool:
    """Whether an option says this quantity, as near as the figures it is written with can."""
    read = quantities_given(words)
    if not read or len(read) != 1 or read[0].measures != measures:
        return False
    figures = re.sub(r"\D", "", re.split(r"[eE]|\s*[x×]", _NUMBER.search(words)[0])[0]).strip("0").ljust(2, "0")
    return abs(read[0].value - value) <= 0.5 / int(figures) * abs(read[0].value)
