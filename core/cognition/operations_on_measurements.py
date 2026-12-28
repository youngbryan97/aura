"""Bind named measurements to the ordinary grammar of mathematical operations."""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import sympy as sp

from core.cognition.polynomial_domain import proved_value_of_expression
from core.cognition.sentences_about_amounts import (
    _figure,
    _name,
    _NotReadError,
    _pieces,
    _qualities,
    _Story,
)
from core.cognition.what_a_phrase_comes_to import asked_in_numbers
from core.cognition.words_of_numbers import Word, operation_named, verb_is
from core.engineering.units import DIMENSIONLESS, LENGTH, MASS, TIME, Dimension, rational_unit_scale
from core.learning.semantic_context_binding import BindingContext, BindingRole, ContextReferent

# A word like "long" can name a duration or a length. Its unit settles which.
_PROPERTIES = {
    "length": LENGTH, "width": LENGTH, "height": LENGTH, "depth": LENGTH,
    "duration": TIME, "age": TIME, "weight": MASS, "mass": MASS,
}
_SCOPE = ("story",)
_LETTERS = "xyzpqrtu"


def _holder(words: Sequence[Any]) -> str:
    """One whole nominal, with any compounds and adjectives attached to its head."""
    if words and words[0].lower_ in ("the", "a", "an"):
        words = words[1:]
    if (not words or words[-1].pos_ not in ("NOUN", "PROPN")
            or any(one.dep_ not in ("amod", "compound") or one.head not in words for one in words[:-1])):
        raise _NotReadError("incomplete measurement holder")
    return _name(words)


def _check_facts(facts: Sequence[Any], story: _Story) -> None:
    """Require a named subject and account for every word in the source of each measurement."""
    by_position = {one.at: one for one in story.measures.values()}
    for sentence in facts:
        words = [one for one in sentence if not one.is_space]
        if words and words[-1].text == ".":
            words.pop()
        root = next((i for i, word in enumerate(words) if word.dep_ == "ROOT"), None)
        if not root or words[root].lemma_ not in ("be", "measure", "weigh") or words[root - 1].dep_ != "nsubj":
            raise _NotReadError("unread measurement premise")
        whose = _holder(words[:root])
        for piece in _pieces(words[root + 1:]):
            if len(piece) < 2 or (measurement := by_position.pop(piece[1].i, None)) is None:
                raise _NotReadError("unbound measure")
            if measurement.key[0] != whose or _figure(piece[0]) != measurement.many:
                raise _NotReadError("wrong measurement source")
            if len(piece) == 2 or (len(piece) == 3 and piece[2].tag_ in ("JJ", "RB")
                                   and _qualities(measurement.key[1]) & _qualities(piece[2].lemma_.lower())):
                continue
            if len(piece) < 5 or piece[2].tag_ not in ("JJR", "RBR") or piece[3].lower_ != "than":
                raise _NotReadError("unsupported qualification")
            _holder(piece[4:])
    if by_position:
        raise _NotReadError("unaccounted measurement")


def _dimension(expression: sp.Expr, dimensions: Mapping[sp.Symbol, Dimension]) -> Dimension:
    if expression in dimensions:
        return dimensions[expression]
    if isinstance(expression, sp.Rational):
        return DIMENSIONLESS
    if isinstance(expression, sp.Pow) and isinstance(expression.exp, sp.Integer) and abs(expression.exp) <= 8:
        return _dimension(expression.base, dimensions) ** int(expression.exp)
    if isinstance(expression, sp.Mul):
        return math.prod((_dimension(term, dimensions) for term in expression.args), start=DIMENSIONLESS)
    if isinstance(expression, sp.Add):
        parts = {_dimension(term, dimensions) for term in expression.args}
        if len(parts) == 1:
            return parts.pop()
    raise _NotReadError("expression has no established dimension")


def _context(story: _Story, document: Any) -> tuple[BindingContext, dict[sp.Symbol, Dimension], list[sp.Eq]]:
    dimensions: dict[sp.Symbol, Dimension] = {}
    constants, referents = {}, {}
    for symbol, measure in story.measures.items():
        try:
            scale, dimension = rational_unit_scale(measure.root)
        except (KeyError, ValueError) as error:
            raise _NotReadError(measure.written) from error
        whose, what = measure.key
        properties = [name for name, expected in _PROPERTIES.items() if dimension == expected and name in _qualities(what)]
        amount = story.amounts.get(measure.key)
        if not whose or amount is None or len(properties) != 1 or dimensions.setdefault(amount, dimension) != dimension:
            raise _NotReadError("uncertain property or dimension")
        dimensions[symbol] = dimension
        constants[symbol] = sp.Rational(measure.many * scale)
        source = document[measure.at - 1:measure.at + 1]
        referents.setdefault(amount, ContextReferent(
            "amount", amount.name, dimension.symbol(), f"{source.start_char}:{source.end_char}",
            scope=_SCOPE, available_from=measure.at, aliases=(whose, whose.split()[-1]), attributes={"property": properties[0]},
        ))
    premises = []
    for rule in story.rules:
        if _dimension(rule.lhs, dimensions) != _dimension(rule.rhs, dimensions):
            raise _NotReadError("dimension mismatch in premise")
        premises.append(sp.Eq(rule.lhs.xreplace(constants), rule.rhs.xreplace(constants), evaluate=False))
    # Algebra alone would also prove consequences of a negative length.
    solutions = sp.linsolve(premises, list(story.amounts.values()))
    if not solutions or any(value.is_nonnegative is not True for value in next(iter(solutions))):
        raise _NotReadError("unsettled or impossible measurement")
    context = BindingContext(tuple(referents.values()), {dim.symbol(): None for dim in dimensions.values()})
    return context, dimensions, premises


def _references(noun: Any) -> Iterator[tuple[int, int, str]]:
    """The holders in 'the width of the board', 'the board's width' or 'the widths of A and B'."""
    of = [child for child in noun.children if child.dep_ == "prep" and child.lower_ == "of"]
    possessors = [child for child in noun.children if child.dep_ == "poss"]
    if len(of) + len(possessors) != 1:
        raise _NotReadError("ambiguous property")
    if of:
        holders = [child for child in of[0].children if child.dep_ == "pobj"]
        if len(holders) != 1 or of[0].i != noun.i + 1 or holders[0].i <= of[0].i:
            raise _NotReadError("unread owner")
        start = noun.i - int(noun.i > 0 and noun.doc[noun.i - 1].lower_ == "the")
        end = holders[0].i + 1
        yield start, end, _holder(noun.doc[of[0].i + 1:end])
        if noun.tag_ == "NNS":
            joined = [child for parent in (noun, holders[0]) for child in parent.children if child.dep_ == "conj"]
            if len(joined) != 1 or end >= len(noun.doc) or noun.doc[end].lower_ != "and" or joined[0].i <= end:
                raise _NotReadError("unresolved plural reference")
            yield end + 1, joined[0].i + 1, _holder(noun.doc[end + 1:joined[0].i + 1])
        return
    owner = possessors[0]
    if noun.tag_ != "NN" or owner.i + 2 != noun.i or noun.doc[owner.i + 1].tag_ != "POS":
        raise _NotReadError("incomplete possessive")
    start = owner.left_edge.i
    yield start, noun.i + 1, _holder(noun.doc[start:owner.i + 1])


def _words(sentence: Any, properties: Sequence[Any], context: BindingContext, dimensions: dict[sp.Symbol, Dimension],
           premises: list[sp.Eq]) -> tuple[list[Word], set[sp.Symbol]]:
    words, occurrences = [], set()
    at = sentence.start
    references = ((word, span) for word in properties for span in _references(word))
    for noun, (start, end, whose) in references:
        if start < at or end > sentence.end or len(occurrences) >= len(_LETTERS):
            raise _NotReadError("overlapping or excessive references")
        property_name = noun.lemma_.lower()
        role = BindingRole(f"{start}:{end}", "operand", _PROPERTIES[property_name].symbol(),
                           scope=_SCOPE, tick=noun.i, agreement={"property": property_name})
        candidates = context.alias_candidates(whose, role)
        if len(candidates) != 1:
            raise _NotReadError("unresolved operand")
        amount = sp.Symbol(candidates[0][1])
        # Each occurrence remains distinct through parsing, including x/x when x could be zero.
        name = _LETTERS[len(occurrences)]
        letter = sp.Symbol(name)
        occurrences.add(letter)
        dimensions[letter] = dimensions[amount]
        premises.append(sp.Eq(letter, amount, evaluate=False))
        words.extend(Word(token.text, token.lemma_.lower(), token.tag_) for token in sentence.doc[at:start] if not token.is_space)
        words.append(Word(name, name, "MATH", name))
        at = end
    words.extend(Word(token.text, token.lemma_.lower(), token.tag_) for token in sentence.doc[at:sentence.end] if not token.is_space)
    return words, occurrences


def expression_asked(sentence: Any, facts: Sequence[Any], story: _Story) -> tuple[sp.Expr, str] | None:
    """Check every complete numerical reading against the same typed, source-bound facts."""
    properties = [word for word in sentence if word.tag_ in ("NN", "NNS") and word.lemma_.lower() in _PROPERTIES]
    if not properties:
        return None
    if len(properties) == 1 and not any(word.tag_ in ("NN", "NNS") and operation_named(word.lemma_.lower())
                                        and any(child.lower_ in ("of", "between") for child in word.children) for word in sentence):
        return None
    if not 1 <= len(story.rules) <= 14:
        raise _NotReadError("premises outside proof bounds")
    if any(word.dep_ == "neg" or word.tag_ == "MD" or word.is_punct and word.text != "?" for word in sentence):
        raise _NotReadError("qualified question")
    _check_facts(facts, story)
    context, dimensions, premises = _context(story, sentence.doc)
    words, occurrences = _words(sentence, properties, context, dimensions, premises)
    if not occurrences or len(words) > 32 or len(premises) > 15:
        raise _NotReadError("measurement expression outside bounds")
    # In a/(b/c) the reduced denominator no longer witnesses the requirement c != 0.
    divisions = sum(operation_named(word.lemma) in {"ratio", "quotient", "reciprocal"} or verb_is(word.lemma, "divide")
                    for word in words if word.tag != "MATH")
    if divisions > 1:
        raise _NotReadError("nested divisors need separate proofs")
    if any(word.tag == "CD" or word.tag in ("JJ", "JJR", "JJS") and not operation_named(word.lemma)
           and (i + 1 == len(words) or not operation_named(f"{word.low}_{words[i + 1].lemma}"))
           for i, word in enumerate(words)):
        raise _NotReadError("unsupported number or qualification")
    read = asked_in_numbers([words])
    if read is None:
        raise _NotReadError("no complete expression")
    answers = set()
    for state in read.ways:
        if (state.asked is None or state.asked[0] != "value" or state.earlier or state.form or state.relations
                or state.tests or state.required_nonzero or state.things or state.figures or state.units):
            raise _NotReadError("unsupported condition")
        expression = state.asked[1]
        if not isinstance(expression, sp.Expr) or expression.free_symbols != occurrences:
            raise _NotReadError("uncovered operand")
        dimension = _dimension(expression, dimensions)
        value = proved_value_of_expression(expression, tuple(premises))
        if value is None:
            raise _NotReadError("no verified value")
        answers.add((value, "" if dimension.dimensionless else dimension.symbol()))
    if len(answers) != 1:
        raise _NotReadError("readings differ")
    return answers.pop()
