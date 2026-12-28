"""Bind a collective description to a written sequence of coordinates.

The type of a member and the number of members have independent evidence.
The collective noun's dictionary sense supplies a cardinality. Its complement
is parsed as an ordinary scalar domain. The notation supplies the order.
"""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING

from core.cognition.number_projections import introduce
from core.cognition.words_of_numbers import OrderedNumbers, State, Way, _senses
from core.reasoning.numbers_that_fit import Things
from core.utils.english_cardinals import read_spoken_integer

if TYPE_CHECKING:
    from core.cognition.what_a_phrase_comes_to import _Reader


@lru_cache(maxsize=256)
def _arity(noun: str) -> int | None:
    """Require agreement of the cardinal modifiers of set senses."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import _nouns, is_a

    nouns = _nouns()
    if nouns is None:
        return None
    sizes = set()
    for sense in _senses(noun):
        if not is_a(sense, "set"):
            continue
        gloss = nouns.definition_at(sense).partition(";")[0]
        doc = parse(gloss)
        if doc is None:
            return None
        numerals = [w for w in doc if w.pos_ == "NUM"]
        if len(numerals) != 1 or numerals[0].dep_ != "nummod" or numerals[0].head.tag_ != "NNS":
            return None
        # The numeral must quantify the direct members. In a description
        # of a product as elements common to two sets it counts the inputs.
        members = numerals[0].head
        if (members.dep_ != "pobj" or members.head.dep_ != "prep"
                or members.head.head.dep_ != "ROOT" or any(numerals[0].children)):
            return None
        size = read_spoken_integer(numerals[0].text)
        if size is None or not 2 <= size <= 8:
            return None
        sizes.add(size)
    return sizes.pop() if len(sizes) == 1 else None


def _members(reader: _Reader, at: int, state: State) -> Iterator[Way]:
    token = reader.word(at)
    if token.tag == "MATH" and "," in token.tex:
        for group, end, now in reader.term(at, state):
            if isinstance(group, OrderedNumbers) and all(v.is_Symbol for v in group.coordinates):
                yield group, end, now


def _description(reader: _Reader, at: int) -> tuple[int, int] | None:
    at += int(reader.word(at).tag == "DT")
    at += int(reader.word(at).low == "ordered")
    if not reader.said(at + 1, "of") or not reader.word(at).tag.startswith("NN"):
        return None
    size = _arity(reader.word(at).lemma)
    return (size, at + 2) if size else None


def _bind(reader: _Reader, members: OrderedNumbers, domain: Things, at: int, state: State) -> Iterator[Way]:
    if domain.named_letter:
        return
    after = introduce(state, members.coordinates, domain)
    if after is None:
        return
    yield members, at, after
    for condition, end, last in reader.said_after(members.coordinates, at, after):
        yield members, end, last.holding(condition)


def named_group(reader: _Reader, at: int, state: State) -> Iterator[Way]:
    """A domain followed by the ordered names that instantiate it."""
    # A group must have coordinate notation. Only consult a collective
    # noun's senses once the formal grammar has supplied that evidence.
    for cut in range(at + 3, len(reader.words)):
        for group, end, now in _members(reader, cut, state):
            description = _description(reader, at)
            if description is None:
                return
            size, first = description
            if first >= cut or len(group.coordinates) != size:
                continue
            # Close the member phrase at the tuple boundary so its scalar
            # reader cannot take the whole tuple for the name of one value.
            domain_reader = type(reader)(reader.words[first:cut], reader.functions)
            for domain, stop, held in domain_reader.noun_phrase(0, now):
                if stop == cut - first and isinstance(domain, Things):
                    yield from _bind(reader, group, domain, end, held)


def declaration(reader: _Reader, at: int, state: State) -> Iterator[tuple[State, int]]:
    """A written group can also precede its type in a declaration."""
    for group, end, came in _members(reader, at, state):
        if reader.word(end).lemma != "be":
            continue
        description = _description(reader, end + 1)
        if description is None or description[0] != len(group.coordinates):
            continue
        for domain, stop, now in reader.noun_phrase(description[1], came):
            if isinstance(domain, Things):
                for _, final, held in _bind(reader, group, domain, stop, now):
                    yield held, final
