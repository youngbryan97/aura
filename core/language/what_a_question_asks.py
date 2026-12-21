"""What a question asks for, read from its grammar: a time, a length of time, a count, which of a list, a reason, or
whether and how something was so.

A record answers a question only where it holds what the question asks for. LIVE 20 December 2026 "What was your first
move against Stockfish?", "How long did your last game against Stockfish take?" and "Why did your last game against
Stockfish end in a draw?" were each answered from her record with the same account of her last game: how many moves,
and that it was drawn. Her record held the first move and how long the game took, and holds nothing of why it was drawn.

The interrogative words are English grammar's closed class, and each asks for one kind of thing (Huddleston and Pullum,
The Cambridge Grammar of the English Language, 2002, ch. 10): ``when`` a time, ``where`` a place, ``why`` a reason,
``who`` a person, ``what`` and ``which`` one thing of those there are, and ``how`` a manner. Put before an adjective or an
adverb, ``how`` asks the degree of it, and what a degree measures is WordNet's: "long" measures a duration and a length,
"many" a number, "often" a frequency. An ordinal is spaCy's (``spacy.lang.en.lex_attrs``), and the last is WordNet's
opposite of the first.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

__all__ = ["WhatIsAsked", "leaving_out_what_it_asks", "what_a_question_asks"]

# The interrogative words, each by what it asks for.
_ASKS_FOR = {"when": "when", "where": "where", "why": "why", "how": "how", "what": "which", "which": "which",
             "who": "who", "whom": "who", "whose": "who"}
_INTERROGATIVE_TAGS = frozenset({"WRB", "WP", "WDT", "WP$"})
_NOUNS = frozenset({"NOUN", "PROPN"})
_CONTENT = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "NUM"})


@dataclass(frozen=True)
class WhatIsAsked:
    """What one question asks for."""

    #: "whether", "how", "degree", "when", "where", "why", "which" or "who".
    kind: str
    #: For a degree: what it measures, as WordNet noun concepts ("duration.n.03", "numerousness.n.01").
    measures: frozenset[str] = frozenset()
    #: The noun the question asks of, as (lemma, text): "move" in "What was your first move?", "moves" in "How many moves
    #: did you make?".
    noun: tuple[str, str] | None = None
    #: The noun is adverbial to its clause: "times" in "How many times have you played?".
    noun_is_adverbial: bool = False
    #: An ordinal on that noun: 1 for the first, 2 for the second, -1 for the last.
    nth: int | None = None
    #: An ordinal on the clause itself: "first" in "When did you first play it?".
    nth_of_clause: int | None = None
    #: The clause's verb, as (lemma, text), where the one spoken to does it.
    verb: tuple[str, str] | None = None
    #: The clause's subject, as (lemma, text), where it is a noun, and an ordinal on it.
    subject: tuple[str, str] | None = None
    subject_nth: int | None = None
    #: An ordinal on a distinct possessed activity, as "first" in
    #: "What was the second line of your first haiku?"
    occasion_nth: int | None = None
    #: For "whether": the clause's words beyond its subject, as (lemma, text).
    holds: tuple[tuple[str, str], ...] = ()


def _folded(word: Any) -> tuple[str, str]:
    return str(word.lemma_).casefold(), str(word.text).casefold()


@lru_cache(maxsize=1)
def _ordinals() -> tuple[tuple[str, ...], frozenset[str]]:
    from nltk.corpus import wordnet
    from spacy.lang.en.lex_attrs import _ordinal_words

    ordinals = tuple(str(word) for word in _ordinal_words)
    last = frozenset(antonym.name().casefold() for synset in wordnet.synsets(ordinals[0], "a")
                     for lemma in synset.lemmas() for antonym in lemma.antonyms()) - set(ordinals)
    return ordinals, last


def _nth(word: Any) -> int | None:
    ordinals, last = _ordinals()
    text = str(word.text).casefold()
    if text in ordinals:
        return ordinals.index(text) + 1
    return -1 if text in last else None


def _ordinal_on(word: Any, deps: tuple[str, ...]) -> int | None:
    return next((nth for child in word.children if child.dep_ in deps and (nth := _nth(child)) is not None), None)


@lru_cache(maxsize=256)
def _measured_by(word: str) -> frozenset[str]:
    """What a degree word measures, as WordNet has it: the attributes of the adjective, its derived nouns where it has no
    attribute, and those of the adjectives an adverb is formed from."""
    from nltk.corpus import wordnet

    adjectives = [*wordnet.synsets(word, "a"), *wordnet.synsets(word, "s")]
    adjectives += [pertained.synset() for synset in wordnet.synsets(word, "r") for lemma in synset.lemmas()
                   for pertained in lemma.pertainyms()]
    measures: set[str] = set()
    for synset in adjectives:
        attributes = [attribute.name() for attribute in synset.attributes()]
        derived = [form.synset().name() for lemma in synset.lemmas() for form in lemma.derivationally_related_forms()
                   if form.synset().pos() == "n"]
        measures.update(attributes or derived)
    return frozenset(measures)


def _clause_of(word: Any) -> Any:
    # Compared by place: a parse makes a new token each time one is reached.
    while word.pos_ not in {"VERB", "AUX"} and word.head.i != word.i:
        word = word.head
    return word


@lru_cache(maxsize=512)
def leaving_out_what_it_asks(sentence: str) -> str:
    """``sentence`` without the phrase naming what it asks for, so that what is left names only what it asks of: "Which
    opening did you play against them?" is "What did you play against them?", and "How many times have you played them?"
    is "have you played them?". ``sentence`` itself where no noun says what it asks for."""
    from core.language.english_grammar import parse

    sentence = " ".join(str(sentence or "").split())
    document = parse(sentence) if sentence else None
    if document is None:
        return sentence
    asking = next((word for word in document if word.tag_ in _INTERROGATIVE_TAGS
                   and str(word.lemma_).casefold() in _ASKS_FOR), None)
    if asking is None:
        return sentence
    degree = asking.head if asking.dep_ == "advmod" and asking.head.pos_ in {"ADJ", "ADV"} else asking
    noun = degree.head if degree.dep_ in {"det", "amod"} and degree.head.pos_ in _NOUNS else None
    if noun is None or asking.i not in {word.i for word in noun.subtree}:
        return sentence
    start, end = noun.left_edge.idx, noun.right_edge.idx + len(noun.right_edge.text)
    instead = "" if noun.dep_ in {"npadvmod", "obl", "advmod"} else ("What" if start == 0 else "what")
    return " ".join(f"{sentence[:start]}{instead}{sentence[end:]}".split())


def what_a_question_asks(sentence: str) -> WhatIsAsked | None:
    """What ``sentence`` asks for, where it is a question; None where it is not, or does not parse."""
    return _read(" ".join(str(sentence or "").split()))


@lru_cache(maxsize=512)
def _read(sentence: str) -> WhatIsAsked | None:
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import puts_a_question

    if not sentence or not puts_a_question(sentence):
        return None
    document = parse(sentence)
    if document is None or not len(document):
        return None
    asking = next((word for word in document if word.tag_ in _INTERROGATIVE_TAGS
                   and str(word.lemma_).casefold() in _ASKS_FOR), None)
    kind = "whether" if asking is None else _ASKS_FOR[str(asking.lemma_).casefold()]
    measures: frozenset[str] = frozenset()
    noun = None
    if asking is not None:
        degree = asking.head if asking.dep_ == "advmod" and asking.head.pos_ in {"ADJ", "ADV"} else None
        if kind == "how" and degree is not None and degree.i != asking.i:
            kind, measures = "degree", _measured_by(str(degree.lemma_).casefold())
            if degree.dep_ == "amod" and degree.head.pos_ in _NOUNS:
                noun = degree.head
        elif asking.dep_ == "det" and asking.head.pos_ in _NOUNS:
            noun = asking.head
        elif kind == "which" and asking.dep_ == "attr":
            noun = next((child for child in asking.head.children if child.dep_ in {"nsubj", "nsubjpass"}
                         and child.pos_ in _NOUNS), None)
    clause = _clause_of(noun if noun is not None else asking) if asking is not None else document[:].root
    if noun is not None and noun.head.i == clause.i and noun.dep_ in {"nsubj", "nsubjpass"}:
        clause_subject = noun
    else:
        clause_subject = next((child for child in clause.children if child.dep_ in {"nsubj", "nsubjpass"}), None)
    addressed = clause_subject is not None and "2" in clause_subject.morph.get("Person")
    subject = clause_subject if clause_subject is not None and clause_subject.pos_ in _NOUNS else None
    occurrence = next((word for word in document if word.pos_ in _NOUNS
                       and (noun is None or word.i != noun.i)
                       and any(child.dep_ == "poss" and "2" in child.morph.get("Person") for child in word.children)),
                      None)
    holds: tuple[tuple[str, str], ...] = ()
    if kind == "whether":
        left_out = {word.i for word in subject.subtree} if subject is not None else set()
        holds = tuple(_folded(word) for word in clause.subtree if word.pos_ in _CONTENT and word.i not in left_out
                      and word.dep_ != "aux")
    return WhatIsAsked(
        kind=kind, measures=measures,
        noun=_folded(noun) if noun is not None else None,
        noun_is_adverbial=noun is not None and noun.dep_ in {"npadvmod", "obl", "advmod"},
        nth=_ordinal_on(noun, ("amod", "nummod")) if noun is not None else None,
        nth_of_clause=_ordinal_on(clause, ("advmod",)),
        verb=_folded(clause) if addressed and clause.pos_ == "VERB" else None,
        subject=_folded(subject) if subject is not None else None,
        subject_nth=_ordinal_on(subject, ("amod", "nummod")) if subject is not None else None,
        occasion_nth=_ordinal_on(occurrence, ("amod", "nummod")) if occurrence is not None else None,
        holds=holds,
    )
