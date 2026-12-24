"""What a request says its work is put in or taken from: "write a haiku in TextEdit", "save it on my desktop as fox.txt".

A word for something on a computer can stand anywhere in a request. "Write a cover letter for a job application" and "write a review of the
Notes app" are about such things, and nothing is put in them. The place is the object of "in", "into", "on", "onto", "to", "from" or "as" that
goes with a verb asked of her, or with what that verb makes.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterator
from typing import Any

__all__ = ["put_in_one_of", "the_places_named"]

#: English's words for being in, coming to, coming from, and under what name.
_OF_THE_VERB = frozenset({"in", "into", "inside", "on", "onto", "to", "from", "as"})
#: Beside a noun "on" and "to" say what it is about and whom it is for, so there only these say where.
_OF_WHAT_IT_MAKES = frozenset({"in", "into", "inside"})
_A_FILE_NAME = re.compile(r"[\w~/.-]*\w\.[a-z][a-z0-9]{1,4}$")


def _objects(preposition: Any) -> Iterator[Any]:
    for one in preposition.children:
        # "On my desktop" is a place. "A pitch on a new app" is about one, and so is every "on" with something not yet spoken of.
        if one.dep_ == "pobj" and not (preposition.lower_ == "on" and any(word.lower_ in ("a", "an") for word in one.children)):
            yield one
            yield from one.conjuncts


def _is_an_address(noun: Any) -> bool:
    return bool(noun.like_url or _A_FILE_NAME.fullmatch(noun.lower_))


def the_places_named(document: Any) -> tuple[Any, ...]:
    """The nouns that say where the verbs asked of her put or find something."""
    from core.language.what_she_is_asked_to_do import requested_predicates

    asked = requested_predicates(document)
    found: list[Any] = []
    for verb in (one for one in document if one.i in asked):
        made = [one for one in verb.children if one.dep_ in ("dobj", "obj")]
        for head, words in ((verb, _OF_THE_VERB), *((one, _OF_WHAT_IT_MAKES) for one in made)):
            for one in head.children:
                if one.dep_ in ("prep", "dative", "agent") and one.lower_ in words:
                    found.extend(_objects(one))
                # "In my notes" after a particle or another preposition: "from inside the folder".
                found.extend(inner for two in one.children if one.dep_ == "prep" and two.dep_ == "prep" and two.lower_ in words for inner in _objects(two))
        for one in verb.subtree:
            # "The video I have open in the browser": what the one asking says of themselves is where they are now.
            if one.dep_ == "nsubj" and one.lower_ in ("i", "we"):
                clause = one.head.head if one.head.dep_ == "aux" else one.head
                found.extend(inner for two in clause.subtree if two.dep_ == "prep" and two.lower_ in _OF_WHAT_IT_MAKES for inner in _objects(two))
            # Nothing but a place is written as a file name or an address.
            if one.dep_ == "pobj" and one.head.lower_ in _OF_THE_VERB and _is_an_address(one):
                found.append(one)
    return tuple(dict.fromkeys(found))


def _said_as(noun: Any) -> str:
    """The noun with what is written before it as part of its name: "google docs", "text file"."""
    start = min([noun.i, *(one.i for one in noun.children if one.dep_ in ("compound", "nmod") and one.i < noun.i)])
    return str(noun.doc[start:noun.i + 1].text).lower()


def _last_of_its_name(noun: Any) -> Any:
    """The last of the nouns written straight after one another: "my drafts folder" is a folder, however the parser splits it."""
    while noun.i + 1 < len(noun.doc) and noun.nbor().pos_ in ("NOUN", "PROPN") and noun.nbor().sent == noun.sent:
        noun = noun.nbor()
    return noun


def _says_how_much(noun: Any) -> bool:
    """Whether ``noun`` is said of something and names a quantity first: nothing is put in the volume of a cone, as it is in a volume."""
    from core.language.what_a_word_names import first_sense_is_a

    return any(one.dep_ == "prep" and one.lower_ == "of" for one in noun.children) and bool(first_sense_is_a(str(noun.lemma_).lower(), "quantity", "measure"))


def put_in_one_of(text: str, surfaces: Collection[str]) -> bool | None:
    """Whether what ``text`` asks for is put in or taken from one of ``surfaces``, a file it names or an address. None while the grammar is
    loading."""
    from core.language.english_grammar import parse

    document = parse(text)
    if document is None:
        return None
    for noun in map(_last_of_its_name, the_places_named(document)):
        if _says_how_much(noun):
            continue
        if _is_an_address(noun) or noun.lower_ in surfaces or str(noun.lemma_).lower() in surfaces or _said_as(noun) in surfaces:
            return True
    return False
