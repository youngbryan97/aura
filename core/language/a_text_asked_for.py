"""Whether a request is for a text that somebody else may speak in: a story, a letter, a speech, a poem.

"I was raised in a fishing village" is false when she says it of herself, and right in a story told by a fisherman. The words are the same, and what was
asked for tells them apart. A request for a text names one, or uses a verb of writing. Where it asks after her ("your childhood", "about
yourself", "where you were born") the text is about her, so its "I" is her own.
"""
from __future__ import annotations

import functools
from collections.abc import Iterator
from typing import Any

from core.language import what_a_word_names as wordnet

__all__ = ["asks_for_a_text", "brings_about", "is_of_the_reply", "is_words", "only_words_are_to_be_made", "speaks_for_another", "the_texts_to_be_written", "told_to_a_worker"]

#: What may be told, recited or given as well as written. Whatever a verb of writing makes is a text already.
_A_TEXT = ("writing", "story", "literary_composition", "song", "monologue")
#: What a request calls the reply it gets, or a part of one. "Your answer must be short" says nothing of her.
_OF_THE_REPLY = ("answer", "response", "writing", "message", "language_unit", "language", "sentence")
_YOU = frozenset({"you", "yourself", "ya", "u"})
_TO_BE_DONE = frozenset({"must", "should", "shall", "can", "could", "may", "might", "will", "would", "'ll", "need", "ought"})


def _is_a(noun: Any, kinds: tuple[str, ...]) -> bool:
    """Whether the noun, or the one before it that is part of its name, is of one of ``kinds``: "a letter", "a diary entry"."""
    return any(wordnet.names_a_kind_of(str(one.lemma_).lower(), kind) for kind in kinds
               for one in (noun, *(one for one in noun.children if one.dep_ in ("compound", "nmod"))))


#: What is written or said, and what words are set out in to be read: a table, a plan, a manual.
_WORDS = ("communication", "array", "plan", "publication", "web_site")
#: What says its piece by being looked at: a portrait, a logo, a poster.
_SEEN = ("picture", "image", "art", "symbol", "sign", "visual_communication")


def is_words(noun: str) -> bool:
    """Whether what ``noun`` names is there to be read: a poem, a timetable or a manual is, and a castle, a portrait or a logo is not."""
    if any(wordnet.names_a_kind_of(noun, kind) for kind in _SEEN[:3]) or wordnet.first_sense_is_a(noun, *_SEEN):
        return False
    # A star is also a printed mark. What is met first in the word is what is meant, unless that is nothing anybody could look at.
    return wordnet.first_sense_is_a(noun, *_WORDS) is True or (
        wordnet.first_sense_is_a(noun, "physical_entity") is False and any(wordnet.names_a_kind_of(noun, kind) for kind in _WORDS))


def only_words_are_to_be_made(request: str, at: tuple[int, int] | None = None) -> bool:
    """Whether all that the part ``at`` of ``request`` asks to be made is made of words, and nothing to look at is named there.

    "Create a table of the week's meals" is answered in words. "Create a poem as an oil painting" and "draw a table" are not."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    document = parse(request)
    if document is None:
        return False
    begins, ends = at or (0, len(request))
    here = [one for one in document if begins <= one.idx < ends]
    if any(one.pos_ in ("NOUN", "PROPN") and any(wordnet.names_a_kind_of(str(one.lemma_).lower(), kind) for kind in _SEEN[:3]) for one in here):
        return False
    asked = requested_predicates(document)
    verbs = [one for one in here if one.i in asked]
    made = [noun for verb in verbs for one in verb.children if one.dep_ in ("dobj", "obj") and one.pos_ in ("NOUN", "PROPN")
            for noun in (one, *one.conjuncts)]
    return bool(made) and all(brings_about(verb) for verb in verbs) and all(is_words(str(noun.lemma_).lower()) for noun in made)


def brings_about(verb: Any) -> bool:
    """Whether the act ``verb`` names makes something that was not there: write, compose, draw."""
    return wordnet.an_act_of(str(verb.lemma_).lower(), most=1, make=2, create=1) is True


def _is_writing(verb: Any) -> bool:
    return wordnet.an_act_of(str(verb.lemma_).lower(), most=2, write=0) is True


def the_texts_to_be_written(request: str, at: tuple[int, int] | None = None) -> frozenset[str]:
    """What the part ``at`` of ``request`` orders written, by name: a notice, a poem. Empty where it orders anything besides writing.
    A part that orders nothing ("The notice must be in lowercase") says more of what the rest of the request orders."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    document = parse(request)
    if document is None:
        return frozenset()
    begins, ends = at or (0, len(request))
    ordered = [document[index] for index in requested_predicates(document)]
    verbs = [verb for verb in ordered if begins <= verb.idx < ends] or ordered
    made = [[noun for one in verb.children if one.dep_ in ("dobj", "obj") and one.pos_ in ("NOUN", "PROPN") for noun in (one, *one.conjuncts)]
            for verb in verbs]
    if not made or not all(made) or not all(map(_is_writing, verbs)):
        return frozenset()
    return frozenset(str(noun.lemma_).lower() for nouns in made for noun in nouns)


def _the_texts_asked_for(document: Any, asked: frozenset[int]) -> Iterator[Any]:
    """The verb or noun by which each text is asked for."""
    for verb in (document[index] for index in asked):
        made = [noun for one in verb.children if one.dep_ in ("dobj", "obj", "oprd", "attr", "ccomp") and one.pos_ in ("NOUN", "PROPN")
                for noun in (one, *one.conjuncts)]
        if _is_writing(verb):
            yield from made or [verb]
        else:
            yield from (noun for noun in made if _is_a(noun, ("communication",) if brings_about(verb) else _A_TEXT))
    for sentence in document.sents:
        # "Short story about a lighthouse keeper, first person": a request with no verb of its own names what it is for.
        root = sentence.root
        if root.pos_ == "NOUN" and not sentence.text.rstrip().endswith("?") and _is_a(root, _A_TEXT):
            yield root
        # "I need a monologue for an old soldier."
        if root.lemma_ in ("need", "want", "like") and any(one.dep_ == "nsubj" and one.lower_ in ("i", "we") for one in root.children):
            yield from (one for one in root.children if one.dep_ == "dobj" and one.pos_ == "NOUN" and _is_a(one, _A_TEXT))


def _is_told_to_do_it(you: Any, asked: frozenset[int]) -> bool:
    """Whether "you" is only the one who is to write: "can you write", "I want you to write", "you should use short words"."""
    verb = you.head
    if you.dep_ not in ("nsubj", "nsubjpass"):
        return False
    if verb.i in asked or any(one.dep_ in ("aux", "auxpass") and one.lower_ in _TO_BE_DONE | {"to", "do"} for one in verb.children):
        return True
    # "Make sure you include a title", where "tell me what you do" asks after her.
    over = verb.head.head if verb.head.pos_ == "ADJ" else verb.head
    return (verb.dep_ == "ccomp" and over.i in asked and verb.tag_ in ("VB", "VBP") and wordnet.only_of_the_mind(str(over.lemma_).lower()) is False
            and not any(one.tag_.startswith("W") for one in verb.subtree))


def is_of_the_reply(noun: Any) -> bool:
    """Whether ``noun`` is the reply or the text it is to be: "your answer", "the entire essay", and not "lowercase letters"."""
    return any(one.lower_ in ("your", "the", "this") for one in noun.children) and _is_a(noun, _OF_THE_REPLY[:4])


def can_be_the_text(noun: Any) -> bool:
    """Whether ``noun`` is the whole of what is to be written: "your answer", or the poem in "write a poem in capitals"."""
    return is_of_the_reply(noun) or noun.lemma_.lower() in the_texts_to_be_written(noun.doc.text)


def _is_of_her(word: Any, asked: frozenset[int], texts: frozenset[int]) -> bool:
    """Whether this word of the request makes the text one about her."""
    if word.lower_ in _YOU:
        return not _is_told_to_do_it(word, asked)
    if word.lower_ not in ("your", "yours"):
        return False
    owned = word.head
    if not _is_a(owned, _OF_THE_REPLY):
        return True
    # "Write your story" asks for hers. "Write a story. Your story must rhyme" names the one it asked for.
    return owned.i in texts and not _is_a(owned, ("answer",)) and not any(
        other != owned.i and document_word.lemma_ == owned.lemma_ and not any(one.lower_ == "your" for one in document_word.children)
        for other in texts for document_word in (owned.doc[other],))


@functools.lru_cache(maxsize=256)
def asks_for_a_text(request: str) -> bool | None:
    """Whether ``request`` asks for a text that is not about her. None while the grammar is loading."""
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans
    from core.language.what_she_is_asked_to_do import requested_predicates

    if not request.strip():
        return False
    # What stands in quotation marks is there to be worked on or used, and asks for nothing.
    said, at = "", 0
    for start, stop in sorted(quotation_spans(request)):
        said, at = said + request[at:max(at, start)], max(at, stop)
    said += request[at:]
    document = parse(said) if said.strip() else None
    if document is None:
        return None if said.strip() else False
    asked = requested_predicates(document)
    texts = frozenset(one.i for one in _the_texts_asked_for(document, asked))
    if not texts:
        return False
    return not any(_is_of_her(word, asked, texts) for word in document)


def told_to_a_worker(request: object) -> dict[str, Any] | None:
    """What a worker is told of the request it writes for: what was read of it, and whether it asks for a text. The worker has no grammar of
    its own loaded."""
    from core.runtime.what_this_turn_asks import carried

    told = carried(request)
    if asks_for_a_text(str(request or "")):
        return {**(told or {}), "a_text": " ".join(str(request).split())}
    return told


def speaks_for_another(request: object) -> bool:
    """Whether the "I" of a reply to ``request`` may be somebody else's. False where that is not known. It loads no grammar: a worker goes by
    what it was told."""
    from core.language.english_grammar import held
    from core.runtime.what_this_turn_asks import a_text_was_asked_for

    return a_text_was_asked_for(request) or (held() and asks_for_a_text(str(request or "")) is True)
