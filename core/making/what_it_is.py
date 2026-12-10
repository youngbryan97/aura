"""What a program is, in the words it was asked for with.

Her model was asked what a program is before her system had read what it would be, and said so for whoever opens it: LIVE 7
December 2026 a hedgehog game her system made to be seen from above was "A side-scrolling arcade game" in her model's words.
What was asked for is what it is: the thing the request asks for, read from its grammar (core/language/english_grammar.py),
or, where no one thing is asked for by name, the request as it was said. It is said back to the one who asked: their "my
houseplants" is "your houseplants".
"""
from __future__ import annotations

from typing import Any

__all__ = ["what_it_is"]

#: As long as what is said of a program for whoever opens it may be (core/making/design.py, Design.about).
LONGEST = 300


def what_it_is(asked: str) -> str:
    """What was asked for, as one sentence said back to whoever asked: "Make me a game where a fox jumps over logs" is "A
    game where a fox jumps over logs."; "Could you make me an app for my runs?" is "An app for your runs.". Never longer
    than ``LONGEST``, cut at a word. Not on the event loop: it may load the parser."""
    from core.language.english_grammar import parse

    said = " ".join(str(asked or "").split())
    doc = parse(said) if said else None
    if doc is None or not len(doc):
        return _a_sentence(said)
    span = _asked_for(doc) or next(iter(doc.sents))
    return _a_sentence(_said_back(span))


def _a_sentence(words: str) -> str:
    words = words.strip().rstrip(" .?!:;,")
    if len(words) > LONGEST - 1:
        words = words[:LONGEST - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
    return (words[:1].upper() + words[1:] + ".") if words else ""


def _asked_for(doc: Any) -> Any | None:
    """The words of the thing a request asks for: the object of a verb that asks it of her, as her reader of what is asked
    of her finds those (core/language/what_she_is_asked_to_do.py), in the first sentence that has one; else a sentence that
    is the thing itself ("A game where you catch falling eggs"); else the object of a verb its speaker says ("I want a
    little app"). With all that follows the object in its sentence, but for how it is asked ("please"). None where none is."""
    from core.language.what_she_is_asked_to_do import requested_predicates

    asked = requested_predicates(doc)
    for sentence in doc.sents:
        for verb in (t for t in sentence if t.i in asked):
            found = _object_of(verb)
            if found is not None:
                return found
        found = _asked_before_a_colon(sentence)
        if found is not None:
            return found
    for sentence in doc.sents:
        if sentence.root.pos_ in {"NOUN", "PROPN"}:
            return _without_how_it_ends(sentence)
    for verb in (t for t in doc if t.pos_ in {"VERB", "AUX"} and _person(_subject(t)) == "1"):
        found = _object_of(verb)
        if found is not None:
            return found
    return None


def _asked_before_a_colon(sentence: Any) -> Any | None:
    """Asked before a colon ("Make me an app for it: each plant has a name"), a request is parsed as a part of what follows
    it. Read alone, its clause asks; and what it asks for runs on past the colon, to the end of the sentence."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    doc = sentence.doc
    for stop in (t for t in sentence if t.text in {":", ";"} and t.i > sentence.start):
        clause = parse(doc[sentence.start:stop.i].text)
        if clause is None:
            continue
        alone = requested_predicates(clause)
        for verb in (t for t in clause if t.i in alone):
            found = _object_of(verb)
            if found is None:
                continue
            whole = doc.char_span(sentence.start_char + found.start_char, sentence.end_char, alignment_mode="expand")
            if whole is not None:
                return _without_how_it_ends(whole)
    return None


def _object_of(verb: Any) -> Any | None:
    doc = verb.doc
    for what in verb.children:
        # The parser takes "make me a game" for a clause of "me" being "a game": the game is what is asked for all the same.
        if not (what.dep_ in {"dobj", "ccomp", "oprd"} and (what.pos_ in {"NOUN", "PROPN"} or _indefinite(what))):
            continue
        of = _subject(what)
        if of is not None and _person(of) not in {"1", "2"}:
            continue
        # It begins after the verb and whoever it is asked for ("make me"), and all that follows in its sentence is what is
        # asked of it ("and dodging the slugs", "to keep track of my houseplants"), but for how it is asked ("please").
        begins = verb.i + 1
        while begins < what.i and (_person(doc[begins]) in {"1", "2"} or doc[begins].is_punct):
            begins += 1
        ends = what.sent.end
        while ends - 1 > what.i and ((doc[ends - 1].is_punct and not _closes(doc, begins, ends - 1))
                                     or (doc[ends - 1].dep_ == "intj" and doc[ends - 1].head.i == verb.i)):
            ends -= 1
        return doc[begins:ends]
    return None


def _without_how_it_ends(span: Any) -> Any:
    ends = span.end
    while ends - 1 > span.start and ((span.doc[ends - 1].is_punct and not _closes(span.doc, span.start, ends - 1))
                                     or span.doc[ends - 1].dep_ == "intj"):
        ends -= 1
    return span.doc[span.start:ends]


def _closes(doc: Any, begins: int, at: int) -> bool:
    """Whether the mark at at closes a bracket or quotation opened after begins: "(1d17719c)" keeps its bracket."""
    mark = doc[at]
    if not (mark.is_right_punct or mark.is_quote):
        return False
    opened = sum(1 for t in doc[begins:at] if t.is_left_punct or (t.is_quote and mark.is_quote))
    return opened > 0


def _subject(token: Any) -> Any | None:
    return next((c for c in token.children if c.dep_ in {"nsubj", "nsubjpass"}), None) if token is not None else None


def _person(token: Any) -> str:
    if token is None or token.pos_ != "PRON":
        return ""
    person = token.morph.get("Person")
    return person[0] if person else ""


def _indefinite(token: Any) -> bool:
    return token.pos_ == "PRON" and "Ind" in token.morph.get("PronType")


def _said_back(span: Any) -> str:
    """The words, said back to whoever said them: what they say of themselves in the first person ("my plants", "I water
    them", "I'm") is said in the second ("your plants", "you water them", "you're"), as English's own forms have it."""
    out: list[str] = []
    speakers = {t.i for t in span if _person(t) == "1"}
    for token in span:
        text = token.text
        if token.i in speakers:
            text = _second_person(token)
        elif token.lemma_ == "be" and (_subject(token) or _subject(token.head if token.dep_ in {"aux", "auxpass"} else None)
                                       or token).i in speakers:
            past = "Past" in token.morph.get("Tense")
            text = ("'re" if text.startswith("'") else "were" if past else "are") if text.lower() in {"am", "'m", "was"} else text
        if token.i == span.start and token.text[:1].isupper() and token.text != "I":
            text = text[:1].upper() + text[1:]
        out.append(text + token.whitespace_)
    return "".join(out)


def _second_person(token: Any) -> str:
    """The second person of a first-person pronoun, by what its form is: one that owns ("my", "mine"), one that turns back
    ("myself"), or one that does or is done to ("I", "me", "we", "us")."""
    many = "Plur" in token.morph.get("Number")
    if "Yes" in token.morph.get("Reflex"):
        return "yourselves" if many else "yourself"
    if "Yes" in token.morph.get("Poss"):
        # "my plants" names whose they are before them; "mine" stands for them.
        return "your" if token.dep_ in {"poss", "det"} or token.tag_ == "PRP$" else "yours"
    return "you"
