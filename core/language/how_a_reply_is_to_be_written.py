"""Whether a clause of a request only says how the reply is to be written, and so names nothing the reply has to speak of.

"Make sure the letter k appears five times in your answer", "do not use commas", "write it in capitals" and "give two
different answers" are kept by the writing itself. A reply that keeps them has no reason to say "letter", "commas" or
"capitals", and until December 2026 it was read as having left that part of the request out. Over 416 published replies
that a public grader had passed on every instruction, 11 were refused for it.

Her grammar gives each act the clause asks for and what it is done to. The act names nothing to speak of where it is a
thing not to do, where it is done to what was named before ("it", "this"), to writing with no subject given, or to
something said to be in her reply.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core.language import english_grammar
from core.language.what_a_word_names import (
    an_act_of,
    names_a_kind_of,
    noun_senses_of_kind,
)

__all__ = ["PARTS_OF_WRITING", "is_writing_for_the_reply", "is_writing_no_tool_was_told_of", "only_says_how_to_write_it", "without_its_length"]

_OBJECT = frozenset({"dobj", "obj"})
_OF_WHAT = ("about", "of", "on", "for", "regarding", "concerning")


def _can_be_writing(noun: Any) -> bool:
    """A sentence, a comma, an answer; and "the letter k", whichever of the two her grammar hangs from the other."""
    names = [noun, *(child for child in noun.children if child.dep_ == "compound" and len(noun.text) == 1)]
    return noun.pos_ in ("NOUN", "PROPN", "SYM", "X") and any(
        counted is not None and counted[0] for name in names
        for counted in (noun_senses_of_kind(name.lemma_.lower(), kind) for kind in ("writing", "message", "symbol")))


def _is_a_name(noun: Any) -> bool:
    """TCP, Venice: something with a name of its own is there to be spoken of, whatever kind of thing it is. A clause
    written all in capitals marks no name."""
    return len(noun.text) > 1 and noun.text != noun.text.lower() and noun.i != noun.sent.start and not noun.sent.text.isupper()


def _puts_a_question(clause: Any) -> bool:
    """"Say what result would prove it", "say whether it holds": the reply has to give what the clause asks."""
    def of_the_clause(word: Any) -> bool:
        while word != clause and word.dep_ != "relcl":
            word = word.head
        return word == clause

    return any((word.tag_.startswith("W") or word.dep_ == "mark" and word.lemma_.lower() in ("whether", "if"))
               and of_the_clause(word) for word in clause.subtree)


def _there_already(noun: Any) -> bool:
    """"The report", "my notes": writing to work on."""
    return any(child.dep_ == "poss" or child.morph.get("Definite") == ["Def"] for child in noun.children)


def _objects_of(word: Any) -> list[Any]:
    """What a word takes, and what its prepositions take: "symbols" in "separated by six symbols"."""
    return [below for child in word.children for below in ((child,) if child.dep_ in _OBJECT else child.children)
            if below.dep_ in _OBJECT or below.dep_ == "pobj"]


def _says_what_it_looks_like(clause: Any) -> bool:
    """"Separated by six asterisk symbols", "wrapped in double brackets": a participle with nothing under it but marks."""
    marks = _objects_of(clause)
    return clause.dep_ == "acl" and clause.tag_ == "VBN" and bool(marks) and all(map(_can_be_writing, marks))


def _has_a_subject(noun: Any) -> bool:
    """"A paragraph about bees", "the history of tea": something hangs from it, or from the act, that the writing is to be
    about."""
    return any(child.dep_ == "prep" and child.lemma_ in _OF_WHAT
               or child.dep_ in ("acl", "relcl", "poss") and not _says_what_it_looks_like(child) for child in noun.children) or any(
        child.dep_ == "prep" and child.lemma_ in ("about", "regarding", "concerning") for child in noun.head.children)


def _of_her_reply(act: Any) -> bool:
    """Something is said to be in "your answer", or of it."""
    return any(word.dep_ in ("pobj", "nsubj", "dobj") and _can_be_writing(word) and any(
        child.dep_ == "poss" and child.morph.get("Person") == ["2"] for child in word.children) for word in act.subtree)


def _says_only_in_what_way(act: Any) -> bool:
    """"Explain in a simple style", "answer with lowercase letters", "the letter n appears twice": nothing is named to speak
    of, only the manner, the marks or who it is told to."""
    if any(child.dep_ in ("ccomp", "xcomp", "advcl", "dative") for child in act.children):
        return False
    subject = next((child for child in act.children if child.dep_ in ("nsubj", "nsubjpass")), None)
    if subject is not None:
        return _can_be_writing(subject) and not _has_a_subject(subject)
    led = [(child.lemma_.lower(), below) for child in act.children if child.dep_ == "prep" for below in child.children if below.dep_ == "pobj"]
    return bool(led) and bool(an_act_of(act.lemma_.lower(), say=0, answer=0, explain=0, write=0)) and all(
        by not in _OF_WHAT and not any(child.dep_ in ("prep", "poss", "relcl") for child in told.children)
        and (_is_somebody(told) if by == "to" else _can_be_writing(told) or _is_a_way(told)) for by, told in led)


def _is_a_way(noun: Any) -> bool:
    return any((counted := noun_senses_of_kind(noun.lemma_.lower(), kind)) is not None and counted[0] for kind in ("manner", "language"))


def _is_somebody(noun: Any) -> bool:
    return (counted := noun_senses_of_kind(noun.lemma_.lower(), "person")) is not None and bool(counted[0])


def _names_nothing_to_speak_of(act: Any) -> bool:
    if any(child.dep_ == "neg" for child in act.children) or _of_her_reply(act):
        return True
    things = [child for child in act.children if child.dep_ in _OBJECT and any(letter.isalnum() for letter in child.text)]
    if not things and _says_only_in_what_way(act):
        return True
    if any(map(_there_already, things)) or any(_is_a_name(word) for thing in things for word in (thing, *thing.conjuncts)):
        return False
    under = [clause for child in act.children for clause in (child, *child.children) if clause.dep_ == "ccomp"]
    if any(map(_puts_a_question, under)):
        return False
    # "make sure the letter k appears": what is made sure of is what the clause under it says.
    things += [below for clause in under for below in clause.children if below.dep_ in ("nsubj", "nsubjpass")]
    return bool(things) and all(
        thing.pos_ == "PRON" and thing.morph.get("PronType") in (["Prs"], ["Dem"]) and thing.morph.get("Person") not in (["1"], ["2"])
        or _can_be_writing(thing) and not _has_a_subject(thing) for thing in things)


def _after_its_label(document: Any) -> Any:
    """"Answer: think it through": a name with a colon after it announces the clause, and "Explain: the tides" is an act."""
    if len(document) > 2 and document[1].text == ":" and document[0].pos_ in ("NOUN", "PROPN"):
        return english_grammar.parse(document[2:].text)
    return document


def is_writing_no_tool_was_told_of(words: str, still_asked: Sequence[str]) -> bool:
    """Whether what a tool was heard in is writing for her reply: "add a postscript at the end of your response".

    Only where the tool would have to ask what it is done to (``still_asked``), and nobody has said anything of the sort. The nouns
    of its own question say what that would be: "a line in a file" does speak of a file. On 23 December 2026 the reader took 17 of
    386 public prompts for something a tool does, 14 of them such writing, and she asked "Which file or folder?" and answered nothing.
    """
    said = english_grammar.parse(words) if still_asked else None
    if said is None:
        return False
    wanted = {word.lemma_.lower() for question in still_asked for word in english_grammar.parse(question) or () if word.pos_ == "NOUN"}
    return not wanted & {word.lemma_.lower() for word in said} and is_writing_for_the_reply(words)


def is_writing_for_the_reply(clause: str) -> bool:
    """Whether everything ``clause`` asks to have made is new writing, with no place named for it to go: "add a postscript
    at the end", "write a document about tides". What she writes for somebody goes in her reply unless they say where.

    "Write it to a file" and "add a line to my notes" name a place, and a file is no writing, so both are False. So is a
    clause her grammar cannot be asked about.
    """
    document = english_grammar.parse(clause) if clause.strip() else None
    if document is None or clause.rstrip().endswith("?"):
        return False
    heads = [head for sentence in document.sents for head in (sentence.root, *sentence.root.conjuncts)]

    def is_new_writing(thing: Any) -> bool:
        return _can_be_writing(thing) and not _there_already(thing) and not _is_a_name(thing)

    def goes_in_it(head: Any) -> bool:
        if head.pos_ not in ("VERB", "AUX"):
            # The words a request is heard in may start after its verb: "a postscript starting with P.S."
            return is_new_writing(head)
        things = [child for child in head.children if child.dep_ in _OBJECT]
        return bool(things) and bool(an_act_of(head.lemma_.lower(), create=0, write=0, add=0)) and all(
            map(is_new_writing, things)) and all(map(_is_no_other_place, head.subtree))

    return all(map(goes_in_it, heads))


def _is_no_other_place(word: Any) -> bool:
    """False for somewhere the writing is to go that is not her reply: "to Sam", "in my notes", "on the list"."""
    if word.dep_ != "pobj" or _is_in_her_reply(word):
        return True
    if word.head.lemma_ in ("to", "into", "onto"):
        return False
    return word.head.lemma_ not in ("in", "on", "from") or not (_there_already(word) and _can_be_writing(word) or any(
        child.dep_ == "poss" and child.morph.get("Person") == ["1"] for child in word.children))


def _is_in_her_reply(place: Any) -> bool:
    """"Your response", "the end of your answer", "the end": where in her own reply, and no other thing."""
    whole = [word for word in place.subtree if word.dep_ == "pobj" and word != place]
    return bool(whole) and all(map(_is_in_her_reply, whole)) or _can_be_writing(place) and any(
        child.dep_ == "poss" and child.morph.get("Person") == ["2"] for child in place.children) or not whole and place.lemma_ in PARTS_OF_WRITING


#: The parts any writing has. With nothing said of whose they are, they are the reply's.
PARTS_OF_WRITING = frozenset({"end", "beginning", "start", "top", "bottom"})


def without_its_length(clause: str) -> str:
    """``clause`` without the words that say how long the writing is to be: "explain your choice in under 120 words" asks for the
    choice to be explained. LIVE 23 December 2026 an answer that explained it was held to have left that out, for it spoke of
    no words, and two more answers were written under it. As it is where her grammar cannot be asked."""
    document = english_grammar.parse(clause) if clause.strip() else None
    for word in document or ():
        if word.dep_ in ("prep", "pcomp") and any(
                one.dep_ == "pobj" and (_can_be_writing(one) or names_a_kind_of(one.lemma_.lower(), "string_of_words")) and not _there_already(one)
                and any(part.dep_ == "nummod" for part in one.children) for one in word.children):
            first = word.left_edge
            while first.i and first.nbor(-1).pos_ == "ADP" and not list(first.nbor(-1).rights):
                first = first.nbor(-1)
            start, end = first.idx, word.right_edge.idx + len(word.right_edge)
            kept = f"{clause[:start].rstrip()} {clause[end:].lstrip()}".strip()
            return kept if any(part.pos_ in ("NOUN", "PROPN", "VERB") for part in document if not start <= part.idx < end) else clause
    return clause


def only_says_how_to_write_it(clause: str) -> bool:
    """Whether every act ``clause`` asks for is about the writing alone; False where her grammar cannot be asked."""
    document = english_grammar.parse(clause) if clause.strip() else None
    document = _after_its_label(document) if document is not None else None
    if document is None or clause.rstrip().endswith("?"):
        return False
    acts = [act for sentence in document.sents for act in (sentence.root, *sentence.root.conjuncts)
            if act.pos_ in ("VERB", "AUX")]
    return bool(acts) and all(map(_names_nothing_to_speak_of, acts))
