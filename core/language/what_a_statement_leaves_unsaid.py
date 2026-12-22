"""The questions a statement leaves open, worked out from its grammar and put in its own words.

"Thick magma traps its gas until the pressure breaks the rock" says what happens and until when. It does not say why, or
how. What a clause may say beside who did what to what is a closed list in English grammar: a time, a place, a manner, a
reason (Huddleston and Pullum, The Cambridge Grammar of the English Language, 2002, ch. 8), and each has its question
word. What of these the clause does not say is a question about it, and the question is the clause put the way English
puts one: the question word, the helping verb before the subject, and the rest as it was said (ch. 10).

No model is asked for any of it. Her model, given the same statements and left to ask about them, asked the question it
had asked before in 19 of 63 (21 December 2026).

A subject that is only named ("whether cities should charge drivers", "how bees choose a nest") is put as a question the
same way, where it holds a clause (``as_a_question``).
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

__all__ = ["Unsaid", "as_a_question", "questions_it_leaves"]

_SUBJECTS = ("nsubj", "nsubjpass", "csubj", "csubjpass", "expl")
#: What stays with the verb when its clause is asked about. A clause beside it says something of its own.
_OF_THE_CLAUSE = frozenset({"dobj", "attr", "acomp", "xcomp", "ccomp", "prt", "agent", "dative", "oprd", "prep", "advmod", "npadvmod",
                            "neg", "aux", "auxpass"})
#: What may be left out of the question: a clause that says something of its own, what joins it on, and the marks.
_BESIDE_IT = frozenset({"advcl", "conj", "cc", "mark", "punct", "parataxis", "intj", "preconj"})
_FINITE = frozenset({"MD", "VBZ", "VBP", "VBD"})
#: The words that join a reason to what it is the reason for, all of them (CGEL ch. 8, section 12). "Since" and "as" may
#: say a time instead: where a clause may have given its reason, the reason is not asked for.
_JOINS_A_REASON = frozenset({"because", "since", "as", "so", "for"})
#: A helping verb said short, by its lemma and form.
_SAID_SHORT = {("be", "VBZ"): "is", ("be", "VBP"): "are", ("have", "VBZ"): "has", ("have", "VBP"): "have", ("have", "VBD"): "had"}


@dataclass(frozen=True, slots=True)
class Unsaid:
    """One thing a statement does not say: the question word that asks for it, and the question."""

    asks: str
    question: str


def _parsed(text: str) -> Any | None:
    from core.language.english_grammar import parse

    words = " ".join(str(text or "").split())
    return parse(words) if words else None


def _said(words: list[Any]) -> str:
    """The words as they were said, those left out left out."""
    out = ""
    for word in sorted(words, key=lambda one: one.i):
        out += word.text + word.whitespace_
    return " ".join(out.split()).strip(" ,;:")


def _within(phrase: Any) -> list[Any]:
    return [word for word in phrase.subtree if not word.is_space]


def _helper(word: Any) -> str:
    """A helping verb by itself: "can" of "can't", "is" of "it's"."""
    if word.text.startswith(("'", "’")):
        return _SAID_SHORT.get((word.lemma_, word.tag_), word.norm_)
    return word.norm_ if word.tag_ == "MD" else word.lower_


def _is_a_name(word: Any) -> bool:
    """Whether a word is a name. The first word of a sentence has a capital either way, and "Honey" at the start of one
    was read as a name: it is one if it still reads so with a small letter, or names somebody or something."""
    if word.pos_ != "PROPN" or word.i > word.sent.start or word.ent_type_:
        return word.pos_ == "PROPN"
    said = word.sent.text
    again = _parsed(said[:1].lower() + said[1:])
    return again is None or again[0].pos_ == "PROPN"


def _begun_inside(subject: Any) -> str:
    """The subject as it stands inside a sentence: with a small letter, unless its first word is a name."""
    words = _within(subject)
    first, said = min(words, key=lambda one: one.i), _said(words)
    keeps_its_letter = _is_a_name(first) or first.text == "I" or first.text[1:] != first.text[1:].lower()
    return said if keeps_its_letter else said[:1].lower() + said[1:]


def _put(clause: Any, subject: Any, opens: str, *, apart: frozenset[int] = frozenset()) -> str:
    """``clause`` as a question that ``opens`` so; "" where its verb is no finite one. ``apart``: words not to say."""
    helping = [one for one in clause.children if one.dep_ in ("aux", "auxpass")]
    finite = next((one for one in helping if one.tag_ in _FINITE), None)
    denied = next((one for one in clause.children if one.dep_ == "neg"), None)
    if finite is None and clause.lemma_ == "be" and clause.tag_ in _FINITE:
        first, verb = _helper(clause), ""
    elif finite is not None:
        first, verb = _helper(finite), clause.text
    elif clause.tag_ in _FINITE or clause.tag_ == "VBN" and not helping:  # "guilds controlled": no helping verb, so past
        first, verb = {"VBZ": "does", "VBP": "do"}.get(clause.tag_, "did"), clause.lemma_
    else:
        return ""
    if not first:
        return ""
    gone = {one.i for one in (finite, denied) if one is not None} | apart
    for child in clause.children:
        if child.dep_ == "ccomp" and child.i < subject.i or child.lower_ in _JOINS_A_REASON and child.dep_ == "advmod":
            gone.update(word.i for word in child.subtree)  # said by itself, and joined to this by "so"
    before, after = [], []
    for child in clause.children:
        compares = child.dep_ == "advcl" and any(one.dep_ == "mark" and one.lower_ == "than" for one in child.children)
        if child.i in gone or child.i == subject.i or child.dep_ in _BESIDE_IT and not compares:
            continue
        if child.dep_ not in _OF_THE_CLAUSE and not compares:
            return ""  # a word her grammar found no place for: the clause would be said without it
        words = [word for word in _within(child) if word.i not in gone]
        (before if child.i < clause.i else after).extend(words)
    # What was said before the subject ("In spring, ...") is said after the verb.
    fronted = [word for word in before if word.i < subject.left_edge.i]
    before = [word for word in before if word.i > subject.left_edge.i]
    parts = [opens, first, _begun_inside(subject), ("never" if denied.lower_ == "never" else "not") if denied is not None else "", _said(before), verb, _said(after), _said(fronted).lower()
             if fronted and fronted[0].pos_ != "PROPN" and not any(word.pos_ == "PROPN" for word in fronted) else _said(fronted)]
    said = " ".join(part for part in parts if part)
    return said[:1].upper() + said[1:].rstrip(" .!?") + "?"


@lru_cache(maxsize=2048)
def _takes_an_act(verb: str) -> bool:
    """Whether what a verb is done to may be an act, as "want" and "keep" do and "howl" does not: its sentence frames in
    WordNet. After a verb that takes none, "to" and a verb say what it was done for."""
    from nltk.corpus import wordnet

    return any("INFINITIVE" in frame or "VERB-ing" in frame for sense in wordnet.synsets(verb, "v") for lemma in sense.lemmas()
               if lemma.name().casefold() == verb for frame in lemma.frame_strings())


@lru_cache(maxsize=2048)
def _is_a_state(verb: str) -> bool:
    """Whether the sense a verb is most often met in is of how a thing stands and not of what it does."""
    from nltk.corpus import wordnet

    senses = wordnet.synsets(verb, "v")
    return bool(senses) and senses[0].lexname() == "verb.stative"


def _subject_of(clause: Any) -> Any | None:
    return next((one for one in clause.children if one.dep_ in _SUBJECTS), None)


def _names_what_it_is_of(subject: Any) -> bool:
    """Whether a subject can be asked about by itself. "Many sat there" and "most would thaw" leave the noun to what was
    said before, and "that" points at all of it."""
    return subject.pos_ not in ("ADJ", "DET", "NUM") and "Dem" not in subject.morph.get("PronType")


def _clauses(document: Any) -> Iterator[tuple[Any, Any]]:
    """Each clause a sentence states, with its subject: the main one, and those joined to it that name their own.

    One joined on whose subject is "it" or "they" is left to the clause that names the thing.
    """
    root = document[:].root
    subject = _subject_of(root)
    if subject is None or root.pos_ not in ("VERB", "AUX"):
        return
    # "Hot water pulls out the slow compounds last, so a long brew is bitter" hangs its first statement on its second.
    stated = [one for one in root.children if one.dep_ == "ccomp" and one.i < subject.i and _subject_of(one) is not None]
    joined, at = [], root
    while (at := next((one for one in at.children if one.dep_ == "conj" and one.pos_ in ("VERB", "AUX")), None)) is not None:
        joined.append(at)
    for clause in (*stated, root, *joined):
        named = _subject_of(clause)
        if named is not None and (clause.i <= root.i and not (stated and clause.i == root.i and named.pos_ == "PRON") or named.pos_ != "PRON"):
            yield clause, named


def _says(clause: Any) -> set[str]:
    """Which of the things a clause may say this one does: "why", "how", "when"."""
    says: set[str] = set()
    for one in clause.children:
        if one.dep_ in ("prep", "npadvmod"):
            says.add("when")  # grammar does not tell a time from a place here, so neither is asked for
        if one.dep_ == "prep" and one.lower_ in _JOINS_A_REASON:
            says.add("why")
        if one.dep_ == "advmod" and one.lower_ in _JOINS_A_REASON:
            says.add("why")  # "..., so a long brew is a bitter one": what it is so for has just been said
        if one.dep_ in ("prep", "agent") and one.lower_ in ("by", "with", "through"):
            says.add("how")
        if one.dep_ == "xcomp" and not _takes_an_act(clause.lemma_) and any(two.dep_ == "aux" and two.tag_ == "TO" for two in one.children):
            says.add("why")
        if one.dep_ == "advcl":
            marked = {two.lower_ for two in one.children if two.dep_ in ("mark", "advmod")}
            if marked & _JOINS_A_REASON or not marked and any(two.dep_ == "aux" and two.tag_ == "TO" for two in one.children):
                says.add("why")
            elif not marked and one.tag_ == "VBG":
                says.add("how")
            elif marked:
                says.add("when")
    return says


def questions_it_leaves(statement: str) -> list[Unsaid]:
    """What ``statement`` does not say of what it says, each put as a question; [] where it says nothing of its own.

    Of something that is so, its reason. Of something that happens, its reason and its manner, and of something that
    happened once, its time. What is said of the one who speaks or the one spoken to is about them and not about the
    subject, and leaves nothing to ask here. A place is not asked for: in every sentence it was tried on, what the act
    was done to had said it.
    """
    document = _parsed(statement)
    if document is None or len(list(document.sents)) != 1:
        return []
    left: list[Unsaid] = []
    for clause, subject in _clauses(document):
        own = [word for word in clause.subtree if not any(up.dep_ == "conj" and up.i > clause.i for up in (word, *word.ancestors))]
        if not _names_what_it_is_of(subject) or any(set(word.morph.get("Person")) & {"1", "2"} for word in own if word.pos_ in ("PRON", "DET")):
            continue
        said = _says(clause)
        happens = clause.lemma_ not in ("be", "have") and not _is_a_state(clause.lemma_)
        denied = any(one.dep_ == "neg" for one in clause.children)
        for word, fits in (("why", True), ("how", happens and not denied), ("when", happens and not denied and clause.tag_ == "VBD")):
            if fits and word not in said and (question := _put(clause, subject, word)):
                left.append(Unsaid(word, question))
    return left


def as_a_question(named: str) -> str:
    """A subject that holds a clause as the question it is: "how bees choose a nest" is "How do bees choose a nest?". ""
    where it holds none."""
    document = _parsed(named)
    if document is None or not len(document):
        return ""
    opener = document[0]
    clause = opener.head
    while clause.pos_ not in ("VERB", "AUX") and clause.head.i != clause.i:
        clause = clause.head
    subject = next((one for one in clause.children if one.dep_ in _SUBJECTS), None)
    if subject is None:
        return ""
    if opener.dep_ == "mark" and opener.lower_ in ("whether", "if"):
        return _put(clause, subject, "", apart=frozenset({opener.i}))
    if opener.tag_ not in ("WRB", "WP", "WDT", "WP$"):
        return ""
    asked = opener if opener.head.i == clause.i else next(
        (one for one in opener.ancestors if one.head.i == clause.i), opener)
    words = [word for word in _within(asked)]
    if asked.i == subject.i:  # "what limited the first clocks" is a question as it stands
        said = _said(list(document))
        return said[:1].upper() + said[1:].rstrip(" .!?") + "?"
    return _put(clause, subject, _said(words), apart=frozenset(word.i for word in words))
