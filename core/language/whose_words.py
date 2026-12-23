"""Whether a request leaves words for her to supply, read from its grammar and from what its words mean.

"Make a folder called Poems and write a poem in it" asks her for a poem. "Make a folder called Poems" asks for no words
at all, and neither does "save the letter as a PDF", where the words are there already, or "write 'back at five' in a
note", where they are given. A task that takes one for the other writes a document nobody asked for, or makes a file with
nothing in it, or refuses a folder because it has no writer.

Until December 2026 this was read by lists of verbs and kinds of writing (``core/skills/desktop_task_reading.py``). Here
her grammar says what each act asked of her makes, puts somewhere or keeps, and WordNet says whether the act is writing
and whether the thing is made of words. A thing is new where nothing points at one there already: "a letter" and "two
lines" are, "the letter", "my notes" and "it" are not.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from core.language import english_grammar
from core.language.typography import quotation_spans
from core.language.what_a_word_names import (
    an_act_of,
    first_sense_is_a,
    gives_a_name,
    noun_senses_of_kind,
)
from core.language.what_she_is_asked_to_do import requested_predicates

__all__ = ["leaves_her_words_to_supply", "the_words_are_there", "what_she_is_to_write", "words_given_in_quotes"]

_OBJECT = frozenset({"obj", "dobj", "attr", "oprd"})
#: The prepositions that say what words are about. English has no more of them, and none says only this.
_ABOUT = frozenset({"about", "concerning", "regarding"})


def _writes(verb: Any) -> bool:
    return bool(an_act_of(_whole(verb), write=0) or an_act_of(_whole(verb), write=1))


def _puts_there(verb: Any) -> bool:
    """It makes something, or has it be somewhere: creating, putting, keeping, adding, filling, handing over."""
    name = _whole(verb)
    return any(an_act_of(name, **{meant: at}) for meant, at in
               (("create", 0), ("put", 0), ("preserve", 0), ("save", 1), ("record", 0), ("add", 0), ("fill", 0), ("give", 2)))


def _wants(verb: Any) -> bool:
    """"I need a letter", "I'd love a poem": the person says what they are to have. What they like is no wish until they
    say they would."""
    if not any(child.dep_ == "nsubj" and child.morph.get("Person") == ["1"] for child in verb.children):
        return False
    name = verb.lemma_.lower()
    would = any(child.dep_ == "aux" and child.lemma_ == "would" for child in verb.children)
    return bool(an_act_of(name, want=0) or an_act_of(name, need=0) or would and (an_act_of(name, like=0) or an_act_of(name, like=1)))


def _whole(verb: Any) -> str:
    """The verb with its particle where WordNet has the two as one ("jot down"), and alone where it does not."""
    for child in verb.children:
        if child.dep_ == "prt" and an_act_of(f"{verb.lemma_} {child.lemma_}".lower(), write=0) is not None:
            return f"{verb.lemma_} {child.lemma_}".lower()
    return verb.lemma_.lower()


def _made_of_words(noun: Any) -> bool:
    """A poem, a list, a question: not a program, which is written in code, not a copy, whose words are there already,
    and not what only holds words."""
    name = noun.lemma_.lower()
    if first_sense_is_a(name, "coding_system", "copy") or _holds_words(noun):
        return False
    return bool(first_sense_is_a(name, "writing", "message", "string_of_words", "language_unit") or any(
        counted is not None and 2 * counted[0] >= counted[1] for counted in _as_words(name)))


def _as_words(name: str) -> tuple[tuple[int, int] | None, ...]:
    """How many of the noun's senses are writing, and how many are something told, of how many it has."""
    return tuple(noun_senses_of_kind(name, kind) for kind in ("writing", "message"))


def _can_be_words(noun: Any) -> bool:
    """"Two lines" are words where they are about something, and marks where they are not."""
    return any(counted is not None and counted[0] for counted in _as_words(noun.lemma_.lower()))


def _holds_words(noun: Any) -> bool:
    """A file, a note, a document: what is in it is another matter."""
    return bool(first_sense_is_a(noun.lemma_.lower(), "record", "document"))


def _new(noun: Any) -> bool:
    """Whether nothing says it is one that is there already."""
    if noun.pos_ not in ("NOUN", "PROPN"):
        return False
    return not any(child.dep_ == "poss" or child.morph.get("Definite") == ["Def"]
                   or child.dep_ == "det" and child.morph.get("PronType") == ["Dem"] for child in noun.children)


def _hers(noun: Any) -> bool:
    """"Your thoughts": what she has and has not said."""
    return any(child.dep_ == "poss" and child.morph.get("Person") == ["2"] for child in noun.children)


def _things(act: Any) -> list[Any]:
    """What the act is done to, with what is joined to it. A thing made for somebody can be read as a clause of theirs."""
    return [one for child in act.children if child.dep_ in _OBJECT or child.dep_ == "ccomp" and child.pos_ == "NOUN"
            for one in (child, *child.conjuncts) if one.head == child or one == child or child in one.ancestors]


def _names_something(word: Any, act: Any) -> bool:
    """Whether the word is in a name: "called 'a.txt'"."""
    return any(gives_a_name(above.lemma_) for above in word.ancestors if above.pos_ == "VERB" and act in above.ancestors)


def _is_only_in_it(word: Any, things: list[Any]) -> bool:
    """Whether a quoted word is what a piece of writing is about, or one word it is to have or go without, and is not the
    piece: "a proposal for a course called 'Bees'", "a rap that does not include the word 'yo'". A note or a file with
    'back at five' in it has its words already."""
    for thing in things:
        if thing not in word.ancestors or _holds_words(thing) or not (_made_of_words(thing) or _can_be_words(thing)):
            continue
        link = next((above for above in (word, *word.ancestors) if above.head == thing), None)
        if link is not None and (link.dep_ == "prep" and link.lemma_ in ("about", "on", "of", "for") or _contains(link)
                                 or link.dep_ in ("acl", "relcl") and gives_a_name(link.lemma_)):
            return True
    return False


def _is_under_another_act(start: int, act: Any, things: list[Any]) -> bool:
    """"Write a poem and include the word 'river'": the quotation that starts here is what the second act is done with. Where
    that act writes or says it, "write a note and say 'buy milk'", it is what is to be written, and so it is where it is put in
    a thing that only holds words, "make a note and put 'buy milk' in it". It is read from the word before the quotation, since
    a line quoted whole has a grammar of its own."""
    before = [word for word in act.doc if word.idx < start and not word.is_punct]
    if not before:
        return False
    joined = [one for one in (before[-1], *before[-1].ancestors) if one.dep_ == "conj" and one.pos_ == "VERB" and act in one.ancestors]
    a_piece = _writes(act) and any(_made_of_words(thing) and not _holds_words(thing) for thing in things)
    return any(not _writes(one) and not an_act_of(one.lemma_.lower(), most=0, state=0) and (a_piece or not _puts_there(one))
               for one in joined)


def _given(act: Any, things: list[Any], quoted: tuple[tuple[int, int], ...]) -> bool:
    """Whether the words are in the request or are said to come from somewhere."""
    for word in act.subtree:
        held = next((start for start, end in quoted if start <= word.idx < end), None)
        if (held is not None and not word.is_quote and not _names_something(word, act) and not _is_only_in_it(word, things)
                and not _is_under_another_act(held, act, things)):
            return True
    for thing in (act, *things):
        for child in thing.children:
            # "from the clipboard", "from my draft"
            if child.dep_ == "prep" and child.lemma_ == "from" and any(
                    one.dep_ == "pobj" and not _new(one) for one in child.children):
                return True
            # "a note that says buy milk", "a note saying buy milk", "a reminder to call home"
            if thing is not act and child.dep_ in ("relcl", "acl") and child.pos_ in ("VERB", "AUX") and not _contains(child) and (
                    child.tag_ == "VB" or an_act_of(child.lemma_, most=0, state=0)):
                return True
    return False


def _about(word: Any) -> bool:
    """Whether what hangs from it says what words are to be about: "about the tides", "explaining the delay". Saying is
    no such clause, since what is said is the words."""
    return any(below.dep_ == "prep" and below.lemma_.lower() in _ABOUT
               or below.dep_ == "acl" and below.tag_ == "VBG" and bool(an_act_of(below.lemma_, most=3, inform=0))
               and not an_act_of(below.lemma_, most=0, state=0)
               for below in word.subtree if below is not word and not any(
                   above.dep_ in ("conj", "advcl", "ccomp", "relcl") and above.pos_ == "VERB"
                   for above in (below.head, *below.head.ancestors) if above != word and word in above.ancestors))


def _is_its_subject(link: Any, one: Any) -> bool:
    """Whether ``one``, hung from a thing by ``link``, is what the thing says something of."""
    if link.lemma_ == "for":
        return one.dep_ == "pcomp"
    if one.dep_ != "pobj":
        return False
    if link.lemma_ == "on":
        return _new(one)
    return link.lemma_ == "of" and not (_made_of_words(one) or _holds_words(one)) and (
        _new(one) or not first_sense_is_a(one.lemma_.lower(), "artifact"))


def _of_something(noun: Any) -> bool:
    """"A biography of my grandmother", "a brief on heat pumps", "the steps for changing a tyre": what hangs from it is
    its subject. A copy of the speech and a file of the Reports folder have what is in them already, and a file on the
    Desktop is in a place."""
    return not first_sense_is_a(noun.lemma_.lower(), "copy") and any(
        _is_its_subject(link, one) for link in noun.children if link.dep_ == "prep" for one in link.children)


def _contains(clause: Any) -> bool:
    """"Containing one sentence", "that has three facts in it": the clause says what is inside."""
    return clause.dep_ in ("acl", "advcl", "relcl") and any(
        an_act_of(clause.lemma_, **{meant: at}) for meant, at in (("contain", 0), ("contain", 1), ("include", 0)))


def _left_to_her(held: Any) -> bool:
    """"One sentence you choose", "whatever you like", "anything you want": what it is, is hers to say."""
    return any(one.dep_ == "nsubj" and one.morph.get("Person") == ["2"]
               and one.head.dep_ in ("relcl", "ccomp", "pcomp") and (one.head == held or held in one.head.ancestors)
               for one in held.subtree)


def _holding(act: Any, things: list[Any]) -> bool:
    """Whether the thing is to have new words in it: "with one sentence in it", "containing three facts"."""
    # "a file called packing.txt with a list": her grammar can hang the list from the name.
    named = [clause for thing in things for clause in thing.children if clause.dep_ == "acl" and gives_a_name(clause.lemma_)]
    named += [one for clause in (*things, *named) for one in clause.children if one.dep_ in ("appos", "oprd")]
    inside = [one for held in (act, *things, *named) for child in held.children
              for one in child.children
              if child.dep_ == "prep" and child.lemma_ == "with" and one.dep_ in ("pobj", "pcomp")
              or _contains(child) and one.dep_ in (*_OBJECT, "ccomp")]
    return any(map(_left_to_her, inside)) or any((_made_of_words(one) or _can_be_words(one) and (_about(one) or _of_something(one))) and _new(one)
               for held in inside for one in (held, *held.conjuncts))


def _asks_for_words(act: Any, quoted: tuple[tuple[int, int], ...]) -> bool:
    writes = _writes(act)
    if not writes and not _puts_there(act) and not _wants(act):
        return False
    things = _things(act)
    if _given(act, things, quoted):
        return False
    if _holding(act, things):
        return True
    if writes:
        # "Write my cover letter", "write the steps for changing a tyre": what is written is words, and she has to find
        # them. "Type my name" is done with the name they have.
        return any(_new(one) or _hers(one) or _of_something(one) or _holds_words(one)
                   or _made_of_words(one) and not first_sense_is_a(one.lemma_.lower(), "language_unit")
                   or any(link.dep_ == "prep" and link.lemma_ == "for" and any(map(_new, link.children)) for link in one.children)
                   for one in things) if things else _about(act)
    return any(_new(one) and (_made_of_words(one) or (_holds_words(one) or _can_be_words(one)) and (
        _about(one) or _about(act) or _of_something(one))) for one in things)


def _works_with_words_there(act: Any, quoted: tuple[tuple[int, int], ...]) -> bool:
    """Whether it writes or puts somewhere only what is there to be used: "save the clipboard into a file"."""
    if not _writes(act) and not _puts_there(act) or _asks_for_words(act, quoted):
        return False
    things = _things(act)
    return _given(act, things, quoted) or bool(things) and not any(map(_new, things))


def _asked_of_her(document: Any) -> set[int]:
    """The acts asked for, the wishes with them, and what she is asked to help with: "help me write a letter"."""
    asked = {*requested_predicates(document), *(sentence.root.i for sentence in document.sents if _wants(sentence.root))}
    return asked | {child.i for at in asked if an_act_of(document[at].lemma_.lower(), most=0, help=0)
                    for child in document[at].children if child.dep_ in ("ccomp", "xcomp") and child.tag_ == "VB"}


def _any_act(said: str, holds: Callable[[Any, tuple[tuple[int, int], ...]], bool]) -> bool | None:
    document = english_grammar.parse(said) if said.strip() else None
    if document is None:
        return None
    quoted = quotation_spans(said, include_unclosed=True)
    return any(holds(document[at], quoted) for at in sorted(_asked_of_her(document)))


def leaves_her_words_to_supply(said: str) -> bool | None:
    """Whether something asked of her in ``said`` is to be written by her; None where her grammar cannot be asked."""
    return _any_act(said, _asks_for_words)


def _puts_in_other_words(act: Any) -> bool:
    """"Rewrite this email", "translate the letter": the words that come back are somebody's, as the ones that went in were."""
    return bool(an_act_of(act.lemma_.lower(), rewrite=0, paraphrase=0)) and bool(_things(act))


def _tells_a_tale(act: Any) -> bool:
    """"Tell me a story", "make up a tale about a robot", "finish the story for me": what is said in it, somebody in the tale says.

    One that is there already is no tale of hers to make up, unless she is to go on with it, and one about her own days is told as
    herself: "the story of how you were made", "a story about your week"."""
    name = act.lemma_.lower()
    with_particle = next((f"{name} {child.lemma_.lower()}" for child in act.children if child.dep_ == "prt"), name)
    goes_on = bool(an_act_of(name, most=0, **{"continue": 0, "finish": 0}))
    if not goes_on and not an_act_of(with_particle, most=0, narrate=1, invent=1):
        return False
    return any(first_sense_is_a(one.lemma_.lower(), "narrative", "fiction") and (goes_on or _new(one))
               and not any(word.pos_ == "PRON" and word.morph.get("Person") == ["2"] for word in one.subtree) for one in _things(act))


def what_she_is_to_write(said: str) -> frozenset[str] | None:
    """What the pieces of writing asked of her in ``said`` are called ("letter", "speech"), told aloud or written, empty where one is
    asked for and has no name; None where none is, or where her grammar cannot be asked."""
    # "Rewrite this email: send me the file": what comes after the colon is the email, and is asked of nobody.
    asking = re.split(r":\s|\n", said.strip(), maxsplit=1)[0]
    for words in dict.fromkeys((said.strip(), asking)):
        document = english_grammar.parse(words) if words else None
        if document is None:
            continue
        quoted = quotation_spans(words, include_unclosed=True)
        writing = [document[at] for at in sorted(_asked_of_her(document))
                   if _asks_for_words(document[at], quoted) or _puts_in_other_words(document[at]) or _tells_a_tale(document[at])]
        if writing:
            return frozenset(thing.lemma_.lower() for act in writing for thing in _things(act))
    return None


def words_given_in_quotes(said: str) -> str:
    """The words a request gives between quotation marks, the first of them, and "" where it gives none. What a file is
    called is no such words: "a file called 'a.txt'"."""
    document = english_grammar.parse(said) if said.strip() else None
    if document is None:
        return ""
    for start, end in quotation_spans(said):
        inside = [word for word in document if start <= word.idx < end and not word.is_punct and not word.is_space]
        if inside and not any(_names_something(word, sentence.root) for sentence in document.sents
                              for word in inside if word in sentence):
            return said[start:end].strip().strip("\"'`“”‘’").strip()
    return ""


def the_words_are_there(said: str) -> bool | None:
    """Whether something asked of her in ``said`` is done with words that are there already, in the request or in
    something it points at; None where her grammar cannot be asked."""
    return _any_act(said, _works_with_words_there)
