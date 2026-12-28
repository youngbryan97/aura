"""What a message puts to her, without the passage it only tells her about.

A story pasted above a question is there to be read. It is about the people in it. The checks that ask whether a message is about her memory,
her abilities or the length of her reply read every word of it all the same. On 24 December 2026, twenty public stories were each put in
front of a plain question ("Who arrived first?"). Eight times a note on her own abilities went beside the question, six times her kept
conversations were searched, and three times she was told to be brief. None of that happened for the question alone.
"""
from __future__ import annotations

import functools
import re
from typing import Any

from core.language.english_grammar import held, parse
from core.language.typography import quotation_spans

__all__ = ["only_to_be_taken_in", "what_is_put_to_her"]

#: A sentence that is part of a story where the story goes on before and after it, and may be meant for her where it does not: "I asked about the
#: news", "I could see the door".
_INSIDE_A_STORY = "inside a story"
#: What a verb of the teller's own is about where the sentence may be meant for her: a wish, a thought, something said, or how things stand
#: with them. And what is theirs in the same way: "my last question". The names are WordNet's.
_MAY_BE_MEANT_FOR_HER = frozenset({"emotion", "cognition", "communication", "stative"})
#: The same for what holds as somebody speaks: "I need the news", "I like short answers". To say something, or to be somewhere, is none of these.
_HOLDS_NOW = frozenset({"emotion", "cognition", "stative"})
#: A verb that says something is or was so, and one that may be an order.
_SAYS_SO, _MAY_BE_AN_ORDER = ("VBZ", "VBP", "VBD"), ("VB", "VBP")
#: What says how a thing is to be, as "The answer should be one word" does.
_IS_TO_BE, _HAS_TO = frozenset({"must", "should", "shall", "ought"}), frozenset({"need", "have", "ought"})


def quotations(text: str) -> tuple[tuple[int, int], ...]:
    """The quotations of each line. A mark left open in one line is not closed by the next."""
    return tuple((line.start() + begins, line.start() + ends) for line in re.finditer(r"[^\n]+", text) for begins, ends in quotation_spans(line.group()))


def _outside_quotations(sentence: Any, quoted: tuple[tuple[int, int], ...]) -> str:
    """The words of the sentence that nobody in it is quoted as saying."""
    at, end, words = sentence.start_char, sentence.end_char, []
    for begins, ends in quoted:
        if begins < end and ends > at:
            words.append(sentence.doc.text[at:max(at, begins)])
            at = max(at, min(end, ends))
    return "".join((*words, sentence.doc.text[at:end])).strip()


def _of(verb: Any, *deps: str) -> list[Any]:
    return [one for one in verb.children if one.dep_ in deps]


def _is_an_order(verb: Any) -> bool:
    """Whether this verb inside a statement may be an order of its own: "The page is loaded, open it", and not "Tom wanted to leave and go home"."""
    first = verb
    while first.dep_ == "conj":
        first = first.head
    return (verb.tag_ == "VB" and verb.dep_ in ("advcl", "ccomp", "parataxis", "dep", "conj") and not _of(verb, "nsubj", "nsubjpass", "mark")
            and not any(_of(one, "aux", "auxpass") for one in (verb, first)))


def only_to_be_taken_in(sentence: Any) -> bool:
    """Whether a sentence is put as an order and only states something: "Note that the hall is open". One that asks for a thing to be done or
    found out does more: "Check that the hall is open", "Note who is coming", "Note that it is open and call them"."""
    from core.language.what_a_word_names import takes_it_in

    order = next((one for one in sentence if one.dep_ == "ROOT"), None)
    if (order is None or order.tag_ != "VB" or _of(order, "nsubj", "nsubjpass", "neg", "dative", "conj") or not takes_it_in(order.lemma_.lower())
            or any(one.dep_ == "conj" and _is_an_order(one) for one in sentence)):
        return False
    stated = _of(order, "ccomp")
    return len(stated) == 1 and bool(_of(stated[0], "nsubj", "nsubjpass", "expl")) and (
        stated[0].tag_ in _SAYS_SO or any(one.tag_ in ("MD", *_SAYS_SO) for one in _of(stated[0], "aux", "auxpass"))) and not any(
        one.tag_.startswith("W") and one.head.dep_ != "relcl" or one.dep_ == "mark" and one.lower_ in ("if", "whether") for one in stated[0].subtree)


@functools.lru_cache(maxsize=4096)
def _about(word: str, kind: str) -> str:
    """What the sense a word is most often met in is about, by WordNet's own headings: "motion" for "walk", "person" for "brother"."""
    from nltk.corpus import wordnet

    senses = wordnet.synsets(word, kind)
    return senses[0].lexname().partition(".")[2] if senses else ""


def _recounted(sentence: Any, theirs: list[Any]) -> bool | str | None:
    """Whether a sentence with the teller in it recounts what happened, as "I opened the door and my brother ran out" does.

    False where it says how things are now, or was put as a wish still open: "I am on a MacBook", "I was hoping for a short answer". One
    about what the teller thought or said, or of what happens now, goes with a story on both sides of it. None where the teller is one of several, "We waited",
    since the other may be her: that goes with whatever stands around it.
    """
    root = sentence.root
    helpers = [one.tag_ for one in _of(root, "aux", "auxpass")]
    if root.tag_ in ("VBP", "VBZ") and not helpers:
        # "I open the door and my brother runs out": a story may be told as it happens.
        for word in theirs:
            head = word.head
            if ((word.dep_ == "poss" and _about(head.lemma_.lower(), "n") in _MAY_BE_MEANT_FOR_HER)
                    or (word.dep_ in ("nsubj", "nsubjpass") and head.lemma_ != "be" and _about(head.lemma_.lower(), "v") in _HOLDS_NOW)):
                return False
        return _INSIDE_A_STORY
    if root.tag_ != "VBD" and "VBD" not in helpers:
        return _INSIDE_A_STORY if "MD" in helpers and "VBP" not in helpers else False
    for word in theirs:
        verb = word.head
        if word.dep_ == "poss" and _about(verb.lemma_.lower(), "n") in _MAY_BE_MEANT_FOR_HER:
            return _INSIDE_A_STORY
        if word.dep_ in ("nsubj", "nsubjpass"):
            within = _about(verb.lemma_.lower(), "v") in _MAY_BE_MEANT_FOR_HER
            if verb.tag_ == "VBG" and verb == root:
                return False if within else _INSIDE_A_STORY
            if within:
                return _INSIDE_A_STORY
    return True if any(word.morph.get("Number") == ["Sing"] for word in theirs) else None


def _told(sentence: Any, quoted: tuple[tuple[int, int], ...]) -> bool | str | None:
    """Whether the sentence only states something about other people and things, or recounts what happened to whoever tells it. None for one with no statement in it and no order,
    which goes with what stands around it: "Not a lead, but another piece of the puzzle"."""
    left = _outside_quotations(sentence, quoted)
    if not any(letter.isalnum() for letter in left):
        return True
    if left != sentence.text.strip():
        read = parse(left)
        found = [None] if read is None else [_told(one, ()) for one in read.sents]
        return next((one for one in (False, _INSIDE_A_STORY, True) if one in found), None)
    root = sentence.root
    helpers = _of(root, "aux", "auxpass")
    subject = next(iter(_of(root, "nsubj", "nsubjpass", "csubj", "expl")), None)
    if (sentence.text.rstrip().endswith("?") or any(word.morph.get("PronType") == ["Int"] and word.i < root.i and word.dep_ != "mark" for word in sentence)
            or any(word.pos_ == "PRON" and word.morph.get("Person") == ["2"] for word in sentence)):
        return False
    theirs = [word for word in sentence if word.pos_ == "PRON" and word.morph.get("Person") == ["1"]]
    recounted = _recounted(sentence, theirs) if theirs else True
    if recounted is False:
        return False
    if any(one.lemma_.lower() in _IS_TO_BE for one in helpers) or (root.lemma_.lower() in _HAS_TO and _of(root, "xcomp")):
        return False
    if subject is None:
        return None if root.tag_ not in _MAY_BE_AN_ORDER or helpers else False
    if any(one.i < subject.i for one in helpers):
        return False
    if root.tag_ not in _SAYS_SO and not any(one.tag_ in (*_SAYS_SO, "MD") for one in helpers):
        # "Finder, then create a folder" is an order the parse has misplaced.
        return False
    return False if any(_is_an_order(word) for word in sentence if word != root) else recounted


def _with_what_stands_around(found: list[bool | str | None]) -> list[bool]:
    """Each fragment told where the sentences around it are, and kept beside anything that is put to her. What may be meant for her is told
    only between two sentences that are."""
    def beside(at: int, step: int) -> bool | None:
        at += step
        while 0 <= at < len(found) and not isinstance(found[at], bool):
            at += step
        return found[at] if 0 <= at < len(found) else None

    def told(at: int, one: bool | str | None) -> bool:
        if isinstance(one, bool):
            return one
        around = {beside(at, -1), beside(at, 1)}
        return around == {True} or (one is None and around == {True, None})

    return [told(at, one) for at, one in enumerate(found)]


@functools.lru_cache(maxsize=64)
def _put_to_her(text: str) -> str:
    sentences, found = [], []
    # No sentence goes on over an empty line, and the parser reads one that does where a story follows a question.
    for block in re.split(r"\n\s*\n", text):
        document = parse(block) if block.strip() else ()
        if document is None:
            return text
        for sentence in document.sents if document else ():
            sentences.append(sentence)
            found.append(_told(sentence, quotations(block)))
    told = _with_what_stands_around(found)
    if all(told) or not any(told):
        return text
    # What stands right before a question is often what it asks about: "The screen is black. Why?"
    kept = [sentence.text.strip() for at, sentence in enumerate(sentences) if not told[at] or (at + 1 < len(told) and not told[at + 1])]
    return text if len(kept) == len(sentences) else " ".join(kept)


def what_is_put_to_her(message: Any) -> str:
    """``message`` without the statements in it that only tell what happened or what other people and things are like, where it also puts
    something to her.

    The statement right before a question stays with it. The whole message comes back where nothing in it is only told, where nothing
    else is there, and while her grammar is loading."""
    text = str(message or "")
    return _put_to_her(text) if text.strip() and held() else text
