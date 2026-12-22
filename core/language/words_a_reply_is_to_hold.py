"""The exact words a request wants said in the reply, read from its grammar.

"Include the phrase 'red cedar'" is kept by a reply that has those words in it. "Include a title", "include at least
twelve placeholders", "do not mention the word storm" and "use capitals (such as 'RUBRIC')" ask for no words of their
own, and until December 2026 each was read as if it did. Over 416 published replies that a public grader had passed on
every instruction, 49 were refused for leaving out words nobody had asked for: "a title wrapped in double angular
brackets", "Taylor", "at least 12 placeholder represented by square brackets".

Words are wanted as they stand where they are quoted, where they are called a word or a phrase, and where they are all a
short instruction has in it ("Include red cedar."). They have to be the object of an act asked of her that puts words in
a reply, with no negation over it, and they are not wanted where they only show what is meant ("such as", "for example").
"""
from __future__ import annotations

from typing import Any

from core.language import english_grammar
from core.language.typography import quotation_spans
from core.language.what_a_word_names import an_act_of, first_sense_is_a

__all__ = ["words_a_reply_is_to_hold"]

#: The acts that put words in a reply. "Contain" is said of the reply itself: "your answer must contain".
_PUTS_IN = frozenset({"include", "mention", "use", "contain"})
_OBJECT = frozenset({"dobj", "obj"})
#: Past this many words, what is quoted is a passage to work on.
MOST_WORDS = 8


def _names_words(noun: Any) -> bool:
    """A word, a phrase, a term, a keyword: what follows it is the word itself."""
    return bool(first_sense_is_a(noun.lemma_.lower(), "language_unit", "string_of_words"))


def _ruled_out(verb: Any) -> bool:
    """Whether the act, or one it hangs from, is negated or is something to keep from: "without using", "avoid using"."""
    for act in (verb, *verb.ancestors):
        if any(child.dep_ == "neg" for child in act.children):
            return True
        if act.dep_ == "pcomp" and act.head.lemma_ == "without":
            return True
        if act != verb and act.pos_ == "VERB" and an_act_of(act.lemma_.lower(), avoid=0, refrain=0):
            return True
    return False


def _asked(verb: Any) -> bool:
    """Whether it is asked of the reply: an order, or said of the reply and not of the person or of somebody else."""
    subjects = [child for child in verb.children if child.dep_ in ("nsubj", "nsubjpass")]
    if any(child.dep_ == "mark" and child.lower_ in ("if", "when", "whenever") for child in verb.children):
        return False
    return all(one.morph.get("Person") == ["2"] or one.morph.get("PronType") == ["Rel"] or first_sense_is_a(one.lemma_.lower(), "statement", "writing", "message")
               for one in subjects)


def _act_over(word: Any) -> Any | None:
    """The act that puts ``word`` in the reply, or None where the word only shows what is meant."""
    below = word
    for above in word.ancestors:
        if below != word and below.dep_ == "prep" and below.lemma_ in ("as", "like") or above.lemma_ in ("example", "instance"):
            return None
        if above.pos_ in ("VERB", "AUX"):
            if above.lemma_.lower() in _PUTS_IN:
                return above
            if above.dep_ not in ("acl", "conj", "appos"):
                return None
        below = above
    return None


def _called_a_word(document: Any) -> list[Any]:
    """The runs of words that follow "the word" or "the phrase" and are what it names."""
    runs = []
    for noun in document:
        if noun.pos_ != "NOUN" or not _names_words(noun):
            continue
        end = noun.i + 1
        while end < len(document) and end - noun.i <= MOST_WORDS and document[end].pos_ in ("NOUN", "PROPN", "ADJ", "INTJ", "X"):
            end += 1
        if end > noun.i + 1 and _act_over(noun) is not None:
            runs.append(document[noun.i + 1:end])
    return runs


def _all_it_has(document: Any) -> list[Any]:
    """What a short order has as its whole object, with nothing said of it: "Include red cedar." """
    found = []
    for sentence in document.sents:
        act = sentence.root
        if act.lemma_.lower() not in _PUTS_IN:
            continue
        for thing in (child for child in act.children if child.dep_ in _OBJECT):
            said = [word for word in thing.subtree if not word.is_punct]
            alone = [word for word in sentence if not word.is_punct and word != act]
            if said == alone and thing.tag_ in ("NN", "NNP") and all(
                    word == thing or word.dep_ in ("amod", "compound") for word in said):
                found.append(document[said[0].i:said[-1].i + 1])
    return found


def words_a_reply_is_to_hold(request: str) -> tuple[str, ...] | None:
    """The words ``request`` wants in the reply as they stand, lower case and in order; None where her grammar cannot be
    asked."""
    text = str(request or "")
    document = english_grammar.parse(text) if text.strip() else None
    if document is None:
        return None if text.strip() else ()
    quoted = quotation_spans(text)
    spans = []
    for start, end in quoted:
        inside = [word for word in document if start < word.idx < end - 1 and not word.is_punct]
        if inside and len(inside) <= MOST_WORDS:
            top = next((word for word in inside if word.head not in inside), inside[0])
            spans.append((top, text[start + 1:end - 1]))
    spans += [(run[0], run.text) for run in (*_called_a_word(document), *_all_it_has(document))
              if not any(start < run.start_char < end for start, end in quoted)]
    wanted = []
    for word, words in spans:
        act = _act_over(word)
        if act is not None and _asked(act) and not _ruled_out(act):
            wanted.append(" ".join(words.strip(" .,:;!?\"'“”‘’").lower().split()))
    return tuple(dict.fromkeys(words for words in wanted if words))
