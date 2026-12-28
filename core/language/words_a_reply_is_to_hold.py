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
from core.language.what_a_word_names import an_act_of, degree_of, first_sense_is_a, last_word_in_one

__all__ = ["how_often_words_are_to_be_said", "is_ordered", "names_words", "only_shows", "words_a_reply_is_to_hold", "words_called_so"]

#: The acts that put words in a reply. "Contain" is said of the reply itself: "your answer must contain".
_PUTS_IN = frozenset({"include", "mention", "use", "contain"})
_OBJECT = frozenset({"dobj", "obj"})
#: Past this many words, what is quoted is a passage to work on.
MOST_WORDS = 8


def names_words(noun: Any) -> bool:
    """A word, a phrase, a term, a keyword: what follows it is the word itself."""
    return bool(first_sense_is_a(last_word_in_one(noun.lemma_.lower()), "language_unit", "string_of_words"))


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


def only_shows(word: Any) -> bool:
    """Whether the word is an example of what is meant: "such as", "like"."""
    below = word
    while below.head != below and below.pos_ not in ("VERB", "AUX"):
        if below.dep_ == "prep" and below.lemma_ in ("as", "like"):
            return True
        below = below.head
    return False


def _is_itself_the_word(noun: Any, document: Any) -> bool:
    """Whether what stands after "the word" is the word meant, though it is read as an act or as how something is done:
    "the word founding less than twice", "the word unfortunately appears". In "the word appears twice" it is the act, and in
    "a word starting with t" it is what the word does."""
    if noun.tag_ != "NN" or noun.i + 1 >= len(document) or any(child.dep_ == "det" and child.lemma_ in ("a", "an") for child in noun.children):
        return False
    after = document[noun.i + 1]
    then = document[after.i + 1] if after.i + 1 < len(document) else None
    acted = then is not None and then.pos_ in ("VERB", "AUX")
    if after.pos_ == "VERB":
        return acted or noun.dep_ in _OBJECT
    # "Also", "never" and "only" say something of the act. A word made from an adjective is one that can be meant itself.
    return after.pos_ == "ADV" and acted and after.lower_.endswith("ly") and degree_of(after.lower_[:-2]) is not None


def _is_a_length(noun: Any, document: Any) -> bool:
    """Whether "word" says how long a thing is and calls nothing a word: "one-word anagrams", "a six word title"."""
    if not noun.i or noun.tag_ != "NN":
        return False
    before = document[noun.i - 1]
    return (before.text in "-\u2010\u2011" and not before.whitespace_) or (before.pos_ == "NUM" and before.lower_ not in ("one", "1"))


def _called_a_word(document: Any, *, put_in: bool = True) -> list[Any]:
    """The runs of words that follow "the word" or "the phrase" and are what it names; with ``put_in``, only under an act
    that puts words in a reply."""
    runs = []
    for noun in document:
        if noun.pos_ != "NOUN" or not names_words(noun) or _is_a_length(noun, document):
            continue
        end = noun.i + 1
        while end < len(document) and end - noun.i <= MOST_WORDS and document[end].pos_ in ("NOUN", "PROPN", "ADJ", "INTJ", "X"):
            end += 1
        if end == noun.i + 1 and _is_itself_the_word(noun, document):
            end += 1
        if end > noun.i + 1 and (not put_in or _act_over(noun) is not None):
            runs.append(document[noun.i + 1:end])
    return runs


def words_called_so(document: Any) -> list[Any]:
    """The runs of words a request calls a word or a phrase, whatever is asked of them: "the word rain"."""
    return _called_a_word(document, put_in=False)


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


def is_ordered(word: Any) -> bool:
    """Whether ``word`` stands under an order, or under something said to have to be so: "use it twice", "it should appear"."""
    return any(act.pos_ in ("VERB", "AUX") and (
        act.tag_ in ("VB", "VBP") and not any(child.dep_ in ("nsubj", "nsubjpass") for child in act.children)
        or any(child.tag_ == "MD" for child in act.children)) for act in (word, *word.ancestors))


def how_often_words_are_to_be_said(request: str) -> tuple[tuple[str, Any], ...] | None:
    """Each word or phrase the reply is to say a number of times, lower case, with the fewest and the most
    (``Allowed``); None where her grammar cannot be asked. A word that only shows what is meant ("such as 'RUBRIC'") is none.

    Until 23 December 2026 only the word was read: "use the word clearly at least 2 times" was kept by one "clearly", and
    "less than 3 times" was broken by none. A count is of the named words nearest before it with no other count between.
    """
    from core.cognition.how_much_is_allowed import how_many_times

    text = str(request or "")
    document = english_grammar.parse(text) if text.strip() else None
    if document is None:
        return None if text.strip() else ()
    quoted = quotation_spans(text)
    named = [(inside[0].i, inside[-1].i, text[start + 1:end - 1]) for start, end in quoted
             if (inside := [word for word in document if start < word.idx < end - 1 and not word.is_punct]) and len(inside) <= MOST_WORDS
             and not only_shows(next((word for word in inside if word.head not in inside), inside[0]))]
    named += [(run.start, run.end - 1, run.text) for run in _called_a_word(document, put_in=False)
              if not any(start < run.start_char < end for start, end in quoted)]
    named.sort()
    said: dict[str, Any] = {}
    before = -1
    for first, last, limit in how_many_times(document):
        sentence = document[first].sent
        here = [one for one in named if sentence.start <= one[0] and one[1] < sentence.end]
        of = [one for one in here if before < one[0] and one[1] < first]
        # "The words 'a' and 'b' twice each": the last named, and those joined to it.
        joined = of[-1:]
        for one in reversed(of[:-1]):
            if any(word.pos_ not in ("CCONJ", "PUNCT") for word in document[one[1] + 1:joined[0][0]]):
                break
            joined.insert(0, one)
        before = last
        if is_ordered(document[first]):
            for _start, _end, words in joined:
                key = " ".join(words.strip(" .,:;!?\"'“”‘’").lower().split())
                # One letter is counted inside words, which is another count.
                if len(key) > 1:
                    said[key] = limit
    return tuple(said.items())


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
    # "Use it less than twice" is kept by a reply without it.
    may_be_left_out = {words for words, limit in how_often_words_are_to_be_said(text) or () if not limit.fewest}
    wanted = []
    for word, words in spans:
        act = _act_over(word)
        if act is not None and _asked(act) and not _ruled_out(act):
            wanted.append(" ".join(words.strip(" .,:;!?\"'“”‘’").lower().split()))
    return tuple(dict.fromkeys(words for words in wanted if words and words not in may_be_left_out))
