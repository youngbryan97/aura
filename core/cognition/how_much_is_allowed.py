"""How much of something words allow: a number, which side of it is meant, and what it is counted in.

"At least 300 words", "80 to 120 words", "no longer than 30 words" and "between 4 and 6 kg" each give a floor, a ceiling or
both. Which side a word of degree points to is WordNet's to say: "fewer" is the opposite of "more", "minimum" of "maximum",
"short" of "long" (core/language/what_a_word_names.py). Only the prepositions and "exceed" have no opposite there.

The interval reader was part of core/cognition/quantity_remainders.py, which could count only what has a physical unit. It is
here so that a remainder and the length of a reply are read by one reader. ``how_long_a_reply_is_to_be`` is that reader put to
a request. Until December 2026 only an exact count after "in", "with" or "exactly" was read there.

MEASURED 21 December 2026 on the public IFEval prompts, which are practice material here. Before: 1 of 50 word limits and 2 of
46 sentence limits. This reader was settled on half of the prompts and found 40 of the 47 limits of the other half. It also
read 3 there that were not the reply's own length but that of its capitalized words. That was mended afterwards, so what it
does with such a request has not been measured on prompts it had not seen.

MEASURED again 27 December 2026 on all of the prompts, now none of them unseen: 75 of the 96 word and sentence limits before, 89
after, and none read as another limit than the one set. "300+ words", "5 or 6 sentences" and a count beside another demand were missing.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = ["Allowed", "count_beside", "how_long_a_reply_is_to_be", "how_many_times", "intervals_in", "is_a_part_of_the_text", "is_said_of_a_part", "number_said", "what_a_count_allows"]

#: Prepositions of place that say which side of a number is meant, and the verb for going past one. WordNet has no opposite
#: for them. The second value says whether the number itself is allowed.
_BY_PLACE = {"over": (1, False), "beyond": (1, False), "exceed": (1, False), "under": (-1, False), "within": (-1, True)}
#: What names how many there are: "the number of words", "a total of 10".
_HOW_MANY = frozenset({"number", "count", "total"})
#: What the parts of a piece of writing are called when its length is given.
_WRITING_IS_COUNTED_IN = frozenset({"word", "sentence", "paragraph"})


@dataclass(frozen=True, slots=True)
class Allowed:
    """The fewest and the most there may be of something."""

    of: str
    fewest: int
    most: float

    def is_kept_by(self, count: int) -> bool:
        return self.fewest <= count <= self.most


def number_said(token: Any) -> Fraction | None:
    """The number one word gives, in figures or spelled out."""
    from core.reasoning.mechanisms import evaluate_numeric_term
    from core.voice.duplex.spoken_form import two_digit_cardinal

    if token.pos_ != "NUM" or len(token.text) > 20:
        return None
    try:
        value = evaluate_numeric_term(token.text.replace(",", ""))
        return value if max(value.numerator.bit_length(), value.denominator.bit_length()) <= 256 else None
    except (ArithmeticError, SyntaxError, ValueError):
        words = two_digit_cardinal(token.text)
        return Fraction(words) if words is not None else None


def intervals_in(tokens: Sequence[Any]) -> Iterator[tuple[Fraction, Fraction, int, int]]:
    """Each complete interval: its two ends and where it starts and stops. "From 3 to 5", "between 3 and 5", "3-5"."""
    for at in range(len(tokens) - 2):
        join = tokens[at + 1].lemma_
        left = tokens[at - 1].lemma_ if at else ""
        if (left, join) not in {("between", "and"), ("from", "to")} and join not in {"to", "-", "–", "—"}:
            continue
        lower, upper = number_said(tokens[at]), number_said(tokens[at + 2])
        if lower is not None and upper is not None and 0 <= lower <= upper:
            yield lower, upper, at - 1 if left in {"between", "from"} else at, at + 2


@functools.lru_cache(maxsize=512)
def _side(word: str) -> tuple[int, bool] | None:
    """Which side of a number ``word`` means, 1 for a floor and -1 for a ceiling, and whether the number itself is allowed.

    A comparative goes past the number ("more than 5"). A superlative stops at it, on the other side: the most there may be
    is a ceiling, and the least a floor.
    """
    from core.language.what_a_word_names import degree_of, opposites

    if word in _BY_PLACE:
        return _BY_PLACE[word]
    for floor, ceiling, allowed in (("more", "less", False), ("least", "most", True), ("minimum", "maximum", True), ("above", "below", False)):
        if word == floor or floor in (opposites(word) or ()):
            return (1 if word == floor else -1), allowed
        if word == ceiling or ceiling in (opposites(word) or ()):
            return (-1 if word == ceiling else 1), allowed
    grown = {"many", "long", "large", "high", "great", "big"}
    bases = degree_of(word) or frozenset()
    if word.endswith("st") or not bases:
        return None
    if bases & grown:
        return 1, False
    return (-1, False) if any(grown & (opposites(base) or frozenset()) for base in bases) else None


def _is_ruled_out(word: Any) -> bool:
    """Whether a degree stands under a "no" or a "not" of its own clause: "no more than", "I don't want anything longer than"."""
    for one in (word, *word.ancestors):
        if any(child.dep_ == "neg" or child.lower_ == "no" for child in one.children) or one.lower_ == "nothing":
            return True
        if one.pos_ in {"VERB", "AUX"} and one.dep_ != "relcl":
            return False
    return False


def _leading_up_to(document: Any, first: int) -> list[Any]:
    """The words before a number that say how it is meant, back to the last one with a meaning of its own."""
    said: list[Any] = []
    for token in reversed(document[max(document[first].sent.start, first - 7):first]):
        if (_side(token.lower_) is None and _side(token.lemma_.lower()) is None and token.pos_ not in {"ADP", "DET", "SCONJ", "ADV", "PART", "AUX"}
                and not token.is_punct and token.lemma_.lower() not in _HOW_MANY):
            break
        said.append(token)
    return said


def _is_a_place_on_the_page(word: Any) -> bool:
    """"Below" in "sum up the story below in three sentences", which says where the story is and not how many there may be."""
    return word.pos_ in {"ADV", "ADP", "ADJ"} and word.head.i < word.i and word.head.pos_ in {"NOUN", "PROPN", "PRON"} and not list(word.children)


def _allowed(document: Any, first: int, last: int, noun: Any, number: Fraction | None = None) -> tuple[Fraction, float | Fraction] | None:
    """The floor and the ceiling a single number gives, from the words before it, between it and its noun, and after."""
    number = number_said(document[first]) if number is None else number
    if number is None:
        return None
    for word in document[last + 1:min(len(document), max(noun.i, last) + 4)]:
        side = _side(word.lower_)
        if word.lower_ == "+":
            return number, math.inf
        if side is not None and (document[word.i - 1].lower_ == "or" or word.pos_ in {"NOUN", "ADJ"} and side[1]):
            return (number, math.inf) if side[0] > 0 else (Fraction(0), number)
    before = _leading_up_to(document, first)
    for word in before:
        side = _side(word.lower_) or _side(word.lemma_.lower())
        if side is None or _is_a_place_on_the_page(word):
            continue
        way, allowed = side
        if not allowed and _is_ruled_out(word):
            way, allowed = -way, True
        if way > 0:
            return (number if allowed else number + 1), math.inf
        return Fraction(0), number if allowed else number - 1
    if any(word.lower_ == "up" and document[word.i + 1].lower_ == "to" for word in before) or any(one.lemma_.lower() == "limit" for one in noun.ancestors):
        return Fraction(0), number
    return None


def _is_of_the_whole(noun: Any) -> bool:
    """Whether a length is the reply's own, and not that of each part, of one part, or of some of its words."""
    if noun.dep_ in {"nsubj", "nsubjpass"} and noun.head.pos_ in {"VERB", "AUX"} and noun.head.dep_ != "ROOT":
        # "Have more than 4 words be in capitals": something is asked of those words.
        return False
    if any(child.dep_ == "amod" and child.i < noun.i and _side(child.lower_) is None and child.lower_ != "total" or _shares_the_count(child) for child in noun.children):
        # "Capitalized words", "words or phrases": some of its words, and not all there are. "Words or fewer" is no second thing.
        return False
    if any(child.dep_ in {"relcl", "acl"} and not any(one.is_punct for one in noun.doc[noun.i:child.left_edge.i])
           or child.dep_ == "prep" and child.lower_ in {"in", "with", "per"} and child.i == noun.i + 1
           and (noun.dep_ == "nsubj" or not _is_in_the_reply(child)) for child in noun.children):
        return False  # "at least 5 words in your answer should rhyme" is asked of five of them
    counted = noun.head.head if noun.head.lower_ == "of" and noun.head.head.lemma_.lower() in _HOW_MANY else None
    if counted is not None and any(child.dep_ == "prep" and child.i > noun.i and not _is_in_the_reply(child) for child in counted.children):
        return False  # "the number of words in capitals"
    return _is_of_the_whole_text(noun)


def _shares_the_count(other: Any) -> bool:
    """"40 words or phrases" counts both. "At least 40 words and in lowercase", "have 40 words and no commas" and "use 40 words and 2 lists"
    each ask for a second thing of one reply. "Write 40 words on kelp and 2 recipes" asks for two pieces, and the count is of one."""
    if other.dep_ != "conj" or _side(other.lower_) is not None or other.pos_ not in {"NOUN", "PROPN", "ADJ"}:
        return False
    return not any(child.dep_ == "det" and child.lower_ == "no" for child in other.children) and not _are_told_of_one_reply(other.head, other)


def _are_told_of_one_reply(one: Any, other: Any) -> bool:
    """Whether two things with a count each are both said of the reply: "it must have 40 words and 2 lists", "use 5 sentences, but under 90 words"."""
    from core.language.a_text_asked_for import brings_about

    if not all(any(child.dep_ == "nummod" for child in each.children) for each in (one, other)):
        return False
    if any(child.dep_ == "prep" and not _is_in_the_reply(child) for each in (one, other) for child in each.children):
        return False
    verb = next((each for each in one.ancestors if each.pos_ in {"VERB", "AUX"}), None)
    return verb is not None and not brings_about(verb)


def _is_in_the_reply(within: Any) -> bool:
    """"30 sentences in your answer" are the answer's. "30 words in capitals", "in your title" and "in your first sentence" are of a part."""
    from core.language.a_text_asked_for import is_of_the_reply

    held = next((child for child in within.children if child.dep_ == "pobj"), None)
    return held is not None and is_of_the_reply(held) and not _names_a_part(held)


def _is_of_the_whole_text(noun: Any) -> bool:
    """Whether the text a length is said of is the whole of what is asked for."""
    from core.language.a_text_asked_for import the_texts_to_be_written
    from core.language.what_a_word_names import first_sense_is_a, names_a_kind_of

    # "At least 5 sentences, but under 90 words": the sentences are not what the words are counted in.
    beside = noun.head if noun.dep_ == "conj" and _are_told_of_one_reply(noun.head, noun) else None
    for one in (noun, *noun.ancestors):
        if one == beside:
            continue
        # Whose length it is: what does the act, what the act is done to ("keep each under 12 words"), or what the length hangs from.
        held = [child for child in one.children if child.dep_ in {"nsubj", "nsubjpass", "dobj"} and child not in (noun, beside)]
        for holder in (*held, *([one] if one.pos_ == "NOUN" else [])):
            if any(word.lower_ in {"each", "every", "per"} for word in (holder, *holder.children)):
                return False
            name = holder.lemma_.lower()
            if name != noun.lemma_.lower() and (name in _WRITING_IS_COUNTED_IN or first_sense_is_a(name, "heading") or name == "line"):
                return False
            if names_a_kind_of(name, "section") and name not in the_texts_to_be_written(noun.doc.text):
                return False  # an introduction, an opening; and an article only where it is no text that was asked for
        if one.pos_ in {"VERB", "AUX"} and one.dep_ != "relcl":
            # "Put fewer than 10 words in your title": what they are put in is a part of the reply.
            return not any(_names_a_part(held) for child in one.children if child.dep_ == "prep" and child.lower_ in {"in", "into"} and child.i > noun.i
                           for held in child.children if held.dep_ == "pobj")
    return True


def _names_a_part(noun: Any) -> bool:
    """Whether ``noun`` is what a part of a text is called: a title, an opening, a paragraph, a line."""
    from core.language.what_a_word_names import first_sense_is_a, names_a_kind_of

    name = noun.lemma_.lower()
    return (name in _WRITING_IS_COUNTED_IN or name == "line" or bool(first_sense_is_a(name, "heading"))
            or names_a_kind_of(name, "section") and any(one.lower_ in {"your", "the", "its"} for one in noun.children))


def is_a_part_of_the_text(noun: Any) -> bool:
    """Whether ``noun`` is a part of what is to be written. An article is a section of a book, and where one was asked for it is the whole."""
    from core.language.a_text_asked_for import the_texts_to_be_written
    from core.language.what_a_word_names import first_sense_is_a

    name = noun.lemma_.lower()
    return _names_a_part(noun) and (name in _WRITING_IS_COUNTED_IN or name == "line" or bool(first_sense_is_a(name, "heading"))
                                    or name not in the_texts_to_be_written(noun.doc.text))


def is_said_of_a_part(request: str, start: int, end: int) -> bool:
    """Whether the length written from ``start`` to ``end`` of ``request`` is that of each part of the reply, of one part, or of one
    thing asked for among several. False where it is the whole reply's, where no length ends there, and without her grammar.

    "Every paragraph must be exactly two sentences" was taken for a reply of two sentences, and a story she had written in
    300 words was cut down to its first paragraph (27 December 2026)."""
    from core.language import english_grammar

    document = english_grammar.parse(request)
    if document is None:
        return False
    # A reply is held to at least as many paragraphs as are asked for, so those of a part of it hold for the whole.
    noun = _counted_between(document, start, end)
    if noun is None:
        return False
    # "Five words that rhyme" may be some of its words. "Two short sentences that rhyme" are all there are.
    whole = _is_of_the_whole if noun.lemma_.lower() == "word" else _is_of_the_whole_text
    return (_is_shared_out(noun) or not whole(noun) or _is_one_count_among_several(noun)
            or _is_of_one_thing_among_several(document, noun))


def _counted_between(document: Any, start: int, end: int) -> Any | None:
    return next((token for token in reversed(document) if start <= token.idx < end and token.lemma_.lower() in {"word", "sentence"}), None)


def what_a_count_allows(request: str, start: int, end: int) -> tuple[int, float] | None:
    """The fewest and the most there may be, where the count written from ``start`` to ``end`` of ``request`` is a limit and not exact.

    "In 50 words or more" was taken for exactly 50, and "in 5 words or less" for exactly 5 (27 December 2026)."""
    from core.language import english_grammar

    document = english_grammar.parse(request)
    noun = None if document is None else _counted_between(document, start, end)
    number = None if noun is None else next((token for token in document if start <= token.idx < end and number_said(token) is not None), None)
    if number is None or any(first <= number.i <= last for _, _, first, last in intervals_in(document)):
        return None
    limit = _allowed(document, number.i, number.i, noun)
    if limit is None or Fraction(limit[0]).denominator != 1:
        return None
    return int(limit[0]), limit[1] if limit[1] == math.inf else int(limit[1])


def _is_shared_out(noun: Any) -> bool:
    """"Two sentences for each", "each with two sentences", "for each river, reply in one sentence"."""
    shares = {"each", "every", "per", "apiece"}
    for one in (noun, *noun.ancestors):
        beside = [child for child in one.children if child.dep_ in {"prep", "appos", "npadvmod", "advmod"}]
        near = [one, *beside, *(under for child in beside for under in child.children)]
        if any(word.lower_ in shares or any(child.lower_ in shares for child in word.children if child.dep_ == "det") for word in near):
            return True
        if one.pos_ in {"VERB", "AUX"} and one.dep_ != "relcl":
            return False
    return False


def _is_one_count_among_several(noun: Any) -> bool:
    """"One sentence on kelp and one on eels", "two sentences and three examples"."""
    beside = [child for child in noun.children if child.dep_ == "conj"] + ([noun.head] if noun.dep_ == "conj" else [])
    beside += [one for one in noun.sent if one.i > noun.i and one.pos_ == "NUM" and one.dep_ == "conj" and any(child.dep_ == "prep" for child in one.children)]
    return any(one.pos_ == "NUM" or any(child.dep_ == "nummod" for child in one.children) for one in beside)


def _is_of_one_thing_among_several(document: Any, noun: Any) -> bool:
    """"Give a summary in two sentences, then list three tips": the summary's length. "Explain tides and answer in two sentences" and
    "tell me about tides, and use four sentences" are about the one reply: the act the length is in makes nothing of its own."""
    from core.language.what_she_is_asked_to_do import requested_predicates

    asked = {index: document[index] for index in requested_predicates(document)}
    verb = next((one for one in noun.ancestors if one.i in asked), None)
    if verb is None or len(asked) < 2:
        return False
    phrase = noun
    while phrase.head != verb:
        phrase = phrase.head
    if document[max(phrase.left_edge.i - 1, 0)].is_punct and max(asked) < noun.i:
        return False  # "Compare the two and pick one, in two sentences": set off at the end, it is said of all that was asked
    made = [child for child in verb.children if child.dep_ in {"dobj", "obj", "ccomp"} and child != noun]
    others = [one for index, one in asked.items() if index != verb.i
              and any(child.dep_ in {"dobj", "obj", "ccomp", "prep"} for child in one.children)]
    return bool(made and others)


def _is_asked_about(document: Any, noun: Any) -> bool:
    """Whether a length stands in a question that wants to know if it holds, or held: "would your answer be longer than 40
    words?", "did you write 300 words?". "Could you explain it in under 40 words?" and "what is it, in 40 words?" set one."""
    ends = next((token.text for token in document[noun.i:] if token.text in {".", "?", "!"} or token.is_space and "\n" in token.text), "")
    if ends != "?":
        return False
    below, verb = noun, noun.head
    while verb.pos_ not in {"VERB", "AUX"} and verb.head is not verb:
        below, verb = verb, verb.head
    subject = next((child for child in verb.children if child.dep_ in {"nsubj", "nsubjpass"}), None)
    if subject is None:
        return False
    opens = next((one.lower_ for one in (*verb.children, verb) if one.pos_ == "AUX" and one.i < subject.i), "")
    if opens in {"can", "could"} or opens in {"will", "would"} and subject.lower_ == "you":
        return False
    return below.dep_ != "prep" or opens in {"did", "had", "have", "has"}


def _is_told_as_done(noun: Any) -> bool:
    """"I wrote an essay of more than 500 words": how long something is that is there already, and not how long the reply is to be."""
    verb = next((one for one in noun.ancestors if one.pos_ in {"VERB", "AUX"} and one.dep_ not in {"relcl", "acl"}), None)
    return verb is not None and (verb.tag_ == "VBD" or any(child.dep_ == "aux" and child.lemma_ == "have" and child.tag_ != "VB" for child in verb.children))


def how_long_a_reply_is_to_be(request: str) -> tuple[Allowed, ...] | None:
    """The length a request sets for the whole reply, in words, sentences or paragraphs; None without her grammar.

    Two lengths in one unit that cannot both hold are of two different things, and neither is given.
    """
    from core.language import english_grammar

    document = english_grammar.parse(request)
    if document is None:
        return None
    found: dict[str, list[Allowed]] = {}
    ends = {last: (lower, upper, first) for lower, upper, first, last in intervals_in(document)}
    inside = {index for last, (_, _, first) in ends.items() for index in range(first, last)}
    for index, token in enumerate(document):
        if index in inside or number_said(token) is None:
            continue
        noun = _what_it_counts(document, index)
        if noun is None or not _is_of_the_whole(noun) or _is_shared_out(noun) or _is_asked_about(document, noun) or _is_told_as_done(noun):
            continue
        limit = ends[index][:2] if index in ends else _either_of_two(token) or _allowed(document, index, index, noun)
        if limit is not None and Fraction(limit[0]).denominator == 1:
            found.setdefault(noun.lemma_.lower(), []).append(Allowed(noun.lemma_.lower(), int(limit[0]), limit[1] if limit[1] == math.inf else int(limit[1])))
    kept = []
    for name, limits in found.items():
        fewest, most = max(one.fewest for one in limits), min(one.most for one in limits)
        if fewest <= most:
            kept.append(Allowed(name, fewest, most))
    return tuple(kept)


def _either_of_two(number: Any) -> tuple[Fraction, Fraction] | None:
    """"Five or six": no fewer than the one and no more than the other."""
    first, last = (number.head, number) if number.dep_ == "conj" else (number, next((one for one in number.children if one.dep_ == "conj"), None))
    if last is None or not any(one.dep_ == "cc" and one.lower_ == "or" for one in first.children):
        return None
    low, high = number_said(first), number_said(last)
    return (low, high) if low is not None and high is not None and low < high else None


#: The adverbs that are a number of times by themselves. English has these three.
_TIMES = {"once": 1, "twice": 2, "thrice": 3}


def how_many_times(document: Any) -> list[tuple[int, int, Allowed]]:
    """Each count of times in ``document``: where it starts and ends, and the fewest and most it allows. "At least twice",
    "3 to 5 times", "10 or more times". A bare "three times" is a floor: whoever asks for three is not failed by a fourth."""
    ends = {last: (lower, upper, first) for lower, upper, first, last in intervals_in(document)}
    found = []
    for index, token in enumerate(document):
        if token.lower_ in _TIMES and token.pos_ == "ADV":
            at, noun, number = index, token, Fraction(_TIMES[token.lower_])
        elif token.lemma_.lower() == "time" and token.pos_ == "NOUN":
            before = next((i for i in range(index - 1, max(-1, index - 5), -1) if number_said(document[i]) is not None), None)
            if before is None:
                continue
            at, noun, number = before, token, number_said(document[before])
        else:
            continue
        if at in ends:
            lower, upper, first = ends[at]
        else:
            lower, upper = _allowed(document, at, at, noun, number) or (number, number if _no_other(document, at) else math.inf)
            first = at
        if Fraction(lower).denominator == 1:
            found.append((first, index, Allowed("time", int(lower), upper if upper == math.inf else int(upper))))
    return found


def _no_other(document: Any, number: int) -> bool:
    """Whether the word before a number says it is that number and no other: "exactly twice"."""
    return number > 0 and document[number - 1].lower_ in {"exactly", "precisely", "just", "only"}


def count_beside(document: Any, noun: Any) -> tuple[int, float] | None:
    """The fewest and the most of ``noun`` that the number beside it allows: "at least three question marks", "fewer than 4 commas". A bare
    number is a floor. None where it has no number of its own."""
    number = next((child for child in noun.children if number_said(child) is not None), None)
    if number is None and noun.head.lower_ == "of" and noun.head.head.lemma_.lower() in _HOW_MANY:
        number = next((one for one in noun.sent if one.i > noun.i and number_said(one) is not None), None)  # "limit the number of them to four"
    if number is None:
        return None
    ends = {last: (lower, upper) for lower, upper, _first, last in intervals_in(document)}
    limit = (ends.get(number.i) or _either_of_two(number) or _allowed(document, number.i, number.i, noun)
             or (number_said(number), number_said(number) if _no_other(document, number.i) else math.inf))
    if limit[0] is None or Fraction(limit[0]).denominator != 1:
        return None
    return int(limit[0]), limit[1] if limit[1] == math.inf else int(limit[1])


def _what_it_counts(document: Any, number: int) -> Any | None:
    """The noun a number counts: the next one, past "or more" and a hyphen; or the one before, in "the number of words"."""
    for token in document[number + 1:number + 7]:
        if token.lemma_.lower() in _WRITING_IS_COUNTED_IN and token.pos_ in {"NOUN", "PROPN"}:
            return token
        if not (token.is_punct or token.lower_ == "+" or token.pos_ in {"ADJ", "ADV", "SYM", "CCONJ"} or _side(token.lower_)):
            break
    for token in reversed(document[document[number].sent.start:number]):
        if token.lemma_.lower() in _WRITING_IS_COUNTED_IN and token.head.lower_ == "of" and token.head.head.lemma_.lower() in _HOW_MANY:
            return token
    return None
