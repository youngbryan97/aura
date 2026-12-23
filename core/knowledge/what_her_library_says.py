"""What her library says in answer to a question, and where it says it.

Her chat used to take three paragraphs from one lookup and leave the answer to her model. Asked 200 questions of SimpleQA that
way in October it was right on 68. For 45 of the rest her own search had found a paragraph with the answer in it and had put
it lower than third (22 December 2026).

Here more is gathered, and a reader that can only point at words says where in each paragraph the answer stands, or that it is
not there (core/language/pointing_at_words.py). Another says how well the sentence it stands in answers the question
(core/language/does_it_answer.py). Which of the places pointed at is the answer is worked out from all of them. Her model takes no
part, so what comes out is always words of an article, with the article's name.

How sure she is comes with it, and is shared among the different answers, since at most one of them is right.
"""
from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from unicodedata import normalize

from core.language.does_it_answer import how_well_each_answers
from core.language.pointing_at_words import Pointed, point_in_each
from core.runtime.lockdep import checked_lock
from core.utils.readable_text import SENTENCE_END

logger = logging.getLogger("Aura.Knowledge.WhatHerLibrarySays")

__all__ = ["SURE", "Said", "already_read", "gathered", "what_it_says", "where_it_is_read"]

#: How many paragraphs are gathered for one question. The answer was among the first 30 for 113 of 200 practice questions, and
#: among the first 100 for 134.
GATHERED = 100
#: How many of the articles her search lands in are gone through whole.
GONE_THROUGH = 6
#: A line of an article that only places a picture on the page.
_A_PICTURE = re.compile(r"\s*\W{0,2}(?:File|Image):", re.IGNORECASE)


def gathered(question: str, *, limit: int = GATHERED, deadline_s: float = 5.0, store: Any = None, index: Any = None) -> list[tuple[str, str]]:
    """(title, paragraph) pairs that may hold the answer, the likeliest first.

    Three rankings are joined. One is of every paragraph she has. One is of the articles the question names. The third goes back
    into the articles those two landed in and ranks their paragraphs against each other: a paragraph that says "he" is found only
    once his article is open.
    """
    from core.knowledge.local_corpus import get_local_corpus_store
    from core.knowledge.passage_index import PassageIndex, WordIndex, fused
    from core.knowledge.passages_about import _paragraphs, passages_about

    until = time.monotonic() + deadline_s
    store = get_local_corpus_store() if store is None else store
    index = PassageIndex() if index is None else index
    everywhere = index.search(question, limit=max(limit, 100)) if index.available() else []
    left = until - time.monotonic()
    named = passages_about(question, store=store, limit=limit, deadline_s=left) if left > 0 else []
    landed: dict[int, float] = {}
    called: dict[int, str] = {}
    for rank, one in enumerate(everywhere[:limit], start=1):
        landed[one.doc_id] = landed.get(one.doc_id, 0.0) + 1.0 / (10 + rank)
        called[one.doc_id] = one.title
    articles = sorted(landed, key=lambda doc: -landed[doc])[:GONE_THROUGH]
    for title in list(dict.fromkeys(title for title, _paragraph in named))[:GONE_THROUGH // 2]:
        if (left := until - time.monotonic()) <= 0:
            break
        article = store.by_title(title, deadline_s=left)
        if article is not None and article.doc_id not in called:
            articles.append(article.doc_id)
            called[article.doc_id] = title
    inside = [(called[doc], paragraph) for doc in articles if time.monotonic() < until
              for paragraph in _paragraphs(store.body(doc))]
    said = [(one.title, one.paragraph) for one in everywhere]
    named, said, inside = ([one for one in ranking if not _A_PICTURE.match(one[1])] for ranking in (named, said, inside))
    ranked = WordIndex([f"{title}: {paragraph}" for title, paragraph in inside]).ranked([question]) if inside else []
    return fused([named, said, [inside[at] for at in ranked[:max(limit, 100)]]], limit=limit)


@dataclass(frozen=True, slots=True)
class Said:
    """Words of an article that answer a question, the sentence they stand in, and how likely they are to be the answer."""

    words: str
    title: str
    sentence: str
    paragraph: str
    sure: float


#: For a first look, how much better a place answers than silence is weighed against how much of the question it speaks of. It
#: settles which of two answers that say the same stands for both, and which few are looked at closely.
_WORTH, _SHARE = 0.1423, 6.8448
#: How many different answers are looked at closely.
_CLOSELY = 8
#: What makes an answer likely, each by its weight. Settled on 500 searches people had made (Natural Questions) and 200 questions of
#: SimpleQA together, 22 December 2026. Settled on SimpleQA alone, whose questions are long, she was as sure as 0.8 of 44 answers to
#: those searches, and 18 were right. A search has four words that matter, and for 94 of 300 some paragraph had every one. A question
#: of SimpleQA has eight, and that was so for 19 of 400, so speaking of all of it said far more there.
_WEIGHS = {
    "at": -3.576,  # where every answer starts
    "worth": 0.8016,  # how much better its place answers than silence
    "share": -2.6136,  # how much of what the question speaks of its place speaks of
    "asks": 0.0272,  # how much the question says
    "spoken": 2.9392,  # those two together: speaking of all of a question means more the more the question says
    "answers": 0.9087,  # how well its sentence answers the question, by a reader of just that
    "agree": 1.4294,  # how many articles give it
    "title": 0.794,  # how much of its article's title the question says
    "named": -0.561,  # how much of the question that title says
    "first": 1.0467,  # how early its place came in the search
}
#: As sure as this, she gives it as the answer. The settling was then tried on 700 other questions. Of the 88 such answers she gave,
#: the key agreed with 80: 69 of 73 to SimpleQA, and 11 of 15 to people's searches, where three of the other four are right as well.
SURE = 0.8

#: What was read for the last questions, so that a turn that asks twice reads once.
_KEPT: dict[str, tuple[Said, ...]] = {}
_MOST_KEPT = 32
_LOCK = checked_lock("what_her_library_says.kept")
_WORDS = re.compile(r"\w+")


def what_it_says(question: str, *, deadline_s: float = 5.0) -> tuple[Said, ...]:
    """The different answers her library gives to ``question``, the likeliest first; () where it gives none, or there is no reader.
    Not on the event loop."""
    question = " ".join(question.split())
    with _LOCK:
        if question in _KEPT:
            return _KEPT[question]
    places = gathered(question, deadline_s=deadline_s)
    read = point_in_each([f"{title}: {paragraph}" for title, paragraph in places], question)
    found = None if read is None else answers_among(question, places, read)
    if found is None:
        return ()
    with _LOCK:
        while len(_KEPT) >= _MOST_KEPT:
            _KEPT.pop(next(iter(_KEPT)))
        _KEPT[question] = found
    return found


def already_read(question: str) -> tuple[Said, ...]:
    """What was found for ``question`` if it was read lately, and () otherwise. Asking never reads."""
    with _LOCK:
        return _KEPT.get(" ".join(question.split()), ())


def answers_among(question: str, places: Sequence[tuple[str, str]], read: Sequence[Pointed]) -> tuple[Said, ...] | None:
    """The different answers in what was read, the likeliest first, or None where nothing here can tell whether they answer."""
    pointed = _pointed_at(question, places, read)
    different: list[_Pointing] = []
    for one in pointed:
        if len(different) < _CLOSELY and not any(_compatible_answer(one, other) for other in different):
            different.append(one)
    if not different:
        return ()
    sentences = [_whole(places[one.place][1], one.sentence) for one in different]
    answers = how_well_each_answers(question, [f"{places[one.place][0]}: {sentence}" for one, sentence in zip(different, sentences, strict=True)])
    if answers is None:
        return None
    weights = [_weight(question, one, places, answer, pointed) for one, answer in zip(different, answers, strict=True)]
    said = [Said(one.words, *places[one.place][:1], sentence, places[one.place][1], sure)
            for one, sentence, sure in zip(different, sentences, _how_sure(weights), strict=True)]
    return tuple(sorted(said, key=lambda one: -one.sure))


@dataclass(frozen=True, slots=True)
class _Pointing:
    """Words pointed at: which place they are in and where, how much better it answers than silence, and how much of the question it speaks of."""

    words: str
    answer: str
    calendar: tuple[int, int, int] | None
    sentence: str
    place: int
    worth: float
    share: float


def _normalized_span(words: str) -> str:
    # Preserve order, signs, units and letter case. Each can change the
    # answer even where a bag of words is the same.
    return " ".join(normalize("NFC", words).split())


def _asks_calendar_time(question: str) -> bool:
    from core.language.english_grammar import parse

    return any(word.tag_ == "WRB" and word.lemma_ == "when" or (
        word.tag_ == "WDT" and word.head.lemma_ in {"date", "year"}
    ) for word in parse(question) or ())


def _calendar_date(answer: str) -> tuple[int, int, int] | None:
    if re.fullmatch(r"[1-9][0-9]{3}", answer):
        return int(answer), 0, 0
    for form in ("%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y"):
        try:
            value = datetime.strptime(answer, form)
        except ValueError:
            continue
        return value.year, value.month, value.day
    return None


def _pointed_at(question: str, places: Sequence[tuple[str, str]], read: Sequence[Pointed]) -> list[_Pointing]:
    """What is pointed at in each place, with the sentence that supplies it, the best at first look first. Words the question itself
    says are no answer to it."""
    asked = _plain(question)
    temporal = _asks_calendar_time(question)
    found = []
    for place, ((title, paragraph), one, share) in enumerate(zip(places, read, _shares(question, places), strict=True)):
        worth, words, sentence = _in_the_title(question, title, paragraph, one) or _in_the_text(title, paragraph, one)
        if worth <= 0 or words not in f"{title}: {sentence}" or not (plain := _plain(words)) or plain <= asked:
            continue
        canonical = _normalized_span(words)
        calendar = _calendar_date(canonical) if temporal else None
        found.append(_Pointing(words, canonical, calendar, sentence, place, worth, share))
    return sorted(found, key=lambda one: -(_WORTH * one.worth + _SHARE * one.share))


def _in_the_text(title: str, paragraph: str, one: Pointed) -> tuple[float, str, str]:
    """The best answer inside the passage, and its sentence; no words where it runs over the end of a whole sentence."""
    offset = len(title) + 2
    worth, start, end = one.best(((0, offset - 1),))
    if not offset - 1 <= start < end <= offset + len(paragraph):
        return worth, "", ""
    shown = f"{title}: {paragraph}"[start:end]
    words = shown.strip()
    at = start + len(shown) - len(shown.lstrip()) - offset
    sentence = _sentence_at(paragraph, at)
    if words not in sentence:
        sentence = _sentence_at(paragraph, at, by_grammar=True)
    return worth, words if words in sentence else "", sentence


def _in_the_title(question: str, title: str, paragraph: str, one: Pointed) -> tuple[float, str, str] | None:
    """The best answer where it stands in the title and the passage names it too, with the sentence that speaks of most of the question.

    An article says its subject's name in full once, and then "Conder has been awarded the 2020 Euler Medal". Asked who was awarded it,
    the reader pointed at the title "Marston Conder" far ahead of all else. That was thrown away, and she said her library did not
    have it (22 December 2026)."""
    from core.knowledge.passages_about import _terms

    worth, start, end = one.best()
    if end > len(title) + 1 or not _plain(words := title[start:end].strip()) & _plain(paragraph):
        return None
    asked = _terms(question)
    said = [paragraph[a:b].strip() for a, b in _cut(paragraph)]
    return worth, words, max(said, key=lambda sentence: len(asked & _terms(sentence)))


def _say_the_same(one: _Pointing, other: _Pointing) -> bool:
    return one.answer == other.answer or (one.calendar is not None and one.calendar == other.calendar)


def _compatible_answer(one: _Pointing, other: _Pointing) -> bool:
    if _say_the_same(one, other):
        return True
    # A year and a specific day within it need not compete for the same
    # question, but the year supplies no corroboration of that day.
    return (one.calendar is not None and other.calendar is not None and one.calendar[0] == other.calendar[0]
            and (one.calendar[1] == 0 or other.calendar[1] == 0))


def _weight(question: str, one: _Pointing, places: Sequence[tuple[str, str]], answers: float, pointed: Sequence[_Pointing]) -> float:
    """What speaks for an answer, in one number. Above nothing, it is likelier than that none of them is right."""
    from core.knowledge.passages_about import _terms

    asked, title = _terms(question), _terms(places[one.place][0])
    corroborating = {places[one.place][0]}
    seen_sentences = {_normalized_span(one.sentence)}
    for other in pointed:
        sentence = _normalized_span(other.sentence)
        if other.worth > 0 and _say_the_same(one, other) and sentence not in seen_sentences:
            corroborating.add(places[other.place][0])
            seen_sentences.add(sentence)
    asks = math.log(max(1, len(asked)))
    speaks_for_it = {
        "at": 1.0,
        "worth": one.worth / 10,
        "share": one.share,
        "asks": asks,
        "spoken": one.share * asks,
        "answers": math.tanh(answers / 4),
        "agree": math.log(len(corroborating)),
        "title": len(title & asked) / max(1, len(title)),
        "named": len(title & asked) / max(1, len(asked)),
        "first": -math.log(1 + one.place) / 3,
    }
    return sum(_WEIGHS[name] * much for name, much in speaks_for_it.items())


def where_it_is_read(title: str) -> str:
    """The article's name, and which copy of what it is in."""
    from core.knowledge.local_corpus import get_local_corpus_store

    store: Any = get_local_corpus_store()
    article = store.by_title(title)
    copy = ""
    if article is not None and article.source == "wikipedia":
        date = store.snapshot_date()
        copy = f", offline Wikipedia{f' as of {date}' if date else ''}"
    return f"“{title}”{copy}"


def _shares(question: str, places: Sequence[tuple[str, str]]) -> list[float]:
    """For each place, how much of what the question speaks of it speaks of. A word few of the places have counts for more."""
    from core.knowledge.passages_about import _terms

    asked = _terms(question)
    held = [asked & _terms(f"{title}: {paragraph}") for title, paragraph in places]
    weight = {word: math.log((1 + len(places)) / (1 + sum(word in one for one in held))) + 1.0 / len(asked) for word in asked}
    whole = sum(weight.values())
    return [sum(weight[word] for word in one) / whole if whole else 0.0 for one in held]


def _plain(words: str) -> frozenset[str]:
    return frozenset(_WORDS.findall(words.casefold())) - {"the", "a", "an"}


def _cut(paragraph: str, *, by_grammar: bool = False) -> list[tuple[int, int]]:
    """Where each sentence begins and ends: at every full stop, or only at those where her parser starts a new sentence too.

    The first is quick enough for every passage she reads. It also stops at "No.", "Jr." and "U.S.": on 1,200 practice questions, 71 of
    1,143 first answers had their sentence cut short that way. A parse takes about 10 ms, so it is for the few answers she looks at
    closely."""
    ends = [hit.end() for hit in SENTENCE_END.finditer(paragraph)]
    if by_grammar:
        from core.language.english_grammar import parse

        if (document := parse(paragraph)) is not None:
            begins = {sentence[0].idx for sentence in document.sents}
            ends = [end for end in ends if len(paragraph) - len(paragraph[end:].lstrip()) in begins]
    return list(zip([0, *ends], [*ends, len(paragraph)], strict=True))


def _sentence_at(paragraph: str, at: int, *, by_grammar: bool = False) -> str:
    return next((paragraph[a:b].strip() for a, b in _cut(paragraph, by_grammar=by_grammar) if a <= at < b), paragraph)


def _whole(paragraph: str, sentence: str) -> str:
    """The sentence as its writer ended it, where a full stop inside it had cut it short."""
    at = paragraph.find(sentence)
    return _sentence_at(paragraph, at, by_grammar=True) if at >= 0 else sentence


def _how_sure(weights: Sequence[float]) -> list[float]:
    """How likely each of several different answers is. At most one of them is right, and it may be that none is, so they share one
    certainty. Asked who the prime minister of Pakistan is, she held six names, and three of them looked 97% sure each by itself."""
    most = max((0.0, *weights))
    parts = [math.exp(one - most) for one in weights]
    whole = sum(parts) + math.exp(-most)
    return [one / whole for one in parts]
