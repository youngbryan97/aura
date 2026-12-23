"""Whether a question asks about the world as it is now, read by meaning on her encoder.

A turn about something as it is now is searched, and the pages found are read as her browser shows them, whatever a
dated copy holds (interface/routes/chat_desktop_evidence.py, ``_about_the_world_now``). Whether it was about now was read
from a list of words, each claiming every word it begins: "stock" claims "Stockfish". LIVE 22 November 2026, 00:07,
typed into her window: "How've the games been going? What's it like to play Stockfish?" asked about her own chess, was
searched as something current, and rendering a dictionary's page for "how" ran out of time; her model was never asked,
and a smaller one's 90 tokens went to the person, cut off mid-answer.

This reads the question against declared examples of each side: a state of the world that changes, which only a live
source answers, and on the other side her own doings, the conversation, and what does not change. It decides only where
its own measured boundary decides; where it says no, the turn is not taken for one about now.

The same is asked of what a reply says. Her clock settles what time it is where she is, and she has no eyes on the
weather. A reply says such things of other places and times too. LIVE 23 December 2026, read over published answers:
"The sky is blue because air scatters blue light" was taken out whole as weather she had not seen, "So after forty
minutes it is 3:55" was given the hour of the day, and night in Tokyo became morning. What a sentence says is of here
and now unless its own words put it elsewhere, or the person raised it and was not asking how it is at this moment.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable
from typing import Any

from core.language import english_grammar
from core.language.word_forms import matching_word_forms

__all__ = ["WhatWasRaised", "asks_about_the_world_now", "is_of_a_kind", "is_put_elsewhere", "is_supposed", "told_of_a_settled_time"]

logger = logging.getLogger(__name__)

#: The world as it is now: a score, a price, the weather, the news, who won, whether something is out yet.
_THE_WORLD_NOW = (
    "What's the score of the Lakers game right now?",
    "Who won the election yesterday?",
    "What is Nvidia's stock price today?",
    "What's the weather in Paris this afternoon?",
    "What's the latest news about the Federal Reserve?",
    "Is the new version of Stockfish out yet?",
    "How did the Knicks play last night?",
    "When is the next SpaceX launch scheduled?",
    "Are flights grounded at JFK today?",
    "What's happening with the outage right now?",
    "What do you make of the current situation in Sudan?",
    "What's your take on the trade war between the US and China these days?",
)
#: Not the world now: her own doings and experience, the conversation, and what does not change with the day.
_NOT_THE_WORLD_NOW = (
    "How've the games been going? What's it like to play Stockfish?",
    "How are your chess games against the engine going?",
    "What was it like for you to lose that last game?",
    "What have you been up to this evening?",
    "What did you think of what I said earlier?",
    "How does Stockfish evaluate a position?",
    "Who invented the game of chess?",
    "What does a stock market index measure?",
    "Create a small HTML page at artifacts/live_runtime/now.html.",
    "I slept badly last night, maybe four hours.",
)

_SURFACE: list[Any] = []
_SURFACE_FAILED: list[bool] = []


def _surface() -> Any:
    if _SURFACE:
        return _SURFACE[0]
    if _SURFACE_FAILED:
        return None
    try:
        from core.language.learned_matcher import LearnedMatcher, her_encoder_only

        # Her encoder or nothing: this reading decides whether a turn's time goes to live pages, and a boundary measured
        # on hashed words decides nonsense.
        _SURFACE.append(LearnedMatcher(name="asks_about_the_world_now", positives=_THE_WORLD_NOW,
                                       negatives=_NOT_THE_WORLD_NOW, features=her_encoder_only))
        return _SURFACE[0]
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("the now surface could not be built, so the question is read by its words (%s: %s)",
                     type(exc).__name__, exc)
        _SURFACE_FAILED.append(True)
        return None


def asks_about_the_world_now(message: object) -> bool | None:
    """True when the question asks about the world as it is now, False when it does not, None when the surface cannot
    tell (no encoder yet, or the question sits where its declared examples overlap). It computes: ask it off her event
    loop."""
    text = str(message or "").strip()
    surface = _surface()
    if not text or surface is None:
        return None
    try:
        return surface.decide(text)
    except (RuntimeError, TypeError, ValueError) as exc:
        logger.debug("the now surface would not decide (%s: %s)", type(exc).__name__, exc)
        return None


def stands_as_a_word(message: object, markers: Iterable[str]) -> bool:
    """Whether one of the markers is a word of it, in whatever form it is said, and not the beginning of another.

    The marker for "news" was found in "newspapers" and the one for "live" in "people's lives" (23 December 2026, two
    of 2,163 open practice questions), and both questions were taken to be about today. Without her parser yet, any
    marker counts, as before.
    """
    text = str(message or "").strip()
    document = english_grammar.parse(text) if text else None
    if document is None:
        return bool(text)
    words = [word for word in document if not word.is_punct and not word.is_space]
    said = [f" {' '.join(forms)} " for forms in ([word.lower_ for word in words], [word.lemma_.lower() for word in words])]
    return any(f" {marker} " in form for marker in markers for form in said)


def told_of_a_settled_time(message: object) -> bool:
    """Whether what is asked was settled before today, or holds of a thing whenever it is met.

    LIVE 23 December 2026: "What is a warm front, and what weather does it usually bring?" was read as a question about
    now for the word "weather". No page of today's was found, and that was sent as the whole reply. Of 500 practice
    questions the same would have come back for "what was the final score of Super Bowl LVII?" and for a population "as
    of 2010". The caller sees to words said from where the clock stands ("yesterday", "the latest"): with one of those
    nothing is settled.
    """
    text = str(message or "").strip()
    document = english_grammar.parse(text) if text else None
    if document is None:
        return False
    years = [int(year) for year in re.findall(r"(?<![\d.,-])(1\d{3}|20\d{2})(?!\d|[.,]\d)", text)]
    if years:
        return max(years) < time.localtime().tm_year
    told = [word for word in document if word.tag_ in ("VBD", "VBZ", "VBP", "MD")]
    if not told:
        return False
    if all(word.tag_ == "VBD" for word in told):
        return True
    # "What is a front?" has the thing asked about after the verb.
    asked = [word for word in document if word.dep_ in ("nsubj", "nsubjpass", "attr") and word.pos_ in ("NOUN", "PROPN", "PRON")
             and word.tag_ not in ("WP", "WDT", "WP$") and not any(child.tag_ in ("WDT", "WP") for child in word.children)]
    kinds = [word for word in asked if any(child.lower_ in ("a", "an", "any", "every") for child in word.children)]
    return bool(kinds) and all(word in kinds or word.lower_ in ("it", "they", "one") for word in asked)


#: A time of day somebody tells: "3:15", "9 am", "seven o'clock", "half past two".
_A_TIME_TOLD = re.compile(
    r"\b(?:\d{1,2}[:.]\d{2}\b|\d{1,2}\s*[ap]\.?m\b|\w+\s+o['’]clock\b|(?:\w+\s+)?(?:quarter|half|minutes?)\s+(?:past|to|before|after)\s+\w+)",
    re.IGNORECASE)


def _claim_at(text: str, start: int, end: int) -> tuple[Any, list[Any]] | None:
    """The head of the clause the claim is made in, and the words of the claim."""
    before = max((match.end() for match in re.finditer(r"(?<=[.!?])\s+|\n", text[:start])), default=0)
    after = re.search(r"[.!?](?=\s|$)|\n", text[end:])
    document = english_grammar.parse(text[before:end + after.start() if after else len(text)])
    if document is None:
        return None
    inside = [word for word in document if start <= before + word.idx < end and not word.is_punct and not word.is_space]
    said = next((word for word in inside if word.pos_ in ("AUX", "VERB")), None)
    if said is None:
        return None
    clause = said
    while clause.dep_ in ("aux", "cop", "auxpass", "conj") and clause.head != clause:
        clause = clause.head
    return clause, inside


def _opens_on_a_supposition(clause: Any) -> bool:
    """"if", "unless", "when", "where": what follows is not told as so. "Because it's raining" tells that it is."""
    return any(child.i < clause.i and (child.tag_ == "WRB" or child.dep_ == "mark" and child.lower_ in ("if", "unless", "until", "whether"))
               for child in clause.children)


def is_supposed(text: str, start: int, end: int) -> bool:
    """Whether the claim is only supposed, or told of every such time: "if it's raining", "the sky looks grey when it snows"."""
    found = _claim_at(text, start, end)
    if found is None:
        return False
    clause, _inside = found
    return clause.dep_ in ("advcl", "ccomp", "relcl") and _opens_on_a_supposition(clause) or any(
        child.dep_ == "advcl" and _opens_on_a_supposition(child) for child in clause.children)


def is_put_elsewhere(text: str, start: int, end: int) -> bool:
    """Whether a time is told of another place or another moment: "it is morning in Tokyo", "after forty minutes it is 3:55"."""
    if is_supposed(text, start, end):
        return True
    found = _claim_at(text, start, end)
    if found is None:
        return False
    clause, inside = found
    return any(
        child.dep_ == "prep" and any(
            one.dep_ == "pobj" and (one.pos_ == "PROPN" or any(part.dep_ == "nummod" for part in one.children)) for one in child.children)
        for word in (clause, *inside) for child in word.children)


def _asks_the_state_of(word: Any) -> bool:
    """Whether the sentence asks how the thing is: "is it raining?", "what does the sky look like?". Why the sky is blue, and how a
    sensor works, are asked of what is taken as given, and "it's raining" is told."""
    sentence = word.sent
    if not sentence.text.rstrip().endswith("?"):
        return False
    root = sentence.root
    if any(child.lower_ == "why" or child.lower_ == "how" and root.pos_ == "VERB" for child in (root, *root.children)):
        return False
    return word == root or any(one.head == root and one.dep_ in ("nsubj", "nsubjpass", "acomp", "attr") for one in (word, *word.ancestors))


class WhatWasRaised:
    """What the person's message raised, and what she was given to read. No message raises nothing."""

    def __init__(self, request: str, given: Callable[[], str]) -> None:
        self._request, self._given = str(request or ""), given

    def told_a_time(self) -> bool:
        """Whether the message tells a time of day, so that one in the reply may be reckoned from it."""
        return bool(_A_TIME_TOLD.search(self._request))

    def named(self, thing: str) -> bool:
        """Whether the message named ``thing`` and did not ask how it is now."""
        document = english_grammar.parse(self._request) if self._request.strip() else None
        at = [word for word in document or () if _is(word.lower_, thing)]
        return bool(at) and (not any(map(_asks_the_state_of, at)) or asks_about_the_world_now(self._request) is False)

    def was_given(self, thing: str) -> bool:
        """Whether something she was given to read on this turn tells of ``thing``."""
        return any(_is(word, thing) for word in re.findall(r"[a-z]{3,}", self._given().lower()))


def _is(word: str, thing: str) -> bool:
    return word == thing.lower() or bool(matching_word_forms({thing.lower()}, {word}))


def is_of_a_kind(text: str, at: int) -> bool:
    """"A light sensor turns the lamp on": what is said of any of them reads none."""
    before = re.search(r"\b(\w+)\s+$", text[:at])
    return before is not None and before[1].lower() in ("a", "an", "any", "every", "each", "most", "some")
