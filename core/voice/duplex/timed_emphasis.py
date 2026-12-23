"""Locate an acoustic observation in the final transcript.

A recognizer can omit the time for a word it transcribed. Repeated words
then have several possible positions. Match in both directions and keep a
position only when every ordered alignment puts it in the same place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
TimedWord = tuple[str, float, float]


@dataclass(frozen=True, slots=True)
class Emphasis:
    """One measured word with its half-open text and audio intervals."""

    text: str
    word_number: int
    start: int
    end: int
    start_s: float
    end_s: float
    in_quote_or_code: bool

    def description(self) -> str:
        scope = " inside quoted text or code" if self.in_quote_or_code else ""
        return f'word {self.word_number} “{self.text}”{scope}'


def _key(word: str) -> str:
    return word.casefold().replace("’", "'")


def _earliest(source: list[str], timed: list[str]) -> list[int]:
    """Greedily consume one source token for each timed token in order."""
    available = iter(enumerate(source))
    positions = []
    for word in timed:
        for i, candidate in available:
            if word == candidate:
                positions.append(i)
                break
        else:
            return []
    return positions


def locate_emphasis(
    transcript: str, spans: list[TimedWord], stressed: tuple[int, ...]
) -> tuple[Emphasis, ...]:
    """Keep audible words whose position is determined even with missing timings."""
    if not stressed:
        return ()
    tokens = list(_WORD.finditer(transcript))
    source = [_key(token.group()) for token in tokens]
    timed = []
    for word, _, _ in spans:
        # A time for a group gives no evidence about its individual words.
        words = _WORD.findall(word)
        if len(words) != 1:
            return ()
        timed.append(_key(words[0]))
    first = _earliest(source, timed)
    if not first:
        return ()
    # Reversing both sequences gives the latest admissible position for
    # each token. The two bounds coincide exactly at the forced matches.
    last = _earliest(source[::-1], timed[::-1])
    from core.conversation.quoted_speech_attribution import speaker_framing

    framing = speaker_framing(transcript)
    observations = []
    for i in stressed:
        pos = first[i]
        if pos != len(tokens) - 1 - last[-i - 1]:
            continue
        token = tokens[pos]
        start, end = token.span()
        _, start_s, end_s = spans[i]
        observations.append(Emphasis(
            token.group(), pos + 1, start, end, start_s, end_s, not framing[start:end].strip()
        ))
    return tuple(observations)
