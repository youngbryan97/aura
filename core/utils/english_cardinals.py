"""Exact English cardinal words and their integer readings, without voice or model dependencies."""
from __future__ import annotations

import re

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
)
_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
    "eighty", "ninety",
)
_SCALES = ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand"))

def _small_number_words(value: int) -> str:
    if value < 20:
        return _ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    hundreds, rest = divmod(value, 100)
    head = f"{_ONES[hundreds]} hundred"
    return f"{head} and {_small_number_words(rest)}" if rest else head


def number_words(value: int) -> str:
    """An integer as it is spoken. Negative and large values included."""
    if value < 0:
        return "minus " + number_words(-value)
    if value < 100:
        return _small_number_words(value)
    for scale, name in _SCALES:
        if value >= scale:
            count, rest = divmod(value, scale)
            head = f"{number_words(count)} {name}"
            return f"{head} {number_words(rest)}" if rest else head
    return _small_number_words(value)


_TWO_DIGIT_CARDINALS = {_small_number_words(value): value for value in range(100)}
_CARDINAL_JOINERS = str.maketrans({"‐": "-", "‑": "-", " ": "-"})


def two_digit_cardinal(spoken: str) -> int | None:
    """Read the exact inverse of the spoken English cardinal below 100."""
    canonical = " ".join(spoken.casefold().split()).translate(_CARDINAL_JOINERS)
    return _TWO_DIGIT_CARDINALS.get(canonical)


_NUMERAL_CONNECTORS = frozenset({"and", "point", "or", "over", "through", "to"})
_CARDINAL_WORDS = frozenset((*_ONES, *filter(None, _TENS), "hundred", "minus", "negative",
                             *(label for _, label in _SCALES), *_NUMERAL_CONNECTORS))
_CARDINAL_TOKEN = re.compile(r"(?<![\w‐‑-])[^\W\d_]+(?:[-‐‑][^\W\d_]+)*(?![\w‐‑-])")
_SCALE_FOLLOWS = re.compile(r"\s+(?:hundred|thousand|million|billion)\b", re.I)


def _spoken_hundreds(words: list[str]) -> int | None:
    if len(words) >= 2 and words[1] == "hundred":
        hundreds = 1 if words[0] == "a" else two_digit_cardinal(words[0])
        if hundreds is None or not 1 <= hundreds <= 9:
            return None
        if len(words) == 2:
            return 100 * hundreds
        rest = words[3:] if words[2] == "and" else words[2:]
        tail = two_digit_cardinal(" ".join(rest))
        return 100 * hundreds + tail if tail is not None and tail > 0 else None
    return two_digit_cardinal(" ".join(words))


def read_spoken_integer(spoken: str) -> int | None:
    """Read an exact signed cardinal in ordinary English up to the billion group."""
    words = spoken.casefold().split()
    negative = bool(words and words[0] in {"minus", "negative"})
    if negative:
        words = words[1:]
    total = 0
    for scale, name in _SCALES:
        if name not in words:
            continue
        stop = words.index(name)
        group = 1 if words[:stop] == ["a"] else _spoken_hundreds(words[:stop])
        if group is None or group == 0:
            return None
        total += group * scale
        words = words[stop + 1:]
        if not words:
            return -total if negative else total
    if total and words and words[0] == "and":
        words = words[1:]
    tail = _spoken_hundreds(words)
    if tail is None or (total and tail == 0):
        return None
    amount = total + tail
    return -amount if negative else amount


#: The ordinals that are not their cardinal with "th" on it.
_UNLIKE = {"first": "one", "second": "two", "third": "three", "fifth": "five", "eighth": "eight", "ninth": "nine", "twelfth": "twelve"}


def read_spoken_ordinal(spoken: str) -> int | None:
    """Which place a word or a figure says: "second" is 2, "twenty-first" is 21, "13th" is 13. None where it says none."""
    said = spoken.casefold().strip()
    digits = said.rstrip("stndrh")
    if digits.isdigit() and said[len(digits):] in ("st", "nd", "rd", "th"):
        return int(digits)
    before, joint, last = said.rpartition("-")
    if last in _UNLIKE:
        last = _UNLIKE[last]
    elif last.endswith("ieth"):
        last = f"{last[:-4]}y"
    elif last.endswith("th"):
        last = last[:-2]
    else:
        return None
    return read_spoken_integer(f"{before}{joint}{last}")


def spoken_integer_spans(text: str, *, measurement_separators: bool = False) -> tuple[tuple[int, int, int], ...]:
    """Keep whole numeral phrases and their original character intervals."""
    matches: list[tuple[int, int, int]] = []
    span: list[re.Match[str]] = []

    def finish() -> None:
        if span and span[-1][0].casefold() == "and":
            span.pop()
        if span:
            first, last = span[0].start(), span[-1].end()
            if (value := read_spoken_integer(text[first:last])) is not None:
                matches.append((first, last, value))
            span.clear()

    for word in _CARDINAL_TOKEN.finditer(text):
        token = word[0].casefold()
        if (token not in _CARDINAL_WORDS and two_digit_cardinal(token) is None
                and not (token == "a" and _SCALE_FOLLOWS.match(text, word.end()))):
            finish()
            continue
        if span and not text[span[-1].end():word.start()].isspace():
            finish()
        if span and measurement_separators and (
            token == "to" or token == "and" and span[-1][0].casefold() not in {"hundred", "thousand", "million", "billion"}
        ):
            finish()
        if span or token not in _NUMERAL_CONNECTORS:
            span.append(word)
    finish()
    return tuple(matches)
