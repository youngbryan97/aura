"""What is asked of words as they are written and not of what they mean: put in order, turned round, their letters counted or picked out.

A language model does not see the letters of a word, so it guesses at them. Here the words a request gives are taken as they stand, what is
said round them is read for what to do, and that is done to them. An order is named by its own name ("alphabetical"), by a word for
one of its ends ("from shortest to longest"), or by what goes up in it ("by length"); which end a word stands for is WordNet's to say.
A request that wants anything else as well is left open.
"""
from __future__ import annotations

import functools
import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from unicodedata import normalize

from core.language.a_table_in_text import number_in
from core.language.words_of_a_sentence import ARTICLES, Word, can_be_done, words_of

__all__ = ["Spelled", "asked_of_words"]

_ORDINALS = {word: at for at, word in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
_VOWELS = frozenset("aeiou")
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"
_STATED_ALPHABET = re.compile(
    r"(?:using\s+(?:this|the following)\s+alphabet(?:\s+order)?|"
    r"(?:the|this|our|an invented|a custom)\s+alphabet(?:\s+order)?"
    r"(?:\s+(?:is|uses|reads|from\s+first\s+to\s+last))?)"
    r"\s*:?\s*(?P<symbols>[^.!?;:\n]{1,256})(?:[.;]\s+|\n+)(?P<question>.+)",
    re.IGNORECASE | re.DOTALL,
)
_QUOTED = re.compile(r"\"([^\"\n]+)\"|“([^”\n]+)”|`([^`\n]+)`|(?<!\w)'([^'\n]+)'(?!\w)|‘([^’\n]+)’")
_ITEM = r"[^\s,;:?!]+(?: (?!and\b|or\b)[^\s,;:?!]+)?"
_LISTED = re.compile(rf"(?<![\w']){_ITEM}(?:, {_ITEM})+(?:,? (?:and|or) [^\s,;:?!]+)?")
_BULLET = re.compile(r"^\s*(?:[-*•]|\(?\d{1,3}[.)])\s+")
#: These change nothing in what is wanted.
_SMALL = ARTICLES | {"this", "these", "that", "those", "following", "below", "given", "please", "me", "can", "could", "would", "will", "you", "list", "word", "words",
                     "name", "names", "item", "items", "term", "terms", "string", "text", "here", "is", "are", "there", ".", ",", ":", ";", "?", "!", "-", "for", "of", "in"}
_BACKWARDS = frozenset({"backwards", "backward", "reverse", "reversed"})
#: Words for what is given, beside it, and verbs that ask to be told it or say that it has something in it.
_CALLED = frozenset({"word", "name", "string", "phrase", "sentence", "text", "term"})
_SAYS = frozenset({"write", "spell", "say", "what", "how", "do", "spelled", "give"})
_HAS = frozenset({"be", "do", "have", "contain", "appear", "occur", "include", "show", "find"})
_COUNTED = {"letter": str.isalpha, "character": lambda one: not one.isspace(), "vowel": lambda one: one.lower() in _VOWELS,
            "consonant": lambda one: one.isalpha() and one.lower() not in _VOWELS, "digit": str.isdigit}


@dataclass(frozen=True, slots=True)
class Spelled:
    """``answers`` holds the one question's place and what it comes to."""

    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str


@dataclass(frozen=True, slots=True)
class _Given:
    """The words a request gives, the way they were set apart, and where they stand."""

    items: tuple[str, ...]
    apart: str
    span: tuple[int, int]


# ── the words that are given ───────────────────────────────────────────


def _taken_apart(text: str) -> tuple[tuple[str, ...], str]:
    lines = [one.strip() for one in text.splitlines() if one.strip()]
    if len(lines) > 1:
        return tuple(_BULLET.sub("", one) for one in lines), "\n"
    if "," in text:
        pieces = [one.strip() for one in re.split(r",\s*(?:and\s+|or\s+)?|\s+(?:and|or)\s+", text)]
        return (tuple(pieces), ", ") if all(pieces) else ((), "")
    return tuple(text.split()), " "


def _given(text: str) -> list[_Given]:
    """What may be the words that are meant: what stands after the last colon, in quotation marks, or in a row with commas."""
    found = []
    if (at := text.rfind(":")) >= 0 and (rest := text[at + 1:].strip(" \n")):
        start = text.index(rest, at + 1)
        items, apart = _taken_apart(rest.rstrip("?.! "))
        found.append(_Given(items, apart, (start, start + len(rest))))
    for one in _QUOTED.finditer(text):
        said = next(filter(None, one.groups()))
        found.append(_Given(_taken_apart(said)[0], _taken_apart(said)[1], one.span()))
    for one in _LISTED.finditer(text):
        # "Sort New York, Rome ..." and "Sort fig, pear ...": what stands before the first and after the last may belong to the request.
        starts = [one.start(), *([one.start() + one[0].index(" ") + 1] if " " in one[0].split(",")[0] else [])]
        ends = [one.end(), *([one.start() + one[0].rindex(" ")] if " " in one[0].split(", ")[-1] else [])]
        # The mark that ends the sentence is no part of its last word.
        found.extend(_Given(*_taken_apart(text[start:end].rstrip(".") if not text[end:].strip() else text[start:end]), (start, end)) for start in starts for end in ends)
    return [one for one in found if one.items]


# ── orders ─────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=256)
def _end_of(word: str) -> tuple[str, int]:
    """What ``word`` is an end of, and which one: ("length", 1) for "longest". ("", 0) where it is the end of nothing words have."""
    from core.language.what_a_word_measures import measured_by
    from core.language.what_a_word_names import degree_of

    for plain in degree_of(word) or ():
        for of in ("length", "size", "number"):
            if end := measured_by(plain, frozenset({of})):
                return ("length" if of == "length" else "amount"), end
    return {"least": ("amount", -1), "greatest": ("amount", 1), "highest": ("amount", 1), "lowest": ("amount", -1)}.get(word, ("", 0))


def _order(words: Sequence[Word], numbers: bool) -> tuple[str, bool] | None:
    """The order ``words`` name: by what, and whether from the last to the first. None where they name none or say more."""
    if (ends := [one.text.lower() for one in words if one.text.lower() in ("a", "z")]) in (["a", "z"], ["z", "a"]):
        return ("letters", ends[0] == "z") if all(one.low in _SMALL | {"order", "from", "to", "alphabetical", "alphabetically"} or one.text.lower() in ("a", "z") for one in words) else None
    said = [one.low for one in words if one.low not in _SMALL and one.low not in ("order", "by", "from", "to", "their", "sequence", "and", "into", "it", "them")]
    turned = [one for one in said if one in ("descending", "decreasing", *_BACKWARDS)]
    known = {"alphabetical": "letters", "alphabetically": "letters", "alphabet": "letters", "lexicographic": "letters", "lexicographical": "letters", "lexicographically": "letters",
             "dictionary": "letters", "numerical": "amount", "numerically": "amount", "numeric": "amount", "length": "length"}
    left = [one for one in said if one not in turned and one not in ("ascending", "increasing")]
    if len(turned) > 1 or len(said) - len(turned) - len(left) + len(turned) > 1:
        return None
    if not left:
        return ("amount" if numbers else "letters", bool(turned)) if said else None
    if len(left) == 1 and left[0] in known:
        return known[left[0]], bool(turned)
    if len(left) == 2 and not turned and left[0] in known.keys() | {"number"}:
        return ("length", False) if left == ["number", "letters"] else None
    if len(left) in (1, 2) and not turned:
        ends = [_end_of(one) for one in left]
        if ends[0][1] and {of for of, _ in ends} == {ends[0][0]} and len({end for _, end in ends}) == len(ends):
            # "Shortest first" and "from shortest to longest" both begin with the short ones.
            return ends[0][0], ends[0][1] > 0
    return None


def _amount(said: str) -> Fraction | None:
    if re.fullmatch(r"-?\d+/[1-9]\d*", said):
        return Fraction(said)
    return read[0] if (read := number_in(said)) is not None else None


def _symbols(text: str) -> str:
    return normalize("NFC", text.casefold())


def _in_order(items: Sequence[str], by: str, turned: bool,
              alphabet: dict[str, int] | None = None) -> tuple[list[str], str] | None:
    if alphabet is not None:
        normalized = {one: _symbols(one) for one in items}
        if by != "letters" or any(not one.isalpha() or not set(one) <= alphabet.keys() for one in normalized.values()):
            return None
        keys = {one: tuple(alphabet[symbol] for symbol in letters) for one, letters in normalized.items()}
        ordered = sorted(items, key=keys.__getitem__, reverse=turned)
        return ordered, "I sorted the words using your letter order, moving to the next letter when two match."
    if by == "amount":
        amounts = {one: much for one in items if (much := _amount(one)) is not None}
        if len(amounts) != len(set(items)):
            return None
        key: Any = amounts.__getitem__
        ties = len(set(amounts.values())) < len(amounts)
    elif by == "length":
        key = len
        ties = len({len(one) for one in items}) < len(set(items))
    else:
        key = str.casefold
        ties = False
    how = {"amount": "Each is put by its size", "length": "Each is put by how many characters it has", "letters": "Each is put by its first letter, and by the next one where those are the same"}[by]
    return sorted(items, key=key, reverse=turned), f"{how}{', from the last to the first' if turned else ''}.{' Those that come out even stay as they were.' if ties else ''}"


#: Every word round the words given has to be understood, so a text that says more than this is about something else and is not parsed.
_LONGEST_ROUND = 300


# ── what is wanted ─────────────────────────────────────────────────────


def _sorts(word: Word) -> bool:
    from core.language.what_a_word_names import an_act_of

    return bool(an_act_of(word.root, most=1, order=1, arrange=0, sort=1))


def _round(text: str, span: tuple[int, int]) -> tuple[list[Word], int] | None:
    from core.language.english_grammar import parse

    before, after = text[:span[0]].rstrip(), text[span[1]:].strip()
    if len(before) + len(after) > _LONGEST_ROUND:
        return None
    document = parse(f"{before} this {after}".strip())
    if document is None:
        return None
    words = list(words_of([one for one in document if not one.is_space]))
    here = len(before) + 1 if before else 0
    return next(((words, at) for at, one in enumerate(words) if one.start == here), None)


def _called(words: Sequence[Word]) -> tuple[Sequence[Word], str]:
    """``words`` after the name of what is to be put in order, and that name: "these numbers", "the following list of cities"."""
    at = 0
    while at < len(words) and (words[at].low in _SMALL or words[at].pos in ("NOUN", "PROPN") and words[at].tag.endswith("S") and at and words[at - 1].low in _SMALL):
        at += 1
        if words[at - 1].low not in _SMALL:
            break
    named = [one.root for one in words[:at] if one.pos in ("NOUN", "PROPN") and one.root not in ("list", "following")]
    return words[at:], named[-1] if named else ""


def _put_in_order(given: _Given, words: Sequence[Word], at: int,
                  alphabet: dict[str, int] | None = None) -> tuple[str, str] | None:
    """ "Sort these words alphabetically: ...", "Put ... in order of length", "Which of these comes last in the alphabet: ...?" """
    if len(given.items) < 2:
        return None
    around = [*words[:at], *words[at + 1:]]
    verb = next((place for place, one in enumerate(around) if one.low not in _SMALL), None)
    if verb is None:
        return None
    numbers = all(_amount(one) is not None for one in given.items)
    head, rest = around[verb], around[verb + 1:]
    if head.low == "which" or head.low == "what":
        # Which one stands at an end.
        come = next((place for place, one in enumerate(rest) if one.root == "come"), None)
        if come is None or any(one.low not in _SMALL for one in rest[:come]) or come + 1 >= len(rest):
            return None
        end = rest[come + 1].low
        order = _order(rest[come + 2:], numbers)
        if end not in ("first", "last") or order is None:
            return None
        line = _in_order(given.items, *order, alphabet)
        return None if line is None else (line[0][0 if end == "first" else -1], f"In that order they are {', '.join(line[0])}.")
    if can_be_done(head.root) and (_sorts(head) or head.root in ("put", "list", "write", "give") and any(one.low == "order" for one in rest) or head.root in ("alphabetize", "alphabetise")):
        rest, named = _called(rest)
        if all(one.low in _SMALL for one in rest):
            order = ("amount" if numbers and head.root == "sort" else "letters", False) if head.root != "arrange" and head.root != "order" else None
        else:
            order = _order(rest, numbers)
        if order is not None and order[0] == "length" and named not in _CALLED and not any(one.root == "letter" for one in rest):
            return None  # "these rivers, from shortest to longest" is about the rivers
        line = _in_order(given.items, *order, alphabet) if order is not None else None
        return None if line is None else (given.apart.join(line[0]), line[1])
    return None


def _which_place(words: Sequence[Word]) -> int | None:
    """The place words like "third", "5th", "last" and "second to last" give, counted from 0 or back from -1."""
    lows = [one.low for one in words]
    if lows == ["last"]:
        return -1
    if len(lows) == 3 and lows[1:] == ["to", "last"] and lows[0] in _ORDINALS:
        return -1 - _ORDINALS[lows[0]]
    if len(lows) == 1 and (lows[0] in _ORDINALS or re.fullmatch(r"\d{1,3}(?:st|nd|rd|th)", lows[0])):
        return _ORDINALS[lows[0]] if lows[0] in _ORDINALS else int(lows[0][:-2]) - 1
    return None


def _its_letters(said: str, words: Sequence[Word], at: int) -> tuple[str, str] | None:
    """What is asked of ``said`` as it is written: turned round, counted, or one letter or word of it."""
    around = [one for place, one in enumerate(words) if place != at and one.root != "be" and (
        one.low not in _SMALL or one.low in ("word", "words") or one.text.lower() == "a" and (words[place - 1].low == "letter" or words[place + 1:] and words[place + 1].low in ("'s", "’s")))]
    # What stands next to it may only say what it is: "the word banana".
    before = [one for one in around if one.start < words[at].start]
    if before and before[-1] is words[at - 1] and before[-1].low in _CALLED:
        around.remove(before[-1])
    lows, roots = [one.low for one in around], [one.root for one in around]
    if len([one for one in lows if one in _BACKWARDS]) == 1 and all(one in _BACKWARDS or root in _SAYS for one, root in zip(lows, roots, strict=True)):
        return said[::-1], "The letters are read from the last to the first."
    if lows[:2] == ["how", "many"]:
        return _how_many(said, [one for one in around[2:] if one.root not in _HAS])
    if len(lows) >= 2 and lows[-1] in (*_COUNTED, "word") and lows[0] in ("what", "give", "write", "say", "name", "which", *_ORDINALS, "last"):
        asked = around[0 if lows[0] in _ORDINALS or lows[0] == "last" else 1:-1]
        place, parts = _which_place(asked), said.split() if lows[-1] == "word" else [one for one in said if _COUNTED[lows[-1]](one)]
        if place is not None and -len(parts) <= place < len(parts):
            return parts[place].strip(".,;:!?\"'"), f"Counted one by one: {', '.join(parts)}."
    return None


def _turned_round(given: _Given, words: Sequence[Word], at: int) -> tuple[str, str] | None:
    around = [one.low for place, one in enumerate(words) if place != at and one.low not in _SMALL]
    return (given.apart.join(reversed(given.items)), "The last comes first.") if around == ["reverse"] else None


def _how_many(said: str, what: Sequence[Word]) -> tuple[str, str] | None:
    """How many of its letters are the one asked for, or of the sort asked for."""
    lows = [one.low for one in what]
    if len(lows) == 1 and (sort := what[0].root) in _COUNTED:
        if sort in ("vowel", "consonant") and "y" in said.lower():
            return None  # it is either, by how it sounds
        found = [one for one in said if _COUNTED[sort](one)]
        return f"{len(found)}.", f"They are {', '.join(found)}." if found else "It has none."
    if lows == ["words"]:
        found = [one for one in said.split() if any(map(str.isalnum, one))]
        return f"{len(found)}.", f"They are {', '.join(found)}."
    letters = {one.lower().strip("'’").removesuffix("s").strip("'’") or "s" for one in lows if one not in ("letter", "letters", "times", "time", "'s", "’s", "'")}
    if len(letters) != 1 or not re.fullmatch("[a-z]", letter := letters.pop()):
        return None
    places = sum(one.lower() == letter for one in said)
    shown = "".join(one.upper() if one.lower() == letter else one.lower() for one in said)
    return f"{places}.", f"They stand out in {shown}." if places else f"There is no {letter} in it."


def _named_word(text: str) -> list[_Given]:
    """A word that stands bare in the request: the last of it, or the one before "backwards"."""
    if re.search(r"\bthe alphabet\W*$", text, re.IGNORECASE):
        at = text.lower().rindex("the alphabet")
        return [_Given((_ALPHABET,), "", (at, at + len("the alphabet")))]
    # "The Bible" and "my name" are things and not words.
    found = re.search(r"(?<!\bthe )(?<!\ba )(?<!\ban )(?<!\bmy )(?<!\byour )(?<!\bthis )(?<!\bhis )(?<!\bher )(?<!\btheir )(?<!\bour )(?<![\w'-])([^\W\d_][\w'-]*)(?=(?:\s+(?:spelled\s+)?(?:backwards?|reversed|have|contain|has|in reverse))?\W*$)", text)
    return [_Given((found[1],), "", found.span(1))] if found else []


def _stated_order(text: str, match: re.Match[str]) -> Spelled | None:
    from core.language.action_authority import action_source

    if not action_source(text).allows(0, len(text)):
        return None
    raw = match["symbols"].strip()
    if raw[:1] == "[" and raw[-1:] == "]":
        raw = raw[1:-1].strip()
    # Either a compact alphabet or separators between individual letters.
    # A multi-letter token next to another would require a tokenization rule.
    parts = re.split(r"\s*(?:,|<|→)\s*|\s+", raw)
    symbols = parts if len(parts) > 1 else normalize("NFC", raw)
    letters = tuple(_symbols(one) for one in symbols)
    if (not 2 <= len(letters) <= 64 or len(set(letters)) != len(letters)
            or any(len(one) != 1 or not one.isalpha() for one in letters)):
        return None
    return _by_an_alphabet(text, match["question"].strip(), letters)


def _by_an_alphabet(text: str, question: str, letters: Sequence[str]) -> Spelled | None:
    if any(c in question.rstrip("?! .") for c in ".;?!"):
        return None
    alphabet = {letter: rank for rank, letter in enumerate(letters)}
    results = set()
    given_words = _given(question)
    quotes = tuple(_QUOTED.finditer(question))
    if len(quotes) > 1 and all(
        re.fullmatch(r"\s*(?:,\s*(?:and\s+|or\s+)?|and\s+|or\s+)\s*", question[left.end():right.start()], re.I)
        for left, right in itertools.pairwise(quotes)
    ):
        items = tuple(next(word for word in match.groups() if word is not None) for match in quotes)
        given_words.append(_Given(items, ", ", (quotes[0].start(), quotes[-1].end())))
    for given in given_words:
        spoken = _round(question, given.span)
        if spoken is not None and (read := _put_in_order(given, *spoken, alphabet)):
            results.add(read)
    if len(results) == 1:
        answer, how = results.pop()
        return Spelled((((0, len(text)), answer),), how)
    return None


def _by_an_alphabet_told(text: str) -> Spelled | None:
    """What comes of the words by an alphabet the sentence before tells of."""
    from core.cognition.an_alphabet_told import alphabet_told, what_is_asked_of_it
    from core.language.action_authority import action_source

    told, stop, question = text.strip().partition(". ")
    if not stop or (letters := alphabet_told(told)) is None or not action_source(text).allows(0, len(text)) or (asked := what_is_asked_of_it(question.strip())) is None:
        return None
    came = _by_an_alphabet(text, asked[0], letters)
    if came is None or asked[1] is None:
        return came
    (span, answer), = came.answers
    return Spelled(((span, asked[1].join(answer.split(", " if ", " in answer else None))),), came.how)


def asked_of_words(text: str) -> Spelled | None:
    """What is asked of the words ``text`` gives, where that is all it asks."""
    if len(text) <= 4096 and (stated := _STATED_ALPHABET.fullmatch(text.strip())):
        return _stated_order(text, stated)
    if len(text) <= 4096 and "alphabet" in text.casefold() and (came := _by_an_alphabet_told(text)):
        return came
    came = set()
    kept = None
    for given in _given(text):
        said = _round(text, given.span)
        if said is None:
            continue
        found = _put_in_order(given, *said)
        if found is None and (one := text[slice(*given.span)].strip("\"“”`'‘’ ?.!")):
            listed = len(given.items) > 1 and any(word.low == "list" for word in said[0][:said[1]])
            found = _its_letters(one, *said) if not listed else _turned_round(given, *said)
        if found is not None:
            came.add(found[0])
            kept = Spelled((((0, len(text)), found[0]),), found[1])
    if kept is None:
        for given in _named_word(text):
            said = _round(text, given.span)
            # "The third word" of something bare is a word in it, and "the characters in Hamlet" are people.
            asks = [one.root for place, one in enumerate(said[0]) if place != said[1] - 1] if said is not None else []
            bare_word = given.items[0] == _ALPHABET or not {"word", "character"} & set(asks) or said is not None and said[0][said[1] - 1].low in _CALLED
            found = _its_letters(given.items[0], *said) if said is not None and bare_word else None
            if found is not None:
                came.add(found[0])
                kept = Spelled((((0, len(text)), found[0]),), found[1])
    return kept if len(came) == 1 else None


def asked_of_stated_alphabet(text: str) -> Spelled | None:
    """Expose the explicit alphabet problem without admitting other spelling turns."""
    if len(text) <= 4096 and (stated := _STATED_ALPHABET.fullmatch(text.strip())):
        return _stated_order(text, stated)
    return None
