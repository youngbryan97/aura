"""Whether a piece of writing read off a screen is a word of the language, and which word a near miss was.

Text read off a game's screen comes back with its letters half right: "Leuel"
for Level, "Ini" for nothing at all. Said aloud as read, a readout of the
score was "Ini 0, iin 0, x 5" (LIVE 2026-10-07). A person reading the same
screen either knows the word or does not say it. The words are the system's
own word list where there is one, and the system's spelling checker, which
knows the words and names of now that a 1934 dictionary does not ("box",
"website", "Scooby"); a near miss of a longer word (one letter out, or two in
a long word) is that word; anything else is not a word.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path

from core.runtime.lockdep import checked_lock

__all__ = ["as_said_inside", "is_a_word", "is_elided", "names_run_together", "the_word", "words_of"]

#: Where a system keeps its word list.
_LISTS = (Path("/usr/share/dict/words"), Path("/usr/share/dict/web2"))

#: Small words that join a name rather than name anything.
_JOINING = frozenset("a an the of to in on at by for and or with from".split())

#: The small words French shortens before a vowel, all of them: de, le, la, ce, je, ne, se, te, me, que.
_ELIDED_WORDS = frozenset({"d", "l", "c", "j", "n", "s", "t", "m", "qu"})


def is_a_word(written: str) -> bool:
    """Whether what is written is a word of the language, as the system's word list has it. With no list, nothing is."""
    return _is_known(str(written or "").strip().lower(), _known())


def names_run_together(text: str) -> dict[str, str]:
    """Each name in ``text`` that was written with the next word on it, and the two apart: "Tomhas" is "Tom has" where "Tom" and "has" both
    stand by themselves elsewhere in it. Not a word the language has, nor one that is said twice, nor one that comes apart in two ways."""
    said = Counter(re.findall(r"[^\W\d_]+", text))
    apart = {}
    for word, times in said.items():
        if times == 1 and word[:1].isupper() and has_system_word_list() and not is_a_word(word):
            cuts = [at for at in range(2, len(word) - 1) if word[:at] in said and word[at:] in said]
            if len(cuts) == 1:
                apart[word] = f"{word[:cuts[0]]} {word[cuts[0]:]}"
    return apart


def has_system_word_list() -> bool:
    """Whether the host supplied the vocabulary used by the spelling reader."""
    return bool(_known())


def is_elided(before: str, after: str) -> bool:
    """Whether an apostrophe between the two stands for what French drops, as in d'etat and l'oeuvre: the end of a small word before
    a vowel or an h, and nowhere else."""
    return before.lower() in _ELIDED_WORDS and unicodedata.normalize("NFD", after)[:1].lower() in tuple("aeiouyh")


@cache
def _known() -> frozenset[str]:
    for listed in _LISTS:
        try:
            return frozenset(w.strip().lower() for w in listed.read_text("utf-8", errors="ignore").splitlines() if w.strip())
        except OSError:
            continue
    return frozenset()


#: Letters reading text mistakes for one another, both ways: what is read, and what it may have been.
_MISREAD = (("u", "v"), ("v", "u"), ("i", "l"), ("l", "i"), ("1", "l"), ("0", "o"), ("rn", "m"), ("vv", "w"), ("cl", "d"),
            ("5", "s"), ("8", "b"), ("c", "e"), ("e", "c"), ("n", "h"), ("h", "n"))


def _is_known(word: str, known: frozenset[str]) -> bool:
    """Whether ``word`` is in the list as it is, or as a plural or other form of a word that is."""
    if word in known:
        return True
    for ending, base in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ing", ""), ("ing", "e"), ("ed", "e")):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and word[: -len(ending)] + base in known:
            return True
    return False


#: One question at a time to the spelling checker, which is not made to be asked from many threads at once.
_ASKING = checked_lock("words_of_the_language.asking")


@cache
def _checker() -> object | None:
    """The system's spelling checker, where the system has one she can ask."""
    try:
        from AppKit import NSSpellChecker  # noqa: PLC0415 - macOS only, and only when first asked

        return NSSpellChecker.sharedSpellChecker()
    except Exception:  # noqa: BLE001 - not a failure: no checker is a narrower vocabulary
        return None


#: Letters that look alike enough for reading text to take one for another. A guess that differs from what was read
#: only by such letters is what was written; one that differs otherwise is another word ("trelalts" is not "trellis").
_LOOK_ALIKE = tuple(frozenset(group) for group in ("aoecu", "ilj1tf", "uvy", "nmhr", "cge", "bh86", "s5", "z2", "qg9", "dcl"))


def _misread_as(read: str, word: str) -> bool:
    """Whether ``word`` could have been read as ``read``: the same length, apart only by letters that look alike,
    by one letter (two in a word of seven or more)."""
    if len(read) != len(word):
        return False
    apart = [(a, b) for a, b in zip(read, word, strict=True) if a != b]
    return 0 < len(apart) <= (1 if len(read) < 7 else 2) and all(any(a in g and b in g for g in _LOOK_ALIKE) for a, b in apart)


#: The language the spelling checker is asked in.
_SPELLED_IN = "en_US"


@cache
def _spelled(read: str) -> str | None:
    """The word the spelling checker takes ``read`` (four letters or more, as written) for: itself where it is spelled
    right, its first guess where that could have been misread as it, else None."""
    checker = _checker()
    plain = read.lower()
    if checker is None or not read.isalpha() or len(read) < 4:
        return None
    form = read.capitalize() if read.isupper() else read
    try:
        with _ASKING:
            missed = checker.checkSpellingOfString_startingAt_language_wrap_inSpellDocumentWithTag_wordCount_(  # type: ignore[attr-defined]
                form, 0, _SPELLED_IN, False, 0, None)[0]
            if missed.length == 0:
                return plain
            guesses = checker.guessesForWordRange_inString_language_inSpellDocumentWithTag_(  # type: ignore[attr-defined]
                (0, len(form)), form, _SPELLED_IN, 0) or []
    except Exception:  # noqa: BLE001 - not a failure: a checker that cannot answer has said nothing
        return None
    # A guess only for a word of five letters or more: a short one has too many neighbours, and "toct" taken for
    # "tact" is a wrong word where "toct" was only an unread one.
    for guess in list(guesses)[:1] if len(plain) >= 5 else []:
        word = str(guess).lower()
        if word.isalpha() and _misread_as(plain, word):
            return word
    return None


def the_word(read: str) -> str | None:
    """The word ``read`` is, as the language spells it: itself, or the word one misread letter from it, or None."""
    raw = str(read or "").strip().lower()
    plain = re.sub(r"[^a-z0-9]", "", raw)
    if len(re.sub(r"[^a-z]", "", plain)) < 2:
        return None
    known = _known()
    if not known:
        letters = re.sub(r"[^a-z]", "", plain)
        return letters if len(letters) >= 3 and letters == plain else None  # no list here: a word is letters enough to be one
    if plain.isalpha() and _is_known(plain, known):
        return plain
    # One misreading of the kind reading text makes, anywhere in it, and the word it then is; only in a word long
    # enough that a near neighbour is likely the one meant ("Leuel" is level; "Ini" is not anything).
    if len(plain) < 4:
        return None
    for wrong, right in _MISREAD:
        start = plain.find(wrong)
        while start >= 0:
            fixed = plain[:start] + right + plain[start + len(wrong):]
            if fixed.isalpha() and len(fixed) >= 3 and _is_known(fixed, known):
                return fixed
            start = plain.find(wrong, start + 1)
    return _spelled(re.sub(r"[^A-Za-z]", "", str(read or "").strip()) if plain.isalpha() else plain)


@cache
def _spelled_as_listed() -> tuple[frozenset[str], frozenset[str]]:
    """The system's word list as it spells its words: the ones it lists in small letters, and the ones it lists with a
    capital (names: Dexter, Ed)."""
    for listed in _LISTS:
        try:
            words = [w.strip() for w in listed.read_text("utf-8", errors="ignore").splitlines() if w.strip()]
        except OSError:
            continue
        return frozenset(w for w in words if w.islower()), frozenset(w.lower() for w in words if w[:1].isupper())
    return frozenset(), frozenset()


def as_said_inside(text: str) -> str:
    """A sentence as it is said inside another: its first word in small letters where it is a word of the language and
    not a name or a short form ("A hamster game" is "a hamster game"; "Dr. Fruitenstein", "NBA 2K" and "I" stay)."""
    said = " ".join(str(text or "").split()).rstrip(".")
    first = re.match(r"[A-Za-z]+", said)
    if not first:
        return said
    word = first.group(0)
    if word == "I" or (len(word) >= 2 and word.isupper()):
        return said
    common, named = _spelled_as_listed()
    lower = word.lower()
    if word == "A" or (_is_known(lower, common) and lower not in named) or not common:
        return said[:1].lower() + said[1:]
    return said


def words_of(name: str, *, most: int = 2) -> str | None:
    """A name read off a screen as words of the language ("Leuel" is "level"), or None where it is not a name of words.

    A name is at most ``most`` words that name something, every one of them a
    word; the small words that join them do not count, and a name of nothing
    else ("of the") is not a name.
    """
    parts = [p for p in re.findall(r"[A-Za-z0-9]+", str(name or "")) if re.search(r"[A-Za-z]", p)]
    naming = [p for p in parts if p.lower() not in _JOINING]
    if not naming or len(naming) > most or parts[0].lower() in _JOINING or parts[-1].lower() in _JOINING:
        return None
    # A naming word of one or two letters is a scrap of a misread one ("time di" for "time limit"), but for the few
    # short names screens use for what they count (offline 2026-10-11 "Time 3, time di 14" was said aloud).
    if any(len(p) < 3 and p.lower() not in _SHORT_NAMES for p in naming):
        return None
    words = [p.lower() if p.lower() in _SHORT_NAMES else the_word(p) if p.lower() not in _JOINING else p.lower()
             for p in parts]
    return " ".join(words) if all(words) else None


#: The short names screens use for what they count.
_SHORT_NAMES = frozenset({"hp", "xp", "mp", "lv", "lvl", "pts", "ft", "km", "mph", "ko", "no"})
