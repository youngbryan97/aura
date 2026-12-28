"""Intersect source edits with a pure grammar, preserving source coordinates.

A spelling is a hypothesis. Keep the unedited path at every position, and
accept a repair only when exactly one complete source survives. The caller
supplies the grammar and the spans in which text is data. This module has
no interface for taking an action or supplying a tool argument.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from itertools import product
from math import prod
from string import ascii_lowercase

from core.language.measured_speech import contains_number_repair, measured_speech
from core.language.source_wordings import one_edit
from core.language.typography import quotation_spans
from core.language.words_of_the_language import _is_known, has_system_word_list, is_a_word
from core.utils.english_cardinals import read_spoken_integer, read_spoken_ordinal

_LETTERS = re.compile(r"(?<![\w\\'’])[A-Za-z]{4,24}(?![\w'’])")
_MAX_PATHS = 16


@dataclass(frozen=True, slots=True, order=True)
class Revision:
    start: int
    stop: int
    replacement: str

    def changes(self, span: tuple[int, int]) -> bool:
        return self.start < span[1] and span[0] < self.stop


def revised_text(text: str, revisions: Sequence[Revision]) -> str:
    """Apply non-overlapping changes against the original, never against a previous edit."""
    parts = []
    start = 0
    for edit in revisions:
        if not start <= edit.start < edit.stop <= len(text):
            raise ValueError("invalid or overlapping revision")
        parts.extend((text[start:edit.start], edit.replacement))
        start = edit.stop
    return "".join((*parts, text[start:]))


def original_span(span: tuple[int, int], revisions: Sequence[Revision]) -> tuple[int, int]:
    """Transport a parsed constituent back across edits at word boundaries."""
    def boundary(point: int, *, beginning: bool) -> int:
        offset = 0
        for revision in revisions:
            left = revision.start + offset
            right = left + len(revision.replacement)
            if point < left:
                break
            if point == left == right:
                return revision.stop if beginning else revision.start
            if point == left:
                return revision.start
            if point == right:
                return revision.stop
            if point < right:
                raise ValueError("the constituent starts or ends inside a proposed word")
            offset += right - left - (revision.stop - revision.start)
        return point - offset

    start, end = boundary(span[0], beginning=True), boundary(span[1], beginning=False)
    if end <= start:
        raise ValueError("the constituent has no extent in the source")
    return start, end


def changes_in(text: str, revisions: Sequence[Revision]) -> str:
    """Show what changed at the source, including any explicit self-correction."""
    changes = []
    for edit in revisions:
        original = text[edit.start:edit.stop].strip()
        if edit.replacement:
            changes.append(f"“{original}” → “{edit.replacement}”")
        elif edit.start > 0 or original[:1].isdigit():
            new = re.match(r"[+−-]?\d+", text[edit.stop:])
            if new:
                changes.append(f"“{original} {new[0]}” → “{new[0]}”")
    return ", ".join(changes)


def _edits(word: str) -> Iterator[str]:
    for position in range(len(word) + 1):
        before, after = word[:position], word[position:]
        if after:
            yield before + after[1:]
        if len(after) > 1:
            yield before + after[1] + after[0] + after[2:]
        for letter in ascii_lowercase:
            yield before + letter + after
            if after:
                yield before + letter + after[1:]


def _numeric(word: str) -> bool:
    return read_spoken_integer(word) is not None or read_spoken_ordinal(word) is not None


@cache
def _portable_words() -> frozenset[str]:
    """Reuse the grammar's English vocabulary on hosts without a word list."""
    import zipfile

    from spacy.lang.en.stop_words import STOP_WORDS

    from core.language.what_a_word_names import _read

    words = set(STOP_WORDS)
    for part in ("noun", "verb", "adj", "adv"):
        try:
            source = _read((f"index.{part}", f"{part}.exc"))
        except (OSError, zipfile.BadZipFile):
            continue
        if source is not None:
            for content in source:
                for line in content.splitlines():
                    lemma = line.partition(b" ")[0]
                    if lemma.isalpha():
                        words.add(lemma.decode("ascii"))
    return frozenset(words)


def _lexical(word: str) -> bool:
    if is_a_word(word):
        return True
    if not has_system_word_list() and _is_known(word, _portable_words()):
        return True
    if word.endswith(("est", "er")):
        from core.language.what_a_word_names import degree_of

        return bool(degree_of(word))
    return False


def names_run_together(text: str) -> dict[str, str]:
    """Each name in ``text`` that was written with the next word on it, and the two apart: "Tomhas" is "Tom has" where "Tom" and "has" both
    stand by themselves elsewhere in it. Not a word the language has, nor one that is said twice, nor one that comes apart in two ways."""
    said = Counter(re.findall(r"[^\W\d_]+", text))
    apart = {}
    for word, times in said.items():
        if times == 1 and word[:1].isupper() and not _lexical(word.lower()):
            cuts = [at for at in range(2, len(word) - 1) if word[:at] in said and word[at:] in said]
            if len(cuts) == 1:
                apart[word] = f"{word[:cuts[0]]} {word[cuts[0]:]}"
    return apart


@lru_cache(maxsize=512)
def _alternatives(word: str) -> tuple[str, ...]:
    if _lexical(word) or _numeric(word):
        return ()
    neighbors = {w for w in _edits(word) if one_edit(word, w) and _lexical(w)}
    if any(_numeric(w) for w in neighbors):
        return ()  # A missing or corrupted quantity cannot be supplied from a dictionary.
    return tuple(sorted(neighbors))


def _paths(text: str, protected: Sequence[tuple[int, int]]) -> Iterator[tuple[Revision, ...]]:
    if quotation_spans(text, include_unclosed=True) or "`" in text:
        return
    speech = measured_speech(text, punctuated_opening=True)
    explicit = [Revision(a, b, "") for a, b, _ in speech.repairs]
    if speech.opening_end:
        explicit.insert(0, Revision(0, speech.opening_end, ""))
    if any(edit.changes(span) for edit in explicit for span in protected):
        return
    groups: dict[str, list[tuple[int, int]]] = {}
    choices: dict[str, tuple[str, ...]] = {}
    for match in _LETTERS.finditer(speech.text):
        if any(lo < match.end() and match.start() < hi for lo, hi in protected):
            continue
        surface = match[0]
        if not surface.islower() and not (surface.istitle() and not speech.text[:match.start()].strip()):
            continue
        word = surface.lower()
        if options := _alternatives(word):
            groups.setdefault(word, []).append(match.span())
            choices[word] = (word, *options)
            if len(groups) > 2 or prod(map(len, choices.values())) > _MAX_PATHS:
                return
    if sum(map(len, groups.values())) + len(explicit) > 6:
        return
    for path in product(*choices.values()):
        edits = explicit.copy()
        for word, target in zip(groups, path, strict=True):
            if word != target:
                edits.extend(Revision(a, b, target) for a, b in groups[word])
        if edits:
            yield tuple(sorted(edits))


def complete_reading[T](
    text: str, grammar: Callable[[str], T | None], *, protected: Sequence[tuple[int, int]] = (),
) -> tuple[T, tuple[Revision, ...]] | None:
    """Parse literally first. Never choose between distinct complete repairs."""
    if not 0 < len(text) <= 4096 or any(contains_number_repair(text[a:b]) for a, b in protected):
        return None
    if (literal := grammar(text)) is not None:
        return literal, ()
    candidate = None
    for edits in _paths(text, protected):
        if (parsed := grammar(revised_text(text, edits))) is None:
            continue
        if candidate is not None:
            return None
        candidate = parsed, edits
    return candidate
