"""Observe exact phrases both speakers use across separate exchanges.

The Cornell Movie-Dialogs Corpus supplies a comparison rate for repeated
words. The library and encoder can downrank phrases explained by ordinary
usage. A result records the words and their occurrences. Shared meaning and
origins require further evidence.
"""
from __future__ import annotations

import ast
import logging
import re
import time
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from core.conation.what_an_exchange_is_about import TASK, WRONG, WhatItIsAbout, _cosine, _t_beyond
from core.knowledge.local_corpus import SEARCH_DEADLINE_S
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.WhatTheyTookUp")

__all__ = ["SPOKEN", "TakenUp", "what_they_took_up"]

#: Where the dialogue between people is kept: the corpus's lines, and which lines make each conversation.
SPOKEN = Path(__file__).resolve().parents[2] / "training" / "raw_data"
_LINES, _TALKS = "movie_lines.txt", "movie_conversations.txt"
_FIELD = " +++$+++ "
#: A word, as her library's index splits one: letters and digits, with an apostrophe inside.
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
MAX_REFERENCE_CHARS = 120
MAX_TRANSCRIPT_CHARS = 16_000
#: Where a word was said in the corpus, packed: its dialogue, its line in that dialogue, and which of the two said it.
_LINE_BITS = 23


@dataclass(frozen=True)
class TakenUp:
    """A phrase the two of them took up from each other."""

    #: As it was first said.
    phrase: str
    #: Who said it first, and who took it up.
    first_by: str
    taken_up_by: str
    #: Indexes in the caller's messages that contain the phrase.
    said_in: tuple[int, ...]
    #: Whether the phrase was found in the reference index.
    corpus_match: bool
    #: At most how often two speakers in the corpus take its rarest word up, in a stretch as long.
    taken_up_by_people: float


def _words(text: str) -> list[str]:
    return [word.casefold() for word in _WORD.findall(str(text or ""))]


def _taken_up(messages: Sequence[tuple[str, str]]) -> dict[tuple[str, ...], list[int]]:
    """Each phrase both of them said whose uses span more than one exchange, with the places that said it: the longest
    way of saying it that was said in the same places."""
    said = [_words(text) for _speaker, text in messages]
    found: dict[tuple[str, ...], list[int]] = {}
    both: dict[tuple[str, ...], list[int]] = {}
    for length in range(1, (MAX_REFERENCE_CHARS + 1) // 2 + 1):
        places: dict[tuple[str, ...], set[int]] = {}
        for place, words in enumerate(said):
            for at in range(len(words) - length + 1):
                phrase = tuple(words[at:at + length])
                if (length == 1 or phrase[:-1] in both) and sum(map(len, phrase)) + length - 1 <= MAX_REFERENCE_CHARS:
                    places.setdefault(phrase, set()).add(place)
        both = {
            phrase: sorted(held) for phrase, held in places.items()
            if len({messages[place][0] for place in held}) > 1 and max(held) - min(held) >= 2
        }
        if not both:
            break
        found.update(both)
    # Every intermediate span between a contained phrase and a longer phrase
    # with the same support has that support too. Only adjacent lengths matter.
    contained = {part for phrase, places in found.items() for part in (phrase[:-1], phrase[1:])
                 if found.get(part) == places}
    return {phrase: places for phrase, places in found.items() if phrase not in contained}


def _at_most(taken: int, of: int) -> float:
    """The most a share can be, of which ``taken`` in ``of`` were seen, at the conventional level (Clopper and
    Pearson's one-sided bound)."""
    if taken >= of:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - WRONG, taken + 1, of - taken))


class _Spoken:
    """The corpus's dialogues, as where each word was said and by which of the two."""

    def __init__(self, folder: Path) -> None:
        talks: dict[tuple[str, frozenset[str]], list[str]] = {}
        with open(folder / _TALKS, encoding="iso-8859-1") as conversations:
            for row in conversations:
                parts = row.rstrip("\n").split(_FIELD)
                if len(parts) == 4:
                    talks.setdefault((parts[2], frozenset(parts[:2])), []).extend(ast.literal_eval(parts[3]))
        #: How many words each line of each dialogue has.
        self.sizes: list[array] = []
        self.where: dict[str, array] = {}
        separator = _FIELD.encode("ascii")
        with open(folder / _LINES, "rb") as lines:
            # Index locations first so tokenized lines are never all held in memory.
            offsets: dict[str, int] = {}
            offset = 0
            for row in lines:
                if row.count(separator) == 4:
                    key, _, _ = row.partition(separator)
                    offsets[key.decode("iso-8859-1")] = offset
                offset += len(row)
            for dialogue, ((_film, pair), ids) in enumerate(talks.items()):
                first = min(pair)
                sizes = array("i")
                for line, key in enumerate(sorted(set(ids) & offsets.keys(), key=lambda key: int(key[1:]))):
                    lines.seek(offsets[key])
                    _, speaker, _, _, text = lines.readline().decode("iso-8859-1").split(_FIELD)
                    words = _words(text)
                    sizes.append(len(words))
                    packed = (dialogue << _LINE_BITS | line) << 1 | (speaker == first)
                    for word in set(words):
                        self.where.setdefault(word, array("q")).append(packed)
                self.sizes.append(sizes)
        self._stretches: tuple[int, list[array], int] | None = None

    def stretches(self, words: int) -> int:
        """How many stretches of at least ``words`` words the dialogues are cut into."""
        count = 0
        for sizes in self.sizes:
            held = 0
            for size in sizes:
                held += size
                if held >= words:
                    count, held = count + 1, 0
        return count

    def _cut(self, words: int) -> tuple[list[array], int]:
        cached = self._stretches
        if cached is None or cached[0] != words:
            cut: list[array] = []
            count = 0
            for sizes in self.sizes:
                of_line, held, open_lines = array("i"), 0, 0
                for size in sizes:
                    of_line.append(count)
                    open_lines += 1
                    held += size
                    if held >= words:
                        count, held, open_lines = count + 1, 0, 0
                # The lines after the last whole stretch belong to none.
                for back in range(open_lines):
                    of_line[len(of_line) - 1 - back] = -1
                cut.append(of_line)
            cached = self._stretches = (words, cut, count)
        return cached[1], cached[2]

    def taken_up(self, word: str, words: int) -> tuple[int, int]:
        """In how many stretches of ``words`` words the two speakers took ``word`` up, and of how many."""
        cut, count = self._cut(words)
        seen: dict[int, list[int]] = {}
        mask = (1 << _LINE_BITS) - 1
        for packed in self.where.get(word, ()):
            dialogue, line, speaker = packed >> (_LINE_BITS + 1), (packed >> 1) & mask, packed & 1
            stretch = cut[dialogue][line]
            if stretch < 0:
                continue
            held = seen.setdefault(stretch, [line, line, 0])
            held[0], held[1], held[2] = min(held[0], line), max(held[1], line), held[2] | (1 << speaker)
        return sum(1 for low, high, by in seen.values() if by == 3 and high - low >= 2), count


_HELD: list[_Spoken | None] = []
_HELD_LOCK = checked_lock("conation.what_they_took_up.spoken")
_LOADING = False


def _spoken() -> _Spoken | None:
    """The corpus, read once and held; None where it is not in her source."""
    global _LOADING
    with _HELD_LOCK:
        if _HELD:
            return _HELD[0]
        if _LOADING:
            return None
        _LOADING = True
    try:
        try:
            spoken = _Spoken(SPOKEN)
        except (OSError, ValueError, SyntaxError) as why:
            logger.info("the dialogue corpus is not read (%s)", why)
            spoken = None
        with _HELD_LOCK:
            _HELD.append(spoken)
        return spoken
    finally:
        with _HELD_LOCK:
            _LOADING = False


def _as_first_said(text: str, phrase: tuple[str, ...]) -> str:
    matches = list(_WORD.finditer(text))
    words = [match[0].casefold() for match in matches]
    for start in range(len(words) - len(phrase) + 1):
        end = start + len(phrase)
        if tuple(words[start:end]) == phrase:
            return text[matches[start].start():matches[end - 1].end()]
    raise ValueError("the cited transcript does not contain the phrase")


def _level(messages: Sequence[tuple[str, str]]) -> float:
    """The conventional level divided among the words said: any of them could have come back."""
    return WRONG / max(1, len({word for _speaker, text in messages for word in _words(text)}))


def _read_back(messages: list[tuple[str, str]], spoken: _Spoken) -> tuple[int, dict[tuple[str, ...], list[int]]]:
    """Where the stretch read begins, and what was taken up in it: the longest stretch back from the latest message
    whose words the corpus has stretches enough to test."""

    def testable(start: int) -> bool:
        stretch = messages[start:]
        size = sum(len(_words(text)) for _speaker, text in stretch)
        return _at_most(0, spoken.stretches(size)) < _level(stretch)

    low, high = 0, len(messages) - 3
    if high < 0 or not testable(high):
        return len(messages), {}
    while low < high:
        middle = (low + high) // 2
        if not testable(middle):
            low = middle + 1
        else:
            high = middle
    return low, _taken_up(messages[low:])


@lru_cache(maxsize=1)
def _reference_reader() -> WhatItIsAbout:
    return WhatItIsAbout()


def what_they_took_up(messages: Sequence[tuple[str, str]], *, about: WhatItIsAbout | None = None) -> list[TakenUp]:
    """Find unusual reuse between speakers, with references into the supplied messages."""
    audible = [(index, str(speaker), str(text)) for index, (speaker, text) in enumerate(messages)
               if text and str(text).strip()]
    said = [(speaker, text) for _index, speaker, text in audible]
    if len(said) < 3 or sum(len(text) for _speaker, text in said) > MAX_TRANSCRIPT_CHARS:
        return []
    deadline = time.monotonic() + SEARCH_DEADLINE_S
    spoken = _spoken()
    if spoken is None:
        return []
    start, candidates = _read_back(said, spoken)
    if not candidates:
        return []
    read = said[start:]
    size = sum(len(_words(text)) for _speaker, text in read)
    level = _level(read)
    rare: dict[tuple[str, ...], tuple[list[int], float]] = {}
    bounds: dict[str, float] = {}
    for phrase, places in candidates.items():
        if time.monotonic() >= deadline:
            return []
        for word in phrase:
            if word not in bounds:
                bounds[word] = _at_most(*spoken.taken_up(word, size))
        bound = min(bounds[word] for word in phrase)
        if bound < level:
            rare[phrase] = (places, bound)
    if not rare:
        return []

    about = about or _reference_reader()
    store = about.store()
    held_by_library = {}
    for phrase in rare:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return []
        coverage = store.holding(" ".join(phrase), up_to=1, deadline_s=remaining)
        if coverage is None:
            return []
        held_by_library[phrase] = coverage
    to_read = [phrase for phrase, held in held_by_library.items() if held]
    theirs_in_the_world: set[tuple[str, ...]] = set()
    if to_read:
        found = _a_sense_of_their_own(read, rare, to_read, about, deadline=deadline)
        if found is None:
            return []
        theirs_in_the_world = found

    kept: dict[tuple[str, ...], TakenUp] = {}
    for phrase, (places, bound) in sorted(rare.items(), key=lambda item: item[1][1]):
        if held_by_library[phrase] and phrase not in theirs_in_the_world:
            continue
        first = read[places[0]][0]
        kept[phrase] = TakenUp(
            phrase=_as_first_said(read[places[0]][1], phrase),
            first_by=first,
            taken_up_by=next(read[place][0] for place in places if read[place][0] != first),
            said_in=tuple(audible[start + place][0] for place in places),
            corpus_match=bool(held_by_library[phrase]),
            taken_up_by_people=bound,
        )
    return [
        observation for phrase, observation in kept.items()
        if not any(phrase[start:end] in kept
                   for end in range(1, len(phrase) + 1) for start in range(end)
                   if start > 0 or end < len(phrase))
    ]


def _company(about: WhatItIsAbout, phrase: tuple[str, ...], *, deadline: float) -> list[str]:
    """The openings of the documents of her library that hold ``phrase`` as written and use it most, as many as are
    drawn by chance, but pages that list senses."""
    from core.conation.what_an_exchange_is_about import CHANCE_DRAWN, _lists_senses

    held: list[str] = []
    for hit in about.store().search(
        " ".join(phrase), limit=CHANCE_DRAWN + 2, as_written=True, deadline_s=deadline - time.monotonic(),
    ):
        if time.monotonic() >= deadline:
            return []
        opening = about._opening(hit.doc_id, hit.title)
        if not _lists_senses(hit.title, opening):
            held.append(opening)
    return held[:CHANCE_DRAWN]


def _masked(text: str, phrase: tuple[str, ...]) -> str:
    """``text`` without ``phrase`` in it: what was said around it."""
    pattern = r"(?<![^\W_])" + r"[\W_]+".join(re.escape(word) for word in phrase) + r"(?![^\W_])"
    return " ".join(re.sub(pattern, " ", str(text or ""), flags=re.IGNORECASE).split())


def _pairwise(vectors: Sequence[Sequence[float]]) -> list[float]:
    return [_cosine(vectors[i], vectors[j]) for i in range(len(vectors)) for j in range(i + 1, len(vectors))]


def _a_sense_of_their_own(
    messages: Sequence[tuple[str, str]],
    rare: dict[tuple[str, ...], tuple[list[int], float]],
    to_read: list[tuple[str, ...]],
    about: WhatItIsAbout,
    *,
    deadline: float,
) -> set[tuple[str, ...]] | None:
    """The phrases her library has a sense for that the two of them did not mean: the documents using it come nearer
    one another than documents drawn by chance do, beyond the level divided among the phrases read, so the library
    means something by it; and they come no nearer what was said around it, the phrase taken out, than documents drawn
    by chance come. None where her encoder gave nothing."""
    from core.memory.embedding_model import query_prompt

    space = about.meaning_space()
    chance = about._drawn_by_chance()
    if not chance:
        return None
    by_chance_together = _pairwise(chance)
    level = WRONG / len(to_read)
    theirs: set[tuple[str, ...]] = set()
    for phrase in to_read:
        if time.monotonic() >= deadline:
            return None
        company = _company(about, phrase, deadline=deadline)
        if len(company) < 2:
            continue
        around = " ".join(_masked(messages[place][1], phrase) for place in rare[phrase][0])
        read = about._vectors([query_prompt(TASK) + around, *company])
        if len(read) != len(company) + 1:
            return None
        said, rest = read[0], read[1:]
        together = _pairwise(rest)
        _beyond, apart_by_chance = _t_beyond(sum(together) / len(together), by_chance_together)
        if apart_by_chance >= level:
            continue
        near = sum(_cosine(said, vector) for vector in rest) / len(rest)
        _beyond, near_by_chance = _t_beyond(near, [_cosine(said, vector) for vector in chance])
        if near_by_chance >= level:
            theirs.add(phrase)
    return theirs if time.monotonic() < deadline and space == about.meaning_space() else None


#: How it read conversations made up apart from it (right, wrong, of how many that were theirs), each set read once.
MEASURED = {
    "the first set, with how common a word is in her library": (5, 4, 8),
    "the second set, with how people take words up": (3, 2, 8),
    "the third set, with the library's own sense": (5, 6, 6),
}
