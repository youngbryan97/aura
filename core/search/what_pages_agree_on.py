"""Which sentences of the pages read to give as the answer: those near the question that other pages bear out.

Sentences were chosen by how many of the question's words they held, each counted the same. A heading that repeats the
question holds them all and says nothing. Two things the pages show by themselves are used here. A word of the question
counts by how rare it is among the sentences read, so the subject's own name, which is everywhere, decides little. And what
a sentence adds to the question counts by how far other pages say it too, close to the same words: pages with nothing in
common but the subject repeat its answer, and each page has one vote. A sentence is worth as much as its page is about the
question, so that where one page is the very one asked for, it is heard first. Nothing here knows what a question is about.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence

__all__ = ["borne_out"]

#: How many of the words a sentence adds are weighed, the best borne out first: a long sentence is not better for its length.
_WORDS_WEIGHED = 3
#: A word in fewer than about one sentence in twenty has its whole say (e to the 3rd).
_RARE_ENOUGH = 3.0


def borne_out(asked: str, said: Sequence[tuple[str, str]], words_of: Callable[[str], Iterable[str]],
              standing: Mapping[str, float] | None = None) -> list[int]:
    """The places of the sentences in ``said``, each (the page it is from, what it says), best first; those with no word of
    the question are left out. ``words_of`` reads the content words of a text, and ``standing`` is how far each page is about
    the question, beside the others; pages not in it stand as high as the highest."""
    wanted = set(words_of(asked))
    words = [set(words_of(sentence)) for _page, sentence in said]
    held = Counter(word for each in words for word in each)
    rare = {word: max(math.log((len(said) + 1) / (held[word] + 0.5)), 0.0) for word in set(held) | wanted}
    whole = sum(rare[word] for word in wanted) or 1.0
    near = [sum(rare[word] for word in each & wanted) / whole for each in words]
    # Each page's say on a word is as strong as the nearest to the question of its sentences that hold it.
    votes: defaultdict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))
    for (page, _sentence), each, nearness in zip(said, words, near, strict=True):
        for word in each - wanted:
            votes[word][page] = max(votes[word][page], nearness)
    others = {word: (sum(by.values()) - max(by.values())) * min(1.0, rare[word] / _RARE_ENOUGH) for word, by in votes.items()}
    highest = max((standing or {}).values(), default=0.0)
    stands = {page: max(value, 0.0) / highest for page, value in (standing or {}).items()} if highest > 0.0 else {}
    worth = [stands.get(page, 1.0) * (nearness + sum(sorted((others[word] for word in each - wanted), reverse=True)[:_WORDS_WEIGHED])
                                      / _WORDS_WEIGHED)
             for (page, _sentence), nearness, each in zip(said, near, words, strict=True)]
    return sorted((place for place, nearness in enumerate(near) if nearness > 0.0), key=lambda place: -worth[place])
