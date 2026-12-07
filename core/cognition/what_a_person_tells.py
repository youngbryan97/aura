"""What a person tells her in a turn: of themselves, of what they like and dislike, of the world. Read by her readers, and
kept as their word.

After each exchange her model was asked to "extract factual knowledge" from it, her own reply included, and every fact it
wrote was kept in her knowledge as a fact (core/learning/continuous_learning.py, 6 December 2026). It could write what
nobody said, and what she had said wrongly came back to her as something known. Patterns of words did the same for what a
person likes (core/memory/semantic_fact_extractor.py), and caught two of thirty things people tell.

Here each sentence of what the person said is read in three steps, each by a part of her that reads words:

1. Whether it asks her something: a question put to her, or an act asked of her (core/language/what_she_is_asked_to_do.py).
   Such a sentence tells nothing to keep.
2. What kind of telling the rest is, by her encoder: something of the speaker, a liking, a disliking, a claim about the
   world, or nothing to keep, nearest by meaning to examples of each (``TELLS``). A sentence is placed only where it is
   clearly nearer one kind than the next, as clearly as the kinds' own examples are when each is read without itself;
   otherwise it is not kept.
3. What it is about: the things it names, each with the part it plays there ("the one who is getting married: my
   sister"), as her binder takes them out of the words (core/cognition/what_each_input_is.py held_in).

What is kept is the sentence as said and who said it. A claim about the world is kept as their word, never as a fact; a
source of hers settles it, or it stays theirs. Her own words are not read here: what she said is not something she
learned.

Measured 6 December 2026 on 44 sentences written before this was built (30 that tell something): 15 of the 30 kept, none
wrong. The patterns kept 2, and read "I'm not sure whether I like jazz" as liking jazz. Weighed three ways (whole, without
its things and as its core) it kept 17 with one wrong. Where it does no better: it keeps half of what is told, and lets
the rest go rather than keep it wrongly.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.runtime.lockdep import LockRank, checked_lock

logger = logging.getLogger(__name__)

__all__ = ["CLAIM", "DISLIKES", "LIKES", "NAMES", "SELF", "TELLS", "Telling", "the_name_they_tell", "what_a_person_tells"]

SELF, LIKES, DISLIKES, CLAIM, NOTHING = "of themselves", "likes", "dislikes", "a claim", "nothing to keep"

#: Examples of each kind of telling, none of them from her conversations.
TELLS: dict[str, tuple[str, ...]] = {
    SELF: ("I'm a teacher.", "I live in Berlin.", "My brother is a pilot.", "I had surgery last year.",
           "We have two cats.", "I don't eat meat."),
    LIKES: ("I like chess.", "I love the sea.", "Board games are my favourite.", "I enjoy cooking."),
    DISLIKES: ("I dislike crowds.", "I hate the cold.", "Traffic drives me mad.", "Cheese tastes awful to me."),
    CLAIM: ("The museum closes at six.", "Whales are mammals.", "The train was late again today.",
            "Someone told me the shop shut down."),
    NOTHING: ("How are you?", "Please close the window.", "If it rains we could stay in.", "Perhaps I'll go later.",
              "Good night!", "Tell me a joke.", "I'm not sure about that."),
}
MEASURED = {"what the patterns kept": (2, 1, 30), "this, weighed whole": (15, 0, 30), "weighed three ways": (17, 1, 30)}
#: A sentence that tells the speaker's own name, beside ones that name somebody else or say something else of the speaker.
NAMES: dict[str, tuple[str, ...]] = {
    "their own name": ("My name is Ana.", "Call me Tom.", "I'm Raj, nice to meet you.", "People call me Kit.",
                       "I go by Mo."),
    "not their name": ("My sister is Lena.", "I'm tired.", "I'm with Paul.", "I'm a teacher.", "Call me later.",
                       "I'm reading Dickens.", "My cat is called Pip."),
}
#: Of 18 sentences written before this was built (7 that tell a name), 6 December 2026: the trigger words it replaced
#: ("i'm ", "call me ") kept 4 names right and 10 wrong ("tired", "not", "in", "going"); this keeps 5 right, none
#: wrong. It misses "Hi, I am Dr. Okafor." and "This is Marcus speaking."
MEASURED_NAMES = {"trigger words": (4, 10, 7), "by meaning and the proper noun": (5, 0, 7)}


@dataclass(frozen=True)
class Telling:
    """One thing a person told her: the sentence as said, who said it, what kind of telling it is, and what it names,
    each with the part it plays there."""

    said: str
    by: str
    kind: str
    about: tuple[tuple[str, str], ...] = ()


_MARGIN: dict[tuple, float | None] = {}
_MARGIN_LOCK = checked_lock("cognition.what_a_person_tells.margin", rank=LockRank.LEAF)


def _own_margin(kinds: Mapping[str, Sequence[str]]) -> float | None:
    """How much nearer its own kind each example is than the next, with itself left out: the middle of those. None where
    her encoder is not to hand."""
    import numpy as np

    from core.cognition.what_a_sentence_asks import nearness_to

    key = tuple((name, tuple(said)) for name, said in kinds.items())
    with _MARGIN_LOCK:
        if key in _MARGIN:
            return _MARGIN[key]
    names = list(kinds)
    margins: list[float] = []
    for name in names:
        for at, example in enumerate(kinds[name]):
            left = {k: tuple(e for i, e in enumerate(v) if not (k == name and i == at)) or tuple(v)
                    for k, v in kinds.items()}
            near = nearness_to([example], left)
            if near is None:
                return None
            row, mine = near[0], names.index(name)
            margins.append(float(row[mine] - max(row[i] for i in range(len(names)) if i != mine)))
    margin = float(np.median(margins)) if margins else None
    with _MARGIN_LOCK:
        _MARGIN[key] = margin
    return margin


def _sentences(turn: str) -> list[str]:
    from core.language.english_grammar import parse

    doc = parse(turn)
    if doc is None:
        return []
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def _asks_her(sentence: str) -> bool:
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_questions_put_to_her

    return bool(the_questions_put_to_her(sentence)) or bool(the_acts_asked_of_her(sentence))


def what_a_person_tells(turn: str, *, by: str) -> list[Telling]:
    """What ``by`` told her in ``turn``, sentence by sentence, where her readers can say clearly. [] where the grammar of
    English or her encoder is not to hand. Blocking: call it off the event loop."""
    from core.cognition.what_a_sentence_asks import nearness_to
    from core.cognition.what_each_input_is import held_in

    statements = [s for s in _sentences(str(turn or "")) if not _asks_her(s)]
    if not statements:
        return []
    near = nearness_to(statements, TELLS)
    margin = _own_margin(TELLS) if near is not None else None
    if near is None or margin is None:
        return []
    names = list(TELLS)
    out: list[Telling] = []
    for sentence, row in zip(statements, near, strict=True):
        order = row.argsort()[::-1]
        kind = names[int(order[0])]
        if kind == NOTHING or row[order[0]] - row[order[1]] < margin:
            continue
        about = tuple((str(one.value), one.part) for one in held_in(sentence, by))
        out.append(Telling(said=sentence, by=by, kind=kind, about=about))
    return out


def the_name_they_tell(said: str) -> str:
    """The name a person tells her is theirs in ``said``: a sentence her encoder reads as telling their own name, as
    clearly as the examples are read without themselves, and the last proper noun in it, by the grammar. "" where none
    is told, or where the grammar or her encoder is not to hand. Blocking: call it off the event loop."""
    from core.cognition.what_a_sentence_asks import nearness_to
    from core.language.english_grammar import parse

    for sentence in _sentences(str(said or "")):
        near = nearness_to([sentence], NAMES)
        margin = _own_margin(NAMES) if near is not None else None
        if near is None or margin is None or near[0][0] - near[0][1] < margin:
            continue
        doc = parse(sentence)
        names = [token.text for token in doc or () if token.pos_ == "PROPN"]
        if names:
            return names[-1]
    return ""
