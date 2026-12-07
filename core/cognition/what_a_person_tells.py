"""What a person tells her in a turn: of themselves, of what they like and dislike, of the world. Read by her readers, and
kept as their word.

After each exchange her model was asked to "extract factual knowledge" from it, her own reply included, and every fact it
wrote was kept in her knowledge as a fact (core/learning/continuous_learning.py, 6 December 2026). It could write what
nobody said, and what she had said wrongly came back to her as something known. Patterns of words did the same for what a
person likes (core/memory/semantic_fact_extractor.py, removed with its last use on 6 December 2026), and caught two of
thirty things people tell.

Here each sentence of what the person said is read in three steps, each by a part of her that reads words:

1. Whether it asks her something: a question put to her, or an act asked of her (core/language/what_she_is_asked_to_do.py).
   Such a sentence tells nothing to keep.
2. What kind of telling the rest is, by her encoder: something of the speaker, a liking, a disliking, a claim about the
   world, or nothing to keep, nearest by meaning to examples of each (``TELLS``). A sentence is placed only where it is
   clearly nearer one kind than the next, as clearly as the kinds' own examples are when each is read without itself.
   Where it is not, her inference reader reads it against what each kind says of the speaker (``SAYS``), and places it
   where it follows as surely as the middle of the kinds' own examples follow from their own kind, or where it follows
   more than it is contradicted from the kind her encoder found it nearest; otherwise it is not kept.
3. What it is about: the things it names, each with the part it plays there ("the one who is getting married: my
   sister"), as her binder takes them out of the words (core/cognition/what_each_input_is.py held_in).

What is kept is the sentence as said and who said it. A claim about the world is kept as their word, never as a fact; a
source of hers settles it, or it stays theirs. Her own words are not read here: what she said is not something she
learned.

Measured 6 December 2026 on 44 sentences written before this was built (30 that tell something): 15 of the 30 kept, none
wrong. The patterns kept 2, and read "I'm not sure whether I like jazz" as liking jazz. Weighed three ways (whole, without
its things and as its core) it kept 17 with one wrong. Where it does no better: it keeps half of what is told, and lets
the rest go rather than keep it wrongly. The inference step came later the same day. Measured once on 24 sentences written
before it was settled (17 that tell something): the encoder alone kept 10 with 1 wrong, and with the inference step 15
with 2 wrong ("I wonder whether I'd enjoy sailing" as a liking, "My friend thinks I should try yoga" as something of the
speaker). The patterns kept nothing of them. It still lets go of "Honey never spoils".
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.runtime.lockdep import LockRank, checked_lock

logger = logging.getLogger(__name__)

__all__ = ["CLAIM", "DISLIKES", "LIKES", "NAMES", "SAYS", "SELF", "TELLS", "Telling", "how_sure", "the_name_they_tell",
           "what_a_person_tells", "what_it_replaces"]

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
#: What each kind of telling says of the one telling it, as her inference reader reads a sentence against it.
SAYS: dict[str, str] = {SELF: "The speaker tells something about their own life.",
                        LIKES: "The speaker says what they like.",
                        DISLIKES: "The speaker says what they dislike.",
                        CLAIM: "The speaker states a fact about the world."}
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
#: Kept right, kept wrong, and told: on the 84 tellings read while the inference step was settled, and on 24 sentences
#: measured once after (6 December 2026).
MEASURED_INFERRED = {"with her inference reader, while settled": (73, 1, 84), "the patterns, measured once": (0, 0, 17),
                     "the encoder alone, measured once": (10, 1, 17),
                     "with her inference reader, measured once": (15, 2, 17)}


def how_sure() -> float:
    """How surely a telling her readers keep is the kind they read it as: of those they kept when last measured on
    sentences nothing was settled on, the share right, counted with one more right and one more wrong."""
    right, wrong, _told = MEASURED_INFERRED["with her inference reader, measured once"]
    return (right + 1) / (right + wrong + 2)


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


_BAR: list[float] = []


def _own_bar() -> float | None:
    """How surely the kinds' own examples follow from what their kind says (``SAYS``), by her inference reader: the
    middle of those. None where the reader is not to hand."""
    import numpy as np

    from core.epistemics.what_her_record_refutes import how_far_each_follows

    with _MARGIN_LOCK:
        if _BAR:
            return _BAR[0]
    own: list[float] = []
    for kind, examples in TELLS.items():
        if kind not in SAYS:
            continue
        for example in examples:
            follows = how_far_each_follows(example, [SAYS[kind]])
            if follows is None:
                return None
            own.append(float(follows[0]))
    bar = float(np.median(own))
    with _MARGIN_LOCK:
        _BAR[:] = [bar]
    return bar


def _as_inferred(sentence: str, nearest: str) -> str | None:
    """The kind of telling ``sentence`` is by her inference reader, where it follows from what one kind says as surely as
    the kinds' own examples do, or follows more than it is contradicted from what the kind her encoder found it
    ``nearest`` says; None where neither, or where the reader is not to hand."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    follows = how_far_each_follows(sentence, list(SAYS.values()))
    bar = _own_bar() if follows is not None else None
    if follows is None or bar is None:
        return None
    best = max(range(len(follows)), key=follows.__getitem__)
    kind = list(SAYS)[best]
    return kind if follows[best] >= bar or (kind == nearest and follows[best] > 0) else None


def _sentences(turn: str) -> list[str]:
    from core.language.english_grammar import parse

    doc = parse(turn)
    if doc is None:
        return []
    return [s.text.strip() for s in doc.sents if s.text.strip()]


def _asks_her(sentence: str) -> bool:
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )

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
            kind = _as_inferred(sentence, kind)
            if kind is None:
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


#: How far each of two sentences must contradict the other, read both ways by her inference reader, for the newer to
#: replace the older: the chance it follows less the chance it is contradicted, at -0.5 or below each way.
CONTRADICTED_AT = -0.5
#: Written 6 December 2026 before this was built: pairs of something a person told her and something they said later.
#: On 14 held out (7 that replace), the shared words her profile went by replaced 2 with one wrong, and kept nothing at
#: all of 8 of the first sentences; this replaced 7, none wrong. Measured once on 12 more (6 that replace): the shared
#: words 0, keeping nothing of 10; this 6, none wrong. Read one way only, "I like rock too" contradicts "I like jazz".
MEASURED_REPLACES = {"shared words": (2, 1, 7), "this, held out": (7, 0, 7), "this, measured once": (6, 0, 6)}


def what_it_replaces(said: str, kept: Sequence[str]) -> list[int] | None:
    """Which of the things a person told her earlier (``kept``) what they say now (``said``) replaces: each one it
    contradicts and that contradicts it, read both ways by her inference reader, by their positions in ``kept``. A newer
    word that only adds to what was told replaces nothing. None where the reader is not to hand. Blocking: call it off
    the event loop."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    kept = [str(one) for one in kept]
    if not kept or not str(said or "").strip():
        return []
    forward = how_far_each_follows(str(said), kept)
    if forward is None:
        return None
    replaced: list[int] = []
    for at, follows in enumerate(forward):
        if follows > CONTRADICTED_AT:
            continue
        back = how_far_each_follows(kept[at], [str(said)])
        if back is None:
            return None
        if back[0] <= CONTRADICTED_AT:
            replaced.append(at)
    return replaced
