"""Whether an end a place is for has been reached, told from what she sees and what the place says, by its kind.

A person playing a game they have never seen knows when they have done what it asked: the mouse is in the cage, the
counter says ten stars, the screen says "You win!", the mail program says the message was sent. Nobody tells them in
a sentence that matches the goal's; they look at what the goal is about. So does this. The end is read by her reading
of sentences (core/cognition/what_a_sentence_asks.py): what is to be done, to what, where. Then each kind of evidence
that can bear on it is asked, and each says yes, no, or that it cannot tell:

- a relation between named things, measured where perception found them
  (core/perception/relations_between_things.py): "Get the mouse into the cage" holds when the mouse's box is inside
  the cage's. A thing not found is not a relation shown not to hold.
- a count to reach, against what the place counts (core/agency/what_she_plays_for.py target_in): "Collect 10 stars"
  holds at ten stars, by the counter whose name is the end's thing or its act.
- what the place declares of the round (core/language/how_a_game_ended.py): a loss is never the end reached; a win is,
  unless the end asks for more than one ("Clear every level", a number of them), which a single win does not show.
- the end's own act said done of the end's own thing: "Send the message" holds where the screen says the message was
  sent, as the verb's past participle or past, and not where it says it could not be.

None of these knows a game, a program or a word: the relation is the end's own preposition measured on boxes, the count
the end's own number, the act the end's own verb. Her model read and decided whether a goal was met until 1 December
2026, where anything did; what it is replaced with says where it cannot tell.
"""
from __future__ import annotations

import functools
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("Aura.WhetherAnEndIsReached")

__all__ = ["Reached", "whether_reached"]

#: The kinds of evidence, in the order they are asked.
RELATION, COUNT, DECLARED, DONE = "relation", "count", "declared", "done"


@dataclass(frozen=True)
class Reached:
    """Whether an end is reached: True, False, or None where nothing she has can tell; by which kind of evidence, and
    what it was."""

    reached: bool | None
    kind: str = ""
    evidence: str = ""


def _words(text: str) -> set[str]:
    from core.agency.where_things_lead import _named

    return _named(text)


@functools.lru_cache(maxsize=64)
def _of_the_end(end: str) -> tuple[Any | None, Any | None]:
    """The end read as a step (what is done, to what, where) and its parse, or Nones where it reads as none: once for
    each end, as it is asked at every look. What it is done to, where and by which verb are the grammar's alone."""
    from core.cognition.what_a_sentence_asks import steps_asked
    from core.language.english_grammar import parse

    steps = steps_asked(end)
    return (steps[0] if steps else None), parse(" ".join(str(end or "").split()))


#: The determiners that take all of a kind, the grammar's own closed class (the parse marks them as determiners and no
#: more): with "not", the only words this reads as words.
_ALL_OF_A_KIND = frozenset({"every", "each", "all"})


def _asks_for_more_than_one(doc: Any) -> bool:
    """Whether the end's thing is counted or taken as a whole ("every level", "all the coins", "three rounds"): what a
    single win cannot show. A number on a noun, a word before its determiner ("all the"), or a determiner that takes all
    of a kind."""
    if doc is None:
        return False
    return any(t.dep_ in ("nummod", "predet") or (t.dep_ == "det" and t.lemma_.lower() in _ALL_OF_A_KIND) for t in doc)


def _by_relation(step: Any, regions: Sequence[Mapping[str, Any]]) -> Reached:
    from core.perception.relations_between_things import measured

    if step is None or not step.thing or not regions:
        return Reached(None)
    # The thing with each phrase under the step, and the thing alone, where the parse hung the phrase on it ("the
    # lander on the pad"): each read for a relation by its own preposition, and the first that can be measured tells.
    for said in [*(f"{step.thing} {phrase}" for phrase in step.phrases), step.thing]:
        holds = measured(said, regions)
        if holds is not None:
            return Reached(holds, RELATION, said)
    return Reached(None)


def _by_count(end: str, step: Any, doc: Any, counters: Mapping[str, Any]) -> Reached:
    from core.agency.what_she_plays_for import target_in

    target = target_in(end)
    if target is None or not counters:
        return Reached(None)
    named = _words(getattr(step, "thing", "") or "") | ({step.verb} if getattr(step, "verb", "") else set())
    for name, value in counters.items():
        if _words(name) & named:
            try:
                count = float(value)
            except (TypeError, ValueError):
                continue
            return Reached(count >= target, COUNT, f"{name} {count:g} of {target:g}")
    return Reached(None)


def _by_declaration(parts: Sequence[str], doc: Any) -> Reached:
    from core.language.how_a_game_ended import how_it_ended_in

    if not parts:
        return Reached(None)
    ended = how_it_ended_in([str(p) for p in parts if str(p).strip()])
    if ended == "lost":
        return Reached(False, DECLARED, " / ".join(parts)[:160])
    if ended == "won" and not _asks_for_more_than_one(doc):
        return Reached(True, DECLARED, " / ".join(parts)[:160])
    return Reached(None)


def _by_the_act_done(step: Any, doc: Any, parts: Sequence[str]) -> Reached:
    """The end's own verb said, done, of the end's own thing: a past participle or past of the same verb whose clause
    names the thing. Said with "not", it is not done."""
    from core.language.english_grammar import parse

    if step is None or not parts:
        return Reached(None)
    verbs = {step.verb} if step.verb else set()
    thing = _words(getattr(step, "thing", "") or "")
    if not verbs or not thing:
        return Reached(None)
    for part in parts:
        said = parse(" ".join(str(part).split()))
        if said is None:
            continue
        for token in said:
            if token.lemma_.lower() not in verbs or token.tag_ not in ("VBN", "VBD"):
                continue
            clause = _words(" ".join(t.text for t in token.sent)) - _words(token.text)
            if not clause & thing:
                continue
            negated = any(c.dep_ == "neg" for c in token.children) or any(
                c.dep_ == "neg" for c in token.head.children if token.head.i != token.i)
            return Reached(not negated, DONE, str(part)[:160])
    return Reached(None)


def whether_reached(end: str, *, parts: Sequence[str] = (), regions: Sequence[Mapping[str, Any]] = (),
                    counters: Mapping[str, Any] | None = None) -> Reached:
    """Whether ``end`` is reached on a screen she reads as ``parts`` (its pieces of writing), ``regions`` (what she
    found, with boxes) and ``counters`` (what it counts). A round declared lost is not the end reached; otherwise the
    first kind of evidence that can tell, tells. None where none can."""
    step, doc = _of_the_end(end)
    declared = _by_declaration(parts, doc)
    if declared.reached is False:
        return declared
    for reached in (_by_relation(step, regions), _by_count(end, step, doc, counters or {}), declared,
                    _by_the_act_done(step, doc, parts)):
        if reached.reached is not None:
            return reached
    return Reached(None)
