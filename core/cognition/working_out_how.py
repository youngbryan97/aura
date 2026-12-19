"""What to do, in what order, for something asked in any words: the abilities it calls for, worked out with no model
asked to plan.

Until 19 December 2026 a request was turned to one way of hers, whatever it asked for, and the task engine planned only
what one of its own plan builders knew the shape of. Her model had written the other plans. That was prompt engineering,
and made no plan in 205 tries (core/agency/her_goal_at_work.py).

How it works.

- The request is read into its parts by grammar: each act asked, and each clause with something said of it.
- Each part is held beside what each ability is for. Her encoder says how near they are (what_fits.py), and her reader of
  entailment says whether it follows from the request that the ability is wanted. An ability that is near everything
  counts for less: how near it stands to what her other abilities are for is taken off.
- The signs of one part and one ability make the odds that the part calls for it (``THE_SIGNS``).
- The steps are then found together: none is taken twice, they go in the order of the parts that call for them, and of all
  such plans the one whose odds are best is taken. It is found exactly, by the solver her binder places inputs with.
- A step is kept only where it is more likely than not to be called for. A request that calls for nothing of hers has no
  steps, and that is the answer.

Nothing here names an ability, a subject or a word to look for.

MEASURED 19 December 2026 on TaskBench (github.com/microsoft/JARVIS), which gives requests, abilities and the right plan
for each. The weights were settled on 600 requests over 23 abilities of one kind, and then held to 250 requests each of two
kinds it had never been settled on, 40 abilities each. "Steps" and "links" are the F1 of the steps and of what goes on from
what; GPT-3.5's are its makers' published figures, over more requests than these.

                          one way for all of it    each act to what fits    worked out here    GPT-3.5
  daily life:  steps                18.5                    61.5                 87.2            85.4
               links                 0                      18.1                 47.8            60.7
               whole plan right     14.8                    29.2                 44.8

A plan there always has a step. Here a step needs better than even odds, so she plans less and is right more often. Of the
steps she then keeps, 92% are right in daily life (steps 80.4, links 42.2, whole plans 40.0) and 85% in the other kind,
multimedia (47.2, 12.0, 23.2). On the 600 (crossed, ten folds), with every right ability taken away, something like it was
still taken 26% of the time.

Where it falls short: what goes on from what is taken to be the step before. Where what each ability takes and gives is
known, saying so helps: steps 59.8 against 58.2 and links 17.3 against 12.4 on the 600. What hers give is only now being
noted (core/skills/what_each_gives.py), so that is not used here yet.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.cognition.what_fits import EVERYDAY
from core.language.questions_in_full import hangs_as_a_question, opens_by_asking

logger = logging.getLogger("Aura.Cognition.WorkingOutHow")

__all__ = ["CALLED_FOR", "Planned", "what_is_asked", "worked_out"]

#: The odds, as a logarithm, above which a step is more likely than not to be called for.
CALLED_FOR = 0.0
#: As many abilities as are held beside one request, the nearest of them: as many as it was measured among.
AMONG = 40
#: The forms of a verb that say when.
_TENSED = frozenset({"VBD", "VBZ", "VBP"})
#: How an ability being wanted is put to her reader of entailment.
WANTED = "What is wanted is {}."
#: What a chain counts against each step, and against a second step from the same part, in the same odds.
EACH_STEP, SAME_PART = -1.0, 3.0

#: How much each sign says that a part calls for an ability. The first five are read three times over: of the ability's name
#: and what it is for together, of its name, and of what it is for. They are how near the part is, how far ahead of every
#: other ability, how near the sentence it is in is, how near the whole request is beside the nearest ability's, and how near
#: the part is beside the request's nearest part, which says whether this is the part that says it.
_NEAR = ((-0.1411, 0.1789, -0.1546, 0.2275, 2.9013),
         (0.1751, 0.1001, 0.1230, 0.1056, -0.0540),
         (-0.0118, 0.1506, 0.0956, -0.1049, 2.6465))
#: That the ability is wanted follows from the request: its odds, how far ahead of the others they are, how many are above it
#: (as a logarithm), and how far they stand out of them all.
_FOLLOWS = (0.1703, 0.0320, -0.2388, -0.0984)
#: How near the part is beside how near her other abilities are to this one: the part, how far ahead, the request, and that
#: beside the nearest ability's.
_BESIDE_THE_OTHERS = (0.1695, 0.3139, 0.0598, -0.0092)
#: That the part is an act asked; how many parts there are, as a logarithm; and where the odds start.
_ASKED, _HOW_MANY_PARTS, _START = 0.2617, 0.6119, -1.4620


@dataclass(frozen=True, slots=True)
class Planned:
    """One step: the ability it calls for, the words of the request that call for it, the steps it goes on from by their
    places, the odds that it is called for, as a logarithm, where in the request its words are, and whether the odds are
    enough by themselves."""

    way: str
    said: str
    goes_on_from: tuple[int, ...]
    odds: float
    at: int = 0
    sure: bool = True


@dataclass(frozen=True, slots=True)
class _Part:
    #: What is said, as it is held beside an ability; the words of the request it is, exactly; where they begin; whether it is
    #: an act asked of her; the sentence it is in; and whether it asks for anything, as an act or as a question.
    said: str
    written: str
    at: int
    asked: bool
    sentence: str
    asks: bool = False


def _acts_of_their_own(read: Any) -> frozenset[int]:
    """Acts asked that the grammar hung on a clause inside another: in "look up who built it and print the answer", "print"
    was joined to "built". A bare form is no second half of a tensed one, so it is asked as the outer act is."""
    from core.language.what_she_is_asked_to_do import directed_predicates

    def tensed(verb: Any) -> bool:
        # "They are handled" is tensed by its "are".
        return verb.tag_ in _TENSED or any(one.dep_ in ("aux", "auxpass") and one.tag_ in _TENSED for one in verb.children)

    asked = directed_predicates(read)
    return frozenset(word.i for word in read if word.dep_ == "conj" and word.tag_ == "VB" and tensed(word.head)
                     and any(above.i in asked for above in word.ancestors))


def _rests_on_being(word: Any) -> bool:
    """Whether a whole clause rests on "is" or the like: "what time is it" has no other verb, and nor has the question in "tell
    me what time it is"."""
    while word.dep_ == "conj" and word.pos_ == "AUX":
        word = word.head
    return word.dep_ == "ROOT" or hangs_as_a_question(word)


def _what_asks(read: Any, acts: frozenset[int]) -> set[int]:
    """The acts and questions put to her. A clause joined to a question is asked with it, and so is a question joined to an
    act: "look up who built it, and what time is it?" asks two things."""
    from core.language.what_she_is_asked_to_do import requested_predicates

    asks = set(requested_predicates(read) | acts)
    for word in read:
        if (word.dep_ == "conj" and word.pos_ in ("VERB", "AUX") and word.head.i in asks
                and (word.head.i not in acts or opens_by_asking(word.left_edge))):
            asks.add(word.i)
    return asks


def _the_question_it_hands_on(act: Any) -> tuple[Any, ...]:
    """The question an act asks to have answered for whoever asks it, where that is all the act says, and then any clause it is
    handed on through: "tell me what time it is" and "let me know what time it is" both ask what time it is."""
    def for_them(verb: Any, places: tuple[str, ...]) -> bool:
        return any(one.dep_ in places and one.pos_ == "PRON" and "1" in one.morph.get("Person") for one in verb.children)

    asks = next((one for one in act.children if hangs_as_a_question(one)), None)
    if asks is not None:
        return (asks,) if for_them(act, ("dobj", "obj", "dative")) else ()
    lets = next((one for one in act.children if one.dep_ == "ccomp" and one.tag_ == "VB" and for_them(one, ("nsubj",))), None)
    asks = None if lets is None else next((one for one in lets.children if hangs_as_a_question(one)), None)
    return () if asks is None else (asks, lets)


def _parts_of(said: str) -> list[_Part]:
    """The parts of ``said``, in order: each act asked and each clause with something said of it, or all of it where there are
    none."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import asked_clause, directed_predicates

    read = parse(said)
    if read is None:
        return []
    apart = _acts_of_their_own(read)
    asked = directed_predicates(read) | apart
    asks = _what_asks(read, asked)
    found: dict[str, _Part] = {}
    hands_on = {act: handed for act in read if act.i in asked and (handed := _the_question_it_hands_on(act))}
    within = {one.i for handed in hands_on.values() for one in handed}
    for verb in read:
        if verb.i in within:
            continue
        if not (verb.pos_ == "VERB" or verb.pos_ == "AUX" and _rests_on_being(verb)) or all(one.dep_ in ("aux", "auxpass", "punct", "nsubj", "neg") for one in verb.children):
            continue
        words = asked_clause(hands_on.get(verb, (verb,))[0])
        what = " ".join(one.text for one in words).strip()
        if what and what not in found:
            # Its own words, with what hangs off them ("look up who built it"), and not another act joined to it.
            others = {one.i for act in verb.subtree if act != verb and (act.i in apart or (act.head == verb and act.dep_ == "conj"
                                                                                           and act.pos_ in ("VERB", "AUX")))
                      for one in act.subtree}
            mine = {one.i for one in verb.subtree} - others
            first = last = verb.i
            while first - 1 in mine:
                first -= 1
            while last + 1 in mine:
                last += 1
            while last > verb.i and (read[last].is_punct or read[last].dep_ == "cc"):
                last -= 1
            while first < verb.i and (read[first].is_punct or read[first].dep_ == "cc"):
                first += 1
            found[what] = _Part(what, said[read[first].idx:read[last].idx + len(read[last].text)], verb.idx, verb.i in asked,
                                verb.sent.text.strip(), verb.i in asks)
    return sorted(found.values(), key=lambda part: part.at) or [_Part(said, said, 0, False, said)]


def what_is_asked(said: str) -> list[tuple[str, int]]:
    """Each part of ``said`` that asks for something, in its own words, and where it begins: the acts and the questions put
    to her, or whatever is said that is not part of another, where there are none."""
    parts = _parts_of(str(said or "").strip())
    found: list[tuple[str, int]] = []
    end = 0
    for part in [one for one in parts if one.asks] or parts:
        start = said.find(part.written, end)
        if start >= 0:
            found.append((part.written, start))
            end = start + len(part.written)
    return found


def _ahead(near: np.ndarray) -> np.ndarray:
    """How far ahead of every other column each is, in its row; behind the first, where it is not the first."""
    if near.shape[1] < 2:
        return np.zeros_like(near)
    top = np.sort(near, axis=1)
    return near - np.where(near >= top[:, -1:], top[:, -2:-1], top[:, -1:])


def _unit(vectors: Any) -> np.ndarray:
    held = np.asarray(vectors, dtype=np.float64)
    return held / (np.linalg.norm(held, axis=1, keepdims=True) + 1e-12)


def _vectors(texts: Sequence[str]) -> np.ndarray | None:
    from core.cognition.evidence_relevance import vectors_if_ready

    distinct = list(dict.fromkeys(texts))
    read = vectors_if_ready(distinct)
    if len(read) != len(distinct) or not np.isfinite(held := _unit(read)).all():
        return None
    place = {text: at for at, text in enumerate(distinct)}
    return held[[place[text] for text in texts]]


def _odds(said: str, parts: Sequence[_Part], purposes: Mapping[str, str]) -> tuple[list[str], np.ndarray] | None:
    """The abilities held beside the request, and the odds that each part calls for each; None where they cannot be read."""
    from core.epistemics.what_her_record_refutes import how_likely_each_follows

    names = list(purposes)
    asking = _vectors([*(part.said for part in parts), *(part.sentence for part in parts), said, *EVERYDAY])
    if asking is None or not names:
        return None
    count = len(parts)
    ours, sentences, whole, everyday = asking[:count], asking[count:2 * count], asking[2 * count:2 * count + 1], asking[2 * count + 1:]

    def beside(held: np.ndarray, purpose: np.ndarray) -> np.ndarray:
        usual = everyday @ purpose.T
        return (held @ purpose.T - usual.mean(axis=0)) / (usual.std(axis=0) + 1e-9)

    called = {name: name.replace("_", " ") for name in names}
    both = _vectors([f"{called[name]}: {purposes[name]}" for name in names])
    if both is None:
        return None
    if len(names) > AMONG:
        nearest = np.vstack([beside(ours, both), beside(whole, both)]).max(axis=0)
        among = sorted(np.argsort(-nearest, kind="stable")[:AMONG])
        names, both = [names[at] for at in among], both[among]
    by_name, by_purpose = _vectors([called[name] for name in names]), _vectors([purposes[name] for name in names])
    follows = how_likely_each_follows(said, [WANTED.format(called[name]) for name in names])
    if by_name is None or by_purpose is None or follows is None or len(follows) != len(names):
        return None

    odds = np.full((count, len(names)), _START)
    for weights, purpose in zip(_NEAR, (both, by_name, by_purpose), strict=True):
        near, all_of_it = beside(ours, purpose), np.repeat(beside(whole, purpose), count, axis=0)
        signs = (near, _ahead(near), beside(sentences, purpose), all_of_it - all_of_it.max(axis=1, keepdims=True),
                 near - near.max(axis=0))
        odds += sum(weight * sign for weight, sign in zip(weights, signs, strict=True))
    chance = np.clip(np.asarray(follows, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    wanted = np.log(chance / (1.0 - chance))
    signs = (wanted, _ahead(wanted[None])[0], np.log1p((-wanted).argsort(kind="stable").argsort(kind="stable")),
             (wanted - wanted.mean()) / (wanted.std() + 1e-9))
    odds += sum(weight * sign for weight, sign in zip(_FOLLOWS, signs, strict=True))
    if len(names) > 1:
        among_them = both @ both.T
        np.fill_diagonal(among_them, np.nan)
        usual, spread = np.nanmean(among_them, axis=0), np.nanstd(among_them, axis=0) + 1e-6
        near, all_of_it = (ours @ both.T - usual) / spread, np.repeat((whole @ both.T - usual) / spread, count, axis=0)
        signs = (near, _ahead(near), all_of_it, all_of_it - all_of_it.max(axis=1, keepdims=True))
        odds += sum(weight * sign for weight, sign in zip(_BESIDE_THE_OTHERS, signs, strict=True))
    odds += _ASKED * np.array([[part.asked] for part in parts]) + _HOW_MANY_PARTS * math.log(count)
    return names, odds


def _best_steps(odds: np.ndarray) -> list[tuple[int, int]]:
    """The (ability, part) steps whose odds are best together, no ability twice, in the order of the parts. It is an
    assignment, so it is solved exactly, by the solver that places what was said in an ability's inputs."""
    from core.cognition.what_each_input_is import placed_exactly

    worth = odds - EACH_STEP
    again = int((worth > SAME_PART).sum(axis=1).max(initial=0))
    rows = np.vstack([worth, *([worth - SAME_PART] * again)])
    steps = [(ability, row % odds.shape[0]) for row, ability in placed_exactly(rows).items()]
    return sorted(steps, key=lambda step: (step[1], -odds[step[1], step[0]]))


def worked_out(
    said: str, purposes: Mapping[str, str], *, called_for: float = CALLED_FOR, down_to: float | None = None,
) -> list[Planned] | None:
    """The steps ``said`` takes, of the abilities whose ``purposes`` are given, in order. [] where it calls for none of them,
    and None where it cannot be read now. After them, for each part that calls for none so far, come the abilities whose odds
    are at least ``down_to``, the likeliest first and none of them sure: something else has to speak for one. Not on her
    event loop: it reads her encoder and her reader of entailment."""
    words = str(said or "").strip()
    named = {str(name): str(purpose).strip() for name, purpose in purposes.items() if str(purpose).strip()}
    parts = _parts_of(words) if words and named else []
    read = _odds(words, parts, named) if parts else None
    if read is None:
        return None
    names, odds = read
    # A bar below even odds lets in steps the sum would leave out, so the odds are counted from the bar.
    best = _best_steps(odds - min(called_for, CALLED_FOR))
    kept = [(ability, part) for ability, part in best if odds[part, ability] >= called_for]
    logger.info("worked out %d step(s) from %d part(s), among %d of %d abilities", len(kept), len(parts), len(names), len(named))
    found = [Planned(names[ability], parts[part].written, (at - 1,) if at else (), round(float(odds[part, ability]), 3), parts[part].at)
             for at, (ability, part) in enumerate(kept)]
    if down_to is not None:
        without = set(range(len(parts))) - {part for _ability, part in kept}
        found += [Planned(names[ability], parts[part].written, (), round(float(odds[part, ability]), 3), parts[part].at, False)
                  for part in sorted(without) for ability in np.argsort(-odds[part], kind="stable") if odds[part, ability] >= down_to]
    return found
