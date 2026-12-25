"""What she said she would do, or set herself, in the steps it takes: what each is, what each goes on from, and how each
stands.

A promise was one part of her turned to, and where that came back done, all of it was. "I'll look up the tides and remind
you" was done once the tides had been looked up. A review of her code by ChatGPT that Bryan passed on (29 November 2026,
point 5) said that she used one way at a time.

The steps are read from the grammar of what she said (core/language/english_grammar.py), and her model has no part in
it. It wrote them until 30 November 2026, and could put in a step that nobody had spoken of. What she undertakes is a
verb that is hers and still to come ("I'll", "I'm going to", "let me"), with each verb joined to it that has no other
subject. Of something she set herself, it is what she tells herself to do. Each is a step, in the order she said them,
and goes on from the one before. Where one of them says too little to stand alone, as "find" does in "find and send the
letter", they are one step. Telling them what came of it is what she does at the end of any of them, so where that is all
the last one is, it is none of the steps (telling_what_came_of_it.py). Which part of her takes each step is decided by
her whole mind, as it is for anything she turns to.

- A step is taken once each it goes on from has been done. Where one is not done, what goes on from it is not begun.
- A step that is done is not taken again, after a restart or in another try.
- A step whose act could reach outside the Mac, or use the screen, is never taken again once that act has been begun and
  it is not known how it ended. It may have been done. Until 30 November 2026 one that was cut off was done again.
- How a step stands is kept before an act of it is begun, so none of this turns on her being closed at a good moment.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Sequence
from graphlib import CycleError, TopologicalSorter
from typing import Any

from core.understanding.requests_of_her import HERSELF, Part, Request, Step

logger = logging.getLogger("Aura.Understanding.StepsOfAPromise")

__all__ = ["BEGUN", "DONE", "MAY_BE_DONE", "OPEN", "WAITS", "as_parts", "can_be_taken", "completed_returns",
           "pick_up_from", "steps_of", "the_steps_in", "what_she_offers", "what_she_undertakes"]

#: How a step stands: not taken, with an act of it begun, waiting for Bryan's word, done, or begun and not known to have
#: ended.
OPEN, BEGUN, WAITS, DONE, MAY_BE_DONE = "open", "begun", "waits", "done", "may be done"
#: What a promise with one step is told as.
ALL_OF_IT = "what she said she would do"


def _joined_to(verb: Any) -> Iterator[Any]:
    """``verb``, and each verb joined to it that she is to do too: one with a subject of its own is hers only where that is
    her, and nothing joined to one that is not is hers."""
    yield verb
    for other in verb.children:
        subject = next((one for one in other.children if one.dep_ in ("nsubj", "nsubjpass")), None)
        if other.dep_ == "conj" and other.pos_ in ("VERB", "AUX") and (subject is None or _is_her(subject)):
            yield from _joined_to(other)


def _is_her(word: Any) -> bool:
    return word.tag_ == "PRP" and word.morph.get("Person") == ["1"] and word.morph.get("Number") == ["Sing"]


def _undertaken_in(root: Any, *, hers: bool) -> Any | None:
    """The verb a sentence of hers undertakes, by its root; None where it undertakes none. ``hers`` is that she is telling
    herself, where it is the root when that has no subject, as it has none when somebody is told to do something."""
    subject = next((one for one in root.children if one.dep_ in ("nsubj", "nsubjpass")), None)
    if hers and subject is None and root.pos_ == "VERB" and root.tag_ == "VB":
        return root
    if root.lemma_ == "let":
        inner = next((one for one in root.children if one.dep_ == "ccomp" and one.pos_ == "VERB"), None)
        return inner if inner is not None and any(one.dep_ == "nsubj" and _is_her(one) for one in inner.children) else None
    if subject is None or not _is_her(subject):
        return None
    # After who is to do it: "shall I" asks.
    if any(one.dep_ == "aux" and one.tag_ == "MD" and one.lemma_ in ("will", "shall", "'ll") and one.i > subject.i for one in root.children):
        return root
    if root.lemma_ == "go" and root.tag_ == "VBG":
        return next((one for one in root.children if one.dep_ == "xcomp" and one.pos_ == "VERB"), None)
    return None


def _offered_in(sentence: Any) -> tuple[Any, bool] | None:
    """The verb a sentence of hers offers, and whether it puts the offer to them, as "shall I" and "do you want me to" do
    and "I could" does not; None where it offers none."""
    for verb in sentence:
        # "Do you want me to open it", "want me to", "let me know if you want me to": what she is to do for them.
        if verb.dep_ not in ("ccomp", "xcomp") or verb.tag_ != "VB" or verb.head.lemma_ == "let" or verb.head.pos_ != "VERB":
            continue
        whose = next((one for one in verb.head.children if one.dep_ in ("nsubj", "nsubjpass")), None)
        agent = next((one for one in verb.children if one.dep_ == "nsubj"), None) \
            or next((one for one in verb.head.children if one.dep_ in ("dobj", "dative")), None)
        if agent is not None and _is_her(agent) and (whose is None or whose.morph.get("Person") == ["2"]):
            return verb, True
    root = sentence.root
    subject = next((one for one in root.children if one.dep_ == "nsubj"), None)
    helper = next((one for one in root.children if one.dep_ == "aux" and one.tag_ == "MD"), None)
    if subject is None or not _is_her(subject) or helper is None or helper.lemma_ in ("will", "must"):
        return None
    put = helper.i < subject.i
    if helper.lemma_ == "should" and not put:
        return None
    if helper.lemma_ in ("would", "'d") or root.lemma_ == "be":
        # "I'd be glad to open it", "I'd like to": what is offered is what comes after it, and alone it offers nothing.
        of = next((one for one in root.children if one.dep_ == "acomp"), root)
        verb = next((one for one in of.children if one.dep_ == "xcomp" and one.pos_ == "VERB"), None)
        return (verb, put) if verb is not None else None
    return (root, put) if root.pos_ == "VERB" else None


def _clause_of(verb: Any) -> tuple[str, bool]:
    """What one verb says is to be done, in its own words, and whether that can stand alone: something is said of it
    beside the verb."""
    apart = {one.i for other in verb.children if other.dep_ == "conj" for one in other.subtree}
    left_out = {one.i for one in verb.children if one.dep_ in ("nsubj", "nsubjpass", "aux", "auxpass", "cc", "punct")}
    words = [one for one in verb.subtree if one.i not in apart and one.i not in left_out]
    said = "".join(one.text_with_ws for one in words).strip(" ,;.!")
    return said[:1].upper() + said[1:], any(one.i != verb.i and not one.is_punct and one.dep_ not in ("prt", "neg") for one in words)


def what_she_undertakes(said: str, *, hers: bool = False) -> list[str]:
    """Each thing ``said`` undertakes, in its own words and in order, but for only telling them what came of the rest; one
    where they cannot stand apart, and none where it undertakes nothing or cannot be parsed. Where it is ``hers``, she is
    telling herself."""
    from core.language.english_grammar import parse
    from core.understanding.telling_what_came_of_it import only_tells_them

    parsed = parse(" ".join(str(said).split()))
    if parsed is None:
        return []
    clauses = [clause for sentence in parsed.sents if (verb := _undertaken_in(sentence.root, hers=hers)) is not None
               for clause in _clauses_from(verb)]
    return _apart(clauses, only_tells_them)


def _clauses_from(verb: Any) -> list[tuple[str, bool]]:
    """What ``verb`` and each verb joined to it say is to be done; none of it where the first is not to be."""
    if any(one.dep_ == "neg" for one in verb.children):
        return []
    return [_clause_of(one) for one in _joined_to(verb) if one is verb or not any(each.dep_ == "neg" for each in one.children)]


def _apart(clauses: list[tuple[str, bool]], only_tells: Callable[[str], bool]) -> list[str]:
    """The clauses each as a thing to do, but for a last one that only tells them; as one where they cannot stand apart."""
    while len(clauses) > 1 and only_tells(clauses[-1][0]):
        clauses.pop()
    what = [said for said, _alone in clauses]
    if not all(alone for _said, alone in clauses) or len({said.casefold() for said in what}) < len(what):
        return [" and ".join(what)] if what else []
    return what


def what_she_offers(said: str, *, put: bool = False) -> list[str]:
    """What the last offer in ``said`` is to do, in its own words and in order, as ``what_she_undertakes`` gives it; none
    where it offers nothing or cannot be parsed. An offer she puts to them comes before one she only speaks of, since it
    is what their answer is to. One she only speaks of is told by more than its grammar, which "I'd want to ask first"
    shares with it: with ``put``, only one that is put to them is given."""
    from core.language.english_grammar import parse
    from core.understanding.telling_what_came_of_it import only_tells_them

    parsed = parse(" ".join(str(said).split()))
    if parsed is None:
        return []
    found: dict[bool, list[tuple[str, bool]]] = {}
    for sentence in parsed.sents:
        offer = _offered_in(sentence)
        if offer is not None and (clauses := _clauses_from(offer[0])):
            found[offer[1]] = clauses
    return _apart(found.get(True) or ([] if put else found.get(False)) or [], only_tells_them)


def the_steps_in(said: str, *, hers: bool = False) -> list[Step]:
    """The steps in what she said, each going on from the one before, where there are several; [] where there are not."""
    undertaken = what_she_undertakes(said, hers=hers)
    return [Step(do, [at - 1] if at else []) for at, do in enumerate(undertaken)] if len(undertaken) > 1 else []


async def steps_of(request: Request) -> list[Step]:
    """The steps of what she said she would do: several where it takes several, and otherwise one, which is all of it."""
    # Begun before its steps were kept: what was turned to for it is what is left out.
    tried = [one.how.removeprefix("she turned to ") for one in request.tries if one.how.startswith("she turned to ")]
    if not tried and request.conversation == HERSELF:
        several = await asyncio.to_thread(the_steps_in, request.whole, hers=True)
        if several:
            logger.info("Request %s is taken in %d steps.", request.id, len(several))
            return several
    return [Step("", tried=tried)]


def pick_up_from(steps: Sequence[Step], *, waiting: bool) -> None:
    """Settle how each step stands where nothing is being done for it now. One that was begun and could reach further than
    her own files may have been done; any other is open. So may one whose act is no longer waiting for Bryan's word
    (``waiting``), where nothing has said what came of it."""
    for step in steps:
        if step.stands == BEGUN:
            step.stands = MAY_BE_DONE if step.reaches else OPEN
        elif step.stands == WAITS and not waiting:
            step.stands = MAY_BE_DONE


def can_be_taken(steps: Sequence[Step]) -> list[Step]:
    """Open steps whose full dependency chain is valid and settled."""
    ready, _, _ = _dependency_state(steps)
    return [step for index, step in enumerate(steps) if index in ready]


def completed_returns(steps: Sequence[Step]) -> Iterator[str]:
    """The saved results of completed steps supported by their prerequisites."""
    return (step.says for step in completed_steps(steps))


def completed_steps(steps: Sequence[Step]) -> Iterator[Step]:
    """Use the same dependency check for text and attachments."""
    _, settled, _ = _dependency_state(steps)
    return (step for index, step in enumerate(steps) if index in settled)


def _dependency_state(steps: Sequence[Step]) -> tuple[set[int], set[int], set[int]]:
    """Compute ready, settled and invalid steps without trusting saved references."""
    graph: TopologicalSorter[int] = TopologicalSorter()
    invalid = set(range(len(steps)))
    malformed: set[int] = set()
    for index, step in enumerate(steps):
        parents = step.goes_on_from
        if not isinstance(parents, list) or any(type(parent) is not int or not 0 <= parent < len(steps) for parent in parents):
            malformed.add(index)
            graph.add(index)
        else:
            graph.add(index, *parents)
    try:
        graph.prepare()
    except CycleError:
        # Still validate independent branches. Cycles and their dependents never become ready.
        pass
    ready: set[int] = set()
    settled: set[int] = set()
    while graph.is_active():
        batch = graph.get_ready()
        for index in batch:
            step = steps[index]
            if index in malformed or any(parent in invalid for parent in step.goes_on_from):
                continue
            invalid.remove(index)
            if all(parent in settled for parent in step.goes_on_from):
                if step.stands == DONE:
                    settled.add(index)
                elif step.stands == OPEN:
                    ready.add(index)
        graph.done(*batch)
    return ready, settled, invalid


def as_parts(steps: Sequence[Step], *, deferred: Step | None = None) -> list[Part]:
    """Each step as a part of the request: only what is done is met."""
    _, settled, invalid = _dependency_state(steps)
    parts = []
    for index, step in enumerate(steps):
        what = step.do or ALL_OF_IT
        if index in invalid:
            parts.append(Part(what, "unknown", "The saved step dependencies could not be validated."))
        elif step is deferred:
            parts.append(Part(what, "unknown", step.says))
        elif index in settled:
            parts.append(Part(what, "met", f"{step.way} came back done"))
        elif step.stands == DONE:
            parts.append(Part(what, "unknown", "The recorded result is missing a completed prerequisite."))
        elif step.stands == MAY_BE_DONE:
            parts.append(Part(what, "unknown", "it was begun and it is not known how it ended, so it may have been done and is "
                                               "not done again"))
        elif step.stands == WAITS:
            parts.append(Part(what, "unmet", step.says))
        elif any(before not in settled for before in step.goes_on_from):
            parts.append(Part(what, "unmet", "what it goes on from is not done"))
        else:
            parts.append(Part(what, "unmet", f"{step.tried[-1]} did not come back done" if step.tried and not step.says
                              else step.says or "it has not been begun"))
    return parts
