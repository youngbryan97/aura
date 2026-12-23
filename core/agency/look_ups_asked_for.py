"""What a request in words tells her to look up, one look-up at a time, and what of it may be sent out to do it.

A person who says "look up who painted Guernica and tell me when he died" has asked for a search, and for a second one that
cannot be put until the first has come to a name. Their own act names what is looked for, so that much may go to a search
engine. Nothing else they said does: not what is said of them or of her, not somebody's words in quotation marks, not an
address, and nothing at all where another act is asked beside it that looking up does not do, or where they said not to.

A thing named after the act, "look up the Humber Bridge", is read and searched for by the chat's own binder
(core/cognition/inquiry_sources.py). This reads what that leaves: a question after the act, "look up who painted it", what
somebody is told to google, and a request with more than one thing to find out. Until 11 December 2026 the whole of such a
message was searched for as it stood. From then on only a question standing by itself could leave the chat, and for eight days
these went nowhere.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["LookUp", "look_each_up", "look_ups_asked_for"]

logger = logging.getLogger("Aura.LookUpsAskedFor")

@dataclass(frozen=True, slots=True)
class LookUp:
    """What to look up. Where it waits for a name, {} stands in it for whoever the pages of look-up ``after`` say ``who`` is."""

    query: str
    after: int | None = None
    who: str = ""
    waits: tuple[int, ...] = ()


def _public_web_query_field(registration: Any) -> str | None:
    """Identify an input whose declared source is the public web."""
    from core.cognition.invoking_herself import form_of
    from core.cognition.what_each_input_is import _argument_metadata
    from core.runtime.argument_types import InquiryContent

    for name, info in dict(getattr(form_of(registration), "model_fields", None) or {}).items():
        if any(isinstance(rule, InquiryContent)
               and (rule.source_identity or rule.qualified_source_identity) == "public_web"
               for rule in _argument_metadata(info)):
            return name
    return None


def _in_steps(said: str, catalog: Mapping[str, Any]) -> tuple[LookUp, ...]:
    """The look-ups that together do all of ``said``. None of them where a part of it is anything else, or is still open."""
    from core.agency.steps_worked_out import steps_worked_out
    from core.agency.task_result_bindings import WHO_IT_WAS

    takes_it_in = {name: field for name, one in catalog.items() if (field := _public_web_query_field(one)) is not None}
    plan = steps_worked_out(said, catalog, local=takes_it_in)
    if plan is None or plan.still_open:
        return ()
    found: list[LookUp] = []
    for index, step in enumerate(plan.steps):
        field = takes_it_in.get(step.tool)
        if step.inquiry_source or field is None or (step.arguments.keys() | step.takes.keys()) - {field}:
            return ()
        if any(before < 0 or before >= index for before in step.after):
            return ()
        if field not in step.takes:
            found.append(LookUp(str(step.arguments.get(field) or ""), waits=step.after))
            continue
        giver, given = step.takes[field]
        if (giver < 0 or giver >= index or not given.startswith(WHO_IT_WAS)
                or "{}" not in step.put_in.get(field, "")):
            return ()
        waits = tuple(before for before in step.after if before != giver)
        found.append(LookUp(step.put_in[field], giver, given.removeprefix(WHO_IT_WAS), waits))
    return tuple(found)


def _is_an_order(word: Any) -> bool:
    """Whether a verb is bare with nobody to do it, whatever her grammar hangs it from: "post", in "look up the Forth Bridge,
    then post it on Reddit". One that goes on from another is as that one is: "how to cook and eat it"."""
    while word.dep_ == "conj" and word.head.pos_ in ("VERB", "AUX"):
        word = word.head
    return word.pos_ == "VERB" and word.tag_ == "VB" and not any(
        one.dep_ in ("nsubj", "nsubjpass", "aux", "auxpass") for one in word.children)


def _goes_on_to_an_order(named: Sequence[Any]) -> bool:
    """Whether what follows a comma, a sign or an "and" in ``named`` is something to do, though her grammar took it for a name:
    "the Tay Bridge, tag Sam". Those words are read again as what she is asked, as a request that opens so is
    (core/cognition/what_each_input_is.py, _read_as_asked)."""
    from core.cognition.what_each_input_is import _ASKED_AS
    from core.language.english_grammar import UNIVERSAL, parse

    for mark, after in zip(named, named[1:], strict=False):
        if mark.pos_ not in ("PUNCT", "SYM", "CCONJ") or not mark.whitespace_ or after.pos_ in ("VERB", "AUX"):
            continue
        tail = f"{_ASKED_AS}{after.doc[after.i:named[-1].i + 1].text}"
        for grammar in (None, UNIVERSAL):
            read = parse(tail, grammar)
            does = next((word for word in read if word.idx == len(_ASKED_AS)), None) if read is not None else None
            if (does is not None and does.pos_ == "VERB"
                    and any(one.dep_ in ("dobj", "obj", "dative") for one in does.children)):
                return True
    return False


def look_ups_asked_for(said: str) -> tuple[LookUp, ...]:
    """What ``said`` tells her to look up that may be sent out, in order; nothing where it tells her to look up nothing, or where
    any of what it would take may not be. Not on her event loop."""
    from core.cognition.invoking_herself import skills_ready_to_be_asked_for
    from core.cognition.what_each_input_is import _ASKED_AS, _read_as_asked
    from core.conversation.what_the_world_says import (
        inferred_public_query,
        is_about_neither_of_them,
        links_in,
        says_whose_it_is,
    )
    from core.language.english_grammar import parse
    from core.language.questions_in_full import joined_questions, points_back
    from core.language.search_request import read_search_request
    from core.language.typography import quotation_spans
    from core.language.what_she_is_asked_to_do import denied_predicates, requested_predicates

    asked = read_search_request(said, grammar_only=True)
    if not asked.asked or not asked.query or asked.local_place or quotation_spans(said) or links_in(said):
        return ()
    read, ahead = _read_as_asked(said)
    put = f"{_ASKED_AS}{said[:1].lower()}{said[1:]}"
    if not ahead and read is not None and not requested_predicates(read):
        # It opens with an act, whatever her grammar makes of the word: "Google what year it came out" reads as a name.
        again = parse(put)
        if again is not None and requested_predicates(again):
            read, ahead = again, len(_ASKED_AS)
    if read is None or denied_predicates(read):
        return ()
    if not asked.named_by_the_act:
        # "Who painted it? Look it up." The act points at the rest of what they said, which goes as a question or not at all.
        query = inferred_public_query(asked.query)
        return (LookUp(query),) if query else ()
    acts = requested_predicates(read)
    if len(acts) > 1 or joined_questions(said):
        found = _in_steps(put if ahead else said, skills_ready_to_be_asked_for())
        if found:
            return found if all(one.query and is_about_neither_of_them(one.query) for one in found) else ()
    # What is sent whole is what one act names, read where it stands: by itself, "mine" is somewhere to dig.
    begins = said.find(asked.query)
    named = [word for word in read if begins <= word.idx - ahead < begins + len(asked.query)] if begins >= 0 else []
    # One thing, and at most when or where it is said of. A second that hangs from the act is another matter: "then tweet it".
    of_the_act = [word for word in named if not word.is_punct and (word.head.i == word.i or word.head not in named)]
    if (len(acts) != 1 or not of_the_act or any(word.dep_ not in ("prep", "npadvmod") for word in of_the_act[1:]) or any(says_whose_it_is(word) or word.i in acts or _is_an_order(word) for word in named)
            or _goes_on_to_an_order(named) or not is_about_neither_of_them(asked.query)
            or any(not for_nothing for _at, _end, for_nothing in points_back(asked.query))):
        return ()
    return (LookUp(asked.query),)


async def look_each_up(
    look_ups: Sequence[LookUp], look: Callable[[int, str], Awaitable[Sequence[Mapping[str, Any]]]],
) -> None:
    """Do ``look_ups`` with ``look``, which is given the place of each and its words, and returns the pages it read. Those that
    wait for nobody go side by side. One whose name the pages do not settle is not put: there is nobody to ask it about."""
    from core.search.who_it_was import who_the_pages_say

    async def one(place: int) -> Sequence[Mapping[str, Any]] | None:
        this = look_ups[place]
        for prerequisite in this.waits:
            if await doing[prerequisite] is None:
                return None
        query = this.query
        if this.after is not None:
            pages = await doing[this.after]
            if not pages:
                return None
            try:
                name = await asyncio.to_thread(who_the_pages_say, this.who, {"ok": True, "results": pages})
            except ValueError as why:
                logger.info("a look-up that waits for a name was not put: %s", type(why).__name__)
                return None
            query = query.replace("{}", name)
        try:
            return await look(place, query)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("Look-up step %d could not be read (%s).", place + 1, type(exc).__name__)
            return None

    doing: list[asyncio.Task[Sequence[Mapping[str, Any]] | None]] = []
    try:
        for place in range(len(look_ups)):
            doing.append(asyncio.create_task(one(place)))
        await asyncio.gather(*doing)
    finally:
        for task in doing:
            task.cancel()
        await asyncio.gather(*doing, return_exceptions=True)
