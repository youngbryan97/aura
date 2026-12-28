"""The parts of a request her engines settle from its own words, found before a word of the reply is written.

An engine that can work a question out leaves her model nothing to work out. Until 21 December 2026 two of hers were asked
only after her model had written a whole reply. The one for sequences took 0.03 seconds and the one for seatings 0.001, and
each then put its answer in place of everything written, so "what does 9 3 1 7 become, and write me a verse about rain" came
back with no verse.

Each question of a request is put to each engine with the statements that stand beside it. Three things have to hold before a
part counts as settled:

- The engine read every statement it was given. That is measured: a statement is taken away, and an engine that would then
  have the very same problem had not read it. One that speaks of nothing the problem speaks of is about something else and is
  left in the request. Any other is a condition the engine missed, and nothing is settled.
- It read every mention of the things the problem is about, and every "not", by the same measure.
- Only the one question is answered. Another that is joined to it is left for the rest of the reply.

Which engines there are is not known here. Each is a way of thinking of hers that said, where it is registered
(core/cognition/her_ways_of_thinking.py), that it can read a problem from words, so one she turns to in the middle of a task and
one that settles a question in conversation are the same one, and what came of it is kept in one record. Nothing here knows a
kind of puzzle.
"""
from __future__ import annotations

import functools
import logging
import re
import time
from collections.abc import Callable, Collection, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from random import Random
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from core.cognition.how_many_of_a_kind import Tallied

logger = logging.getLogger("Aura.Cognition.SettledFromTheWords")

__all__ = ["BY_DEFINITION", "CHANGED_HANDS", "COUNTED", "FILLING_IN", "PUT_TOGETHER", "RULE_OF_EXAMPLES", "SEATED", "ReadsWords", "Reader", "SettledPart",
           "asks_nothing_else", "seating_worked_out", "settled_parts"]

#: The longest request put to an engine whose reading is measured, in characters: as much as her other readers of a whole request
#: take. Each statement is taken away in turn, so what that costs grows as the square of the length.
LONGEST = 4096
#: The longest put to one that reads through her grammar once: as much as her workers take of an observed problem.
LONGEST_READ_ONCE = 60_000
#: How many seatings two rules are compared on. Two different rules about neighbours or distance agree on one seating taken at
#: random less than nine times in ten, and so on this many of them fewer than once in a billion.
SEATINGS_TRIED = 200
#: What a word is, where two sentences that share one speak of the same thing.
_SPEAKS_OF = frozenset({"NOUN", "PROPN", "NUM"})


@dataclass(frozen=True, slots=True)
class SettledPart:
    """One question answered: by which way of hers, its words and where they are, the statements the answer rests on, the
    answer, and how long it took.

    Where ``lacks`` names words nothing of hers knew the meaning of, ``answer`` is as far as it came without them, and ``told`` gives
    the part again from what they mean. ``beside`` are some that stood with them. ``on_trust`` says an answer rests on a meaning that was told and not checked.
    ``sets_out`` are sentences that were read and only lead up to what is asked: nothing rests on them, and nothing in them is asked.
    ``short`` is the answer in as few words as the question takes, where ``answer`` is a sentence: "no", "6"."""

    producer: str
    asked: str
    span: tuple[int, int]
    premises: tuple[str, ...]
    answer: str
    scope: str
    took_s: float = 0.0
    lacks: tuple[str, ...] = ()
    beside: tuple[str, ...] = ()
    told: Callable[[Mapping[str, str]], SettledPart] | None = None
    on_trust: bool = False
    sets_out: tuple[str, ...] = ()
    short: str = ""


class ReadsWords(Protocol):
    """A way of hers that reads problems from words. ``producer`` is the name it is registered by."""

    @property
    def producer(self) -> str: ...

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        """The questions of ``request`` it settles, where it read all that bears on them."""
        ...


@dataclass(frozen=True, slots=True)
class Reader:
    """An engine that reads a problem from words and does not say what it left unread: the problem as something two readings can
    be compared by, what it is about, and the answer, or "" where it comes to none. What it read is measured here."""

    producer: str
    reads: Callable[[str], Hashable | None]
    about: Callable[[Any], Collection[str]]
    settles: Callable[[str], str]
    scope: str

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        if len(request) > LONGEST:
            return ()
        spans = _sentences(request)
        # Reading is cheap and grammar is not: a sentence is parsed only once a problem is read with it in.
        if self.reads(request) is None and all(self.reads(request[start:end]) is None for start, end in spans):
            return ()
        asks = [_asks(request[start:end]) for start, end in spans]
        if None in asks:
            return ()
        stated = [place for place, asking in enumerate(asks) if not asking]
        found = (_settled(self, request, spans, place, stated) for place, asking in enumerate(asks) if asking)
        return tuple(part for part in found if part is not None)


@dataclass(frozen=True, slots=True)
class _PutTogether:
    """Statements about people or things and what follows from them. Its reader takes a sentence whole or leaves it, and says
    which it left (core/cognition/what_follows_from_it.py)."""

    producer: str

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        from core.cognition.what_follows_from_it import what_is_said
        from core.reasoning.what_is_said import NOT_SETTLED, what_follows

        said = what_is_said(request) if len(request) <= LONGEST_READ_ONCE else None
        if said is None:
            return ()
        problem = said.problem(request)
        premises = tuple(one.rstrip(" .!?") for one in said.premises)
        found = []
        for question, asked, came_to in zip(said.asked, problem["asked"], what_follows(problem), strict=True):
            if came_to is None:
                continue
            # The question is taken out of what is left to answer, so each answer says what it is the answer to.
            answer = " ".join(part.answered(one) for part, one in zip(question.parts, came_to, strict=True))
            scope = ("Everything that was said was put together, and nothing else is possible." if NOT_SETTLED not in came_to else
                     "Everything that was said was put together. Where it is not settled, both ways fit all of it.")
            start = question.span[0]
            short = ", ".join("unknown" if one == NOT_SETTLED else one for one in came_to)
            found.append(SettledPart(self.producer, asked["words"], (start, start + len(asked["words"])), premises, answer, scope, short=short))
        return tuple(found)


@dataclass(frozen=True, slots=True)
class _Argued:
    """What everybody, somebody or nobody is said to be, and what follows from it (core/cognition/what_plain_statements_come_to.py).
    What statements about named people settle is left to ``PUT_TOGETHER``."""

    producer: str

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        from core.cognition.what_plain_statements_come_to import what_is_put, worked_out

        said = what_is_put(request) if len(request) <= LONGEST_READ_ONCE else None
        if said is None or PUT_TOGETHER.parts(request):
            return ()
        try:
            problem = said.problem(request)
            came_to = worked_out(problem)
        except TimeoutError as why:
            logger.info("what follows from the statements of a request was not found out: %s", why)
            return ()
        premises = tuple(one.rstrip(" .!?") for one in said.premises)
        return tuple(
            SettledPart(self.producer, asked["words"], (put.span[0], put.span[0] + len(asked["words"])), premises, put.answers[one],
                        "Every way the statements can hold together was gone through.", sets_out=tuple(said.sets_out))
            for put, asked, one in zip(said.asked, problem["asked"], came_to, strict=True) if one is not None
        )


class ReadThrough(Protocol):
    """A request read to its last word. ``answers`` are each question's place and what it comes to."""

    @property
    def answers(self) -> Sequence[tuple[tuple[int, int], str]]: ...

    @property
    def how(self) -> str: ...


@dataclass(frozen=True, slots=True)
class _Whole:
    """A way that reads the whole of a request or none of it. A question it answers is the sentence that asks it, with whatever is written
    into that sentence, a table or a list, and every other sentence is what it was answered from."""

    producer: str
    read: Callable[[str], ReadThrough | None]

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        from core.runtime.structured_input import literal_sentence_segments

        found = self.read(request) if len(request) <= LONGEST_READ_ONCE else None
        if found is None:
            return ()
        written, at = [], 0
        for sentence in literal_sentence_segments(request):
            at = request.index(sentence, at) + len(sentence)
            written.append((at - len(sentence), sentence.rstrip(" .!?")))
        asked = {max(place for place, (start, _) in enumerate(written) if start < span[1]): answer for span, answer in found.answers if answer}
        given = tuple(words for place, (_, words) in enumerate(written) if place not in asked)
        # Two questions in one sentence would have one answer between them.
        return tuple(SettledPart(self.producer, words, (start, start + len(words)), given, asked[place], found.how)
                     for place, (start, words) in enumerate(written) if place in asked) if len(asked) == len(found.answers) else ()


def _the_way_gone(request: str) -> ReadThrough | None:
    from core.cognition.where_the_steps_lead import asked_of_a_walk

    return asked_of_a_walk(request)


def _what_is_there(request: str) -> ReadThrough | None:
    from core.cognition.what_is_there import asked_of_what_is_there

    return asked_of_what_is_there(request)


def _in_marks(request: str) -> ReadThrough | None:
    from core.cognition.what_marks_come_to import asked_of_brackets, asked_of_truth_values
    from core.cognition.which_one_is_true import asked_which_is_true

    return asked_of_truth_values(request) or asked_of_brackets(request) or asked_which_is_true(request)


def _on_the_calendar(request: str) -> ReadThrough | None:
    from core.cognition.which_day_it_comes_to import asked_of_days
    from core.cognition.worked_out_in_time import asked_in_time

    return asked_of_days(request) or asked_in_time(request)


def _of_free_time(request: str) -> ReadThrough | None:
    from core.cognition.when_they_can_all_meet import asked_availability

    return asked_availability(request)


def _of_places_and_times(request: str) -> ReadThrough | None:
    from core.cognition.where_and_when import asked_of_places_and_times

    return asked_of_places_and_times(request)


def _of_a_damaged_table(request: str) -> ReadThrough | None:
    from core.cognition.a_damaged_table import asked_of_a_damaged_table
    from core.cognition.a_table_and_its_mistakes import asked_of_a_table_told_wrongly

    return asked_of_a_damaged_table(request) or asked_of_a_table_told_wrongly(request)


def _of_the_longest_meeting(request: str) -> ReadThrough | None:
    from core.cognition.the_longest_they_can_meet import asked_for_the_longest

    return asked_for_the_longest(request)


def _of_a_collection(request: str) -> ReadThrough | None:
    from core.cognition.what_became_of_a_collection import what_became_of_them

    return what_became_of_them(request)


def _of_rules(request: str) -> ReadThrough | None:
    from core.cognition.rules_that_give_way import asked_of_rules_that_give_way

    return asked_of_rules_that_give_way(request)


def _of_a_map(request: str) -> ReadThrough | None:
    from core.cognition.what_was_met_there import asked_what_is_there

    return asked_what_is_there(request)


def _of_a_working(request: str) -> ReadThrough | None:
    from core.cognition.a_working_gone_over import asked_for_the_mistake

    return asked_for_the_mistake(request)


def _of_a_drawing(request: str) -> ReadThrough | None:
    from core.cognition.what_shape_is_drawn import asked_what_shape
    from core.cognition.which_shapes_are_there import asked_which_shapes

    return asked_what_shape(request) or asked_which_shapes(request)


def _of_a_route(request: str) -> ReadThrough | None:
    from core.cognition.stated_routes import asked_for_route

    return asked_for_route(request)


def _of_constrained_strings(request: str) -> ReadThrough | None:
    from core.cognition.stated_strings import asked_about_strings

    return asked_about_strings(request)


def _of_examples_of_a_relation(request: str) -> ReadThrough | None:
    from core.cognition.stated_labels import asked_about_labels

    reading = asked_about_labels(request)
    return reading if reading and reading.resolved else None


def _of_related_quantities(request: str) -> ReadThrough | None:
    from core.cognition.stated_coordinates import asked_about_coordinates
    from core.cognition.stated_polynomials import asked_about_polynomials
    from core.cognition.stated_quantities import asked_about_quantities

    return asked_about_coordinates(request) or asked_about_quantities(request) or asked_about_polynomials(request)


def _of_what_got_where(request: str) -> ReadThrough | None:
    from core.cognition.where_things_have_got_to import where_things_have_got_to

    return where_things_have_got_to(request) if len(request) <= LONGEST_READ_ONCE else None


def _of_kin(request: str) -> ReadThrough | None:
    from core.cognition.who_is_whose_kin import asked_who_is_kin

    return asked_who_is_kin(request)


def _of_event_order(request: str) -> ReadThrough | None:
    from core.cognition.events_in_time import asked_what_came_first
    from core.cognition.in_a_line import asked_of_a_line
    from core.cognition.stated_event_order import asked_of_event_order

    return asked_of_event_order(request) or asked_of_a_line(request) or asked_what_came_first(request)


def _of_a_draw(request: str) -> ReadThrough | None:
    from core.cognition.drawn_at_random import asked_of_a_draw
    from core.cognition.stated_samples import asked_about_sample

    return asked_about_sample(request) or asked_of_a_draw(request)


def _of_words(request: str) -> ReadThrough | None:
    from core.cognition.what_is_asked_of_words import asked_of_words
    from core.cognition.words_in_their_order import asked_which_order

    return asked_of_words(request) or asked_which_order(request)


def _of_amounts(request: str) -> ReadThrough | None:
    from core.cognition.amounts_in_a_story import asked_of_amounts
    from core.cognition.measured_equations import asked_in_units

    return asked_in_units(request) or asked_of_amounts(request)


def _told_in_a_table(request: str) -> ReadThrough | None:
    from core.cognition.what_a_table_says import asked_of_a_table

    return asked_of_a_table(request)


def _sentences(request: str) -> list[tuple[int, int]]:
    from core.runtime.structured_input import literal_sentence_segments

    spans, at = [], 0
    for sentence in literal_sentence_segments(request):
        start = request.index(sentence, at)
        at = start + len(sentence)
        spans.append((start, at))
    return spans


def _asks(sentence: str) -> bool | None:
    """Whether ``sentence`` asks for anything; None where it cannot be read."""
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )

    questions, acts = the_questions_put_to_her(sentence), the_acts_asked_of_her(sentence)
    return None if questions is None or acts is None else bool(questions or acts)


def _words_of(text: str) -> frozenset[str] | None:
    from core.language.english_grammar import parse

    read = parse(text)
    return None if read is None else frozenset(word.lemma_.casefold() for word in read if word.pos_ in _SPEAKS_OF)


def _mentions(text: str, about: Collection[str]) -> Iterator[tuple[int, int]]:
    """Where ``text`` names what the problem is about, and where it denies something."""
    from core.language.english_grammar import parse

    names = {one.casefold() for one in about}
    for word in parse(text) or ():
        if word.lower_ in names or word.dep_ == "neg":
            yield word.idx, word.idx + len(word.text)


def _the_question_alone(reader: Reader, before: str, asking: str, problem: Hashable) -> str:
    """``asking`` without any other request joined after the one ``reader`` read."""
    from core.cognition.working_out_how import what_is_asked

    kept = asking
    for _, at in reversed(what_is_asked(asking)):
        if at and reader.reads(f"{before} {asking[:at]}".strip()) == problem:
            kept = asking[:at]
        else:
            break
    if kept == asking:
        return asking
    from core.language.english_grammar import parse

    # What joined the two ("..., and also") belongs to the other one.
    joined = list(parse(kept) or ())
    while joined and (joined[-1].is_punct or joined[-1].is_space or joined[-1].pos_ in ("CCONJ", "ADV", "AUX", "PRON")):
        joined.pop()
    return kept[:joined[-1].idx + len(joined[-1].text)] if joined else asking


def _read_all_of_it(reader: Reader, used: list[str], asking: str, problem: Hashable) -> bool:
    """Whether every mention of what the problem is about, and every denial, is part of the problem as read."""
    about = reader.about(problem)
    texts = [*used, asking]
    for place, text in enumerate(texts):
        folded = text.casefold()
        if about and all(one.casefold() in folded for one in about):
            # A sentence that names all of them says what there is.
            continue
        for start, end in _mentions(text, about):
            without = [*texts[:place], text[:start] + text[end:], *texts[place + 1:]]
            if reader.reads(" ".join(without)) == problem:
                return False
    return True


def _settled(reader: Reader, request: str, spans: list[tuple[int, int]], at: int, stated: list[int]) -> SettledPart | None:
    asking = request[slice(*spans[at])]
    given = {place: request[slice(*spans[place])] for place in stated}

    def told(places: Collection[int]) -> str:
        return " ".join(request[slice(*spans[place])] for place in sorted({*places, at}))

    problem = reader.reads(told(given))
    if problem is None:
        return None
    unread = [place for place in given if reader.reads(told(given.keys() - {place})) == problem]
    used = [place for place in given if place not in unread]
    if unread:
        speaks_of = _words_of(told(used))
        if speaks_of is None or reader.reads(told(used)) != problem:
            return None
        for place in unread:
            words = _words_of(given[place])
            if words is None or words & speaks_of:
                logger.info("%s left a statement of the request unread; nothing is settled by it", reader.producer)
                return None
    before = " ".join(given[place] for place in used)
    question = _the_question_alone(reader, before, asking, problem)
    if not _read_all_of_it(reader, [given[place] for place in used], question, problem):
        logger.info("%s passed over something the request says of its problem; nothing is settled by it", reader.producer)
        return None
    answer = reader.settles(f"{before} {question}".strip())
    if not answer:
        return None
    start = spans[at][0]
    asked = question.rstrip(" .!?")
    return SettledPart(reader.producer, asked, (start, start + len(asked)),
                       tuple(given[place].rstrip(" .!?") for place in used), answer, reader.scope)


def settled_parts(request: str, readers: Collection[ReadsWords] | None = None, *, unfinished: bool = False) -> tuple[SettledPart, ...]:
    """The questions of ``request`` that ways of hers settle, in the order they are asked; with ``unfinished``, those too that lack only
    what a word means. Not on her event loop.

    A request nothing of hers reads is read again without the sentences that say only how its answer is to be given. It is read as it
    stands first, for a way that knows such a sentence may need it."""
    from core.language.how_an_answer_is_to_be_given import without_how_it_is_given

    if not request.strip():
        return ()
    found = _settled_as_it_stands(request, readers, unfinished=unfinished)
    if not found and (plain := without_how_it_is_given(request)) != request and plain.strip():
        found = _settled_as_it_stands(plain, readers, unfinished=unfinished)
    return found


def _settled_as_it_stands(request: str, readers: Collection[ReadsWords] | None, *, unfinished: bool) -> tuple[SettledPart, ...]:
    if readers is None:
        from core.cognition.her_ways_of_thinking import ways_that_read_words

        readers = ways_that_read_words()
    found: list[SettledPart] = []
    for reader in readers:
        began = time.monotonic()
        parts = reader.parts(request)
        took = (time.monotonic() - began) / max(1, len(parts))
        found.extend(replace(part, took_s=took) for part in parts if unfinished or not part.lacks)
    kept: list[SettledPart] = []
    for part in sorted(found, key=lambda one: one.span):
        same = [one for one in found if one.span[0] < part.span[1] and part.span[0] < one.span[1]]
        # Two engines that answer one question differently leave it open.
        if len({one.answer for one in same}) == 1 and all(one.span[1] <= part.span[0] for one in kept):
            kept.append(part)
    return tuple(kept)


_A_LABEL = re.compile(r"\W*[^\W\d_]+\s*:\W*")


class _Placed(Protocol):
    @property
    def span(self) -> tuple[int, int]: ...


def asks_nothing_else(request: str, parts: Collection[_Placed], *, but_how_it_is_given: bool = False) -> bool:
    """Whether ``parts`` answer everything ``request`` asks. A question joined to one of them is another, and "let f(x) = 2x" is
    none where a part was worked out from it. Where nothing was worked out, nothing it asks is answered. ``but_how_it_is_given``
    passes over what says only how the answer is to be given, for a caller that gives it so."""
    from core.language.how_an_answer_is_to_be_given import how_it_is_to_be_given

    if not parts:
        return False
    read = [part.span for part in parts]
    if but_how_it_is_given:
        read += [way.span for way in how_it_is_to_be_given(request)]
    for given in {given for part in parts for given in (*getattr(part, "premises", ()), *getattr(part, "sets_out", ()))}:
        at = request.find(given)
        while given and at >= 0:
            read.append((at, at + len(given)))
            at = request.find(given, at + 1)
    for start, end in _sentences(request):
        # A line of a quotation and the question after it can come as one sentence, and are read by two.
        left = "".join(one for at, one in enumerate(request[start:end], start) if not any(first <= at < last for first, last in read))
        if any(map(str.isalnum, left)) and not _announces(left) and _asks(request[start:end]) is not False:
            return False
    return True


def _announces(left: str) -> bool:
    """Whether what is left of a sentence only leads into what was read: "Question:", or "Consider the following rules:"."""
    from core.language.english_grammar import parse
    from core.language.what_a_word_names import an_act_of

    if _A_LABEL.fullmatch(left) is not None:
        return True
    said = left.strip(" \t\n.")
    if not said.endswith(":") or "\n" in said or (document := parse(said)) is None:
        return False
    acts = [word for word in document if word.pos_ == "VERB" and word.dep_ not in ("amod", "acl", "relcl", "pobj")]
    return bool(acts) and all(an_act_of(act.lemma_.lower(), most=0, consider=0, think=0, suppose=0, assume=0, imagine=0) for act in acts)


def seating_worked_out(request: str) -> str:
    """What the clues of a seating or an order come to, where every clue of it was read; "" where there is none."""
    return "\n\n".join(part.answer for part in settled_parts(request, [SEATED]))


def _sequence(text: str) -> Hashable | None:
    from core.cognition.sequence_induction import read_sequence_question

    question = read_sequence_question(text)
    return None if question is None else repr(question)


def _sequence_answer(text: str) -> str:
    from core.cognition.sequence_induction import worked_out_sequence

    return worked_out_sequence(text)


def _seating(text: str) -> Hashable | None:
    from core.reasoning.positional_constraints import parse_positional_problem

    problem = parse_positional_problem(text)
    if problem is None:
        return None
    who = sorted(problem.entities)
    # A rule is known by what it allows and not by how it was put, so it is tried on the same seatings each time.
    shuffled = Random(0)
    tried = [dict(zip(who, shuffled.sample(range(problem.seats), len(who)), strict=True)) for _ in range(SEATINGS_TRIED)]
    return (
        tuple(who), problem.seats, problem.cyclic,
        tuple(sorted(tuple(rule.test(seated, problem.seats) for seated in tried) for rule in problem.constraints)),
        tuple((question.subject, question.kind, tuple(question.read(seated, problem.seats) for seated in tried))
              for question in problem.questions),
    )


def _seating_answer(text: str) -> str:
    from core.reasoning.positional_constraints import (
        answer_positional_problem,
        describe_positional_answer,
    )

    return describe_positional_answer(answer_positional_problem(text))


def _grid(text: str) -> Hashable | None:
    from core.reasoning.grid_puzzles import parse_grid_puzzle

    return parse_grid_puzzle(text)


def _grid_answer(text: str) -> str:
    from core.brain.observable_registry import GRID_PUZZLE_BUDGET_S
    from core.reasoning.grid_puzzles import (
        describe_grid_answer,
        parse_grid_puzzle,
        solve_grid_puzzle,
    )

    puzzle = parse_grid_puzzle(text)
    if puzzle is None:
        return ""
    settled = solve_grid_puzzle(puzzle, budget_s=GRID_PUZZLE_BUDGET_S)
    return describe_grid_answer(puzzle, settled) if settled.proven or len(settled.solutions) > 1 else ""


@dataclass(frozen=True, slots=True)
class _ByDefinition:
    """Operations, functions and names a text defines, and the value it asks for by them (core/cognition/what_is_defined.py)."""

    producer: str

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        from core.cognition.what_is_defined import what_is_defined, worked_out
        from core.reasoning.defined_operations import UnreadError

        said = what_is_defined(request) if len(request) <= LONGEST_READ_ONCE else None
        if said is None:
            return ()
        try:
            values = worked_out(said.problem())
        except UnreadError as why:
            logger.info("the definitions of a request do not settle what it asks: %s", type(why).__name__)
            return ()
        premises = tuple(one.rstrip(" .!?") for one in said.premises)
        return tuple(
            SettledPart(self.producer, request[start:stop].rstrip(" .!?"), (start, start + len(request[start:stop].rstrip(" .!?"))),
                        premises, f"{written} = {value}.", "It is worked out exactly from the definitions given.", short=str(value))
            for ((start, stop), written), value in zip(said.asked, values, strict=True)
        )


@dataclass(frozen=True, slots=True)
class _ChangedHands:
    """Who has what after everything a text says happened (core/cognition/what_changes.py)."""

    producer: str

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        from core.cognition.what_changes import what_happened
        from core.reasoning.what_changes_hands import CannotBeError, who_and_what

        told = what_happened(request) if len(request) <= LONGEST_READ_ONCE else None
        if told is None:
            return ()
        try:
            came_to = who_and_what(told.problem())
        except CannotBeError as why:
            logger.info("the changes a request tells of do not fit together: %s", why)
            return ()
        premises = tuple(one.rstrip(" .!?") for one in told.premises)
        return tuple(SettledPart(self.producer, request[slice(*asked.span)], asked.span, premises, asked.answered(answer, told.offered),
                                 "Every change was followed in the order it was told.")
                     for asked, answer in zip(told.wanted, came_to, strict=True))


@dataclass(frozen=True, slots=True)
class _Counted:
    """How many of a kind somebody has, by what a text says each one has (core/cognition/how_many_of_a_kind.py)."""

    producer: str

    def parts(self, request: str) -> tuple[SettledPart, ...]:
        from core.cognition.how_many_of_a_kind import what_each_has

        told = what_each_has(request) if len(request) <= LONGEST_READ_ONCE else None
        return () if told is None else tuple(self._part(request, told, at, {}) for at in range(len(told.asked)))

    def _part(self, request: str, told: Tallied, at: int, meanings: Mapping[str, str]) -> SettledPart:
        from core.cognition.how_many_of_a_kind import come_to
        from core.cognition.how_many_of_a_kind import one_of

        asked, problem = told.asked[at], told.problem()
        came, = come_to({**problem, "asked": [problem["asked"][at]]}, meanings)
        lacks = tuple(dict.fromkeys(one_of(what) for _, what in came.left))
        others = (one_of(one["what"]) for one in told.held if one["who"] == asked.who or not asked.who)
        return SettledPart(
            self.producer, request[slice(*asked.span)], asked.span, tuple(one.rstrip(" .!?") for one in told.premises), asked.answered(came),
            "Each thing was placed by what its name means, and the count is exact." if not (lacks or came.trusted) else
            "The count is exact. What it takes a word to mean was told to it and not checked." if not lacks else
            "What has been counted is exact, and what is still to be placed is not in it.",
            lacks=lacks, beside=tuple(dict.fromkeys(one for one in others if one not in lacks))[:12] if lacks else (), told=functools.partial(self._part, request, told, at) if lacks else None, on_trust=bool(came.trusted),
            short=asked.in_short(came),
        )


RULE_OF_EXAMPLES = Reader("working out the rule behind examples", _sequence, lambda _problem: (), _sequence_answer,
                          "The rule is the one that accounts for every example given.")
SEATED = Reader("trying every seating the clues allow", _seating, lambda problem: [one for one in problem[0] if one.isalpha()],
                _seating_answer, "Every arrangement the clues allow was gone through.")
FILLING_IN = Reader("filling in a grid puzzle", _grid, lambda _problem: (), _grid_answer,
                    "This is worked from the grid as it was given.")
PUT_TOGETHER = _PutTogether("working out what follows from what is said")
BY_DEFINITION = _ByDefinition("working out what a definition gives")
CHANGED_HANDS = _ChangedHands("following what changes hands")
ARGUED = _Argued("following an argument through")
COUNTED = _Counted("counting how many of a kind")
WALKED = _Whole("following the way somebody goes", _the_way_gone)
DESCRIBED = _Whole("picking out what is described", _what_is_there)
TABLED = _Whole("reading a table", _told_in_a_table)
MARKED = _Whole("working out what is written in marks", _in_marks)
SPELLED = _Whole("taking words as they are written", _of_words)
DATED = _Whole("working out days on the calendar", _on_the_calendar)
FREED = _Whole("finding when somebody is free", _of_free_time)
DRAWN = _Whole("measuring a shape drawn in numbers", _of_a_drawing)
MAPPED = _Whole("going from point to point over a map", _of_a_map)
GONE_OVER = _Whole("going over somebody's working", _of_a_working)
CHANCED = _Whole("working out the chance of a draw", _of_a_draw)
AMOUNTS = _Whole("working out the amounts a story tells of", _of_amounts)
PUT_RIGHT = _Whole("putting a table right that was written down wrongly", _of_a_damaged_table)
HELD_LONGEST = _Whole("finding the longest time everybody has", _of_the_longest_meeting)
GATHERED = _Whole("following a collection through its changes", _of_a_collection)
PLANNED = _Whole("planning where to be and when", _of_places_and_times)
ROUTED = _Whole("finding the fastest route through listed connections", _of_a_route)
RELATED_QUANTITIES = _Whole("computing quantities from stated equalities", _of_related_quantities)
LABELLED = _Whole("inferring membership from examples of relationships", _of_examples_of_a_relation)
STRINGS = _Whole("counting constrained finite sequences", _of_constrained_strings)
EVENT_ORDER = _Whole("figuring out the order of stated events", _of_event_order)
GOT_TO = _Whole("following where things have got to", _of_what_got_where)
KIN = _Whole("working out who is whose kin", _of_kin)
RULED = _Whole("following rules that give way to one another", _of_rules)
