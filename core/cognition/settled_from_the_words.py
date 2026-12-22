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

What each engine reads is its own affair (``Reader``). Nothing here knows a kind of puzzle.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Hashable, Iterator
from dataclasses import dataclass
from random import Random
from typing import Any

logger = logging.getLogger("Aura.Cognition.SettledFromTheWords")

__all__ = ["READERS", "Reader", "SettledPart", "asks_nothing_else", "seating_worked_out", "settled_parts"]

#: The longest request read, in characters: as much as her other readers of a whole request take.
LONGEST = 4096
#: How many seatings two rules are compared on. Two different rules about neighbours or distance agree on one seating taken at
#: random less than nine times in ten, and so on this many of them fewer than once in a billion.
SEATINGS_TRIED = 200
#: What a word is, where two sentences that share one speak of the same thing.
_SPEAKS_OF = frozenset({"NOUN", "PROPN", "NUM"})


@dataclass(frozen=True, slots=True)
class Reader:
    """An engine that reads a problem from words: the problem as something two readings can be compared by, what it is about,
    and the answer, or "" where it comes to none."""

    producer: str
    reads: Callable[[str], Hashable | None]
    about: Callable[[Any], Collection[str]]
    settles: Callable[[str], str]
    scope: str


@dataclass(frozen=True, slots=True)
class SettledPart:
    """One question answered: its words and where they are, the statements the answer rests on, and the answer."""

    producer: str
    asked: str
    span: tuple[int, int]
    premises: tuple[str, ...]
    answer: str
    scope: str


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
    for words, at in reversed(what_is_asked(asking)):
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


def settled_parts(request: str, readers: Collection[Reader] | None = None) -> tuple[SettledPart, ...]:
    """The questions of ``request`` her engines settle, in the order they are asked. Not on her event loop."""
    if not request.strip() or len(request) > LONGEST:
        return ()
    engines = READERS if readers is None else readers
    spans = _sentences(request)
    # Reading is cheap and grammar is not: a sentence is parsed only once some engine reads a problem with it in.
    if not any(reader.reads(request) is not None or any(reader.reads(request[start:end]) is not None for start, end in spans)
               for reader in engines):
        return ()
    asks = [_asks(request[start:end]) for start, end in spans]
    if None in asks:
        return ()
    stated = [place for place, asking in enumerate(asks) if not asking]
    found = []
    for place in (place for place, asking in enumerate(asks) if asking):
        settled = [part for reader in engines if (part := _settled(reader, request, spans, place, stated)) is not None]
        # Two engines that answer one question differently leave it open.
        if len({part.answer for part in settled}) == 1:
            found.append(settled[0])
    return tuple(found)


def asks_nothing_else(request: str, parts: Collection[SettledPart]) -> bool:
    """Whether ``parts`` answer everything ``request`` asks. A question joined to one of them is another."""
    for start, end in _sentences(request):
        stop = start + len(request[start:end].rstrip(" .!?"))
        if not any(left <= start and stop <= right for left, right in (part.span for part in parts)) and (
                _asks(request[start:end]) is not False):
            return False
    return True


def seating_worked_out(request: str) -> str:
    """What the clues of a seating or an order come to, where every clue of it was read; "" where there is none."""
    seatings = [reader for reader in READERS if reader.reads is _seating]
    return "\n\n".join(part.answer for part in settled_parts(request, seatings))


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


#: Her engines that read a problem from the words it is put in.
READERS: tuple[Reader, ...] = (
    Reader("the rule of a sequence", _sequence, lambda _problem: (), _sequence_answer,
           "The rule is the one that accounts for every example given."),
    Reader("every arrangement tried", _seating, lambda problem: [one for one in problem[0] if one.isalpha()], _seating_answer,
           "Every arrangement the clues allow was gone through."),
    Reader("the grid worked out", _grid, lambda _problem: (), _grid_answer, "This is worked from the grid as it was given."),
)
