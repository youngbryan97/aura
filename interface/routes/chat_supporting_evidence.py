"""Bring native results into an open conversation without closing the request."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Coroutine, Iterator
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from core.conversation.computable_math import (
    complete_arithmetic_term,
    complete_arithmetic_terms,
    contains_arithmetic_notation,
)
from core.conversation.library_answers import keep_what_her_library_says
from core.conversation.supporting_evidence import (
    checked_specialist_observations,
    complete_supported_reply,
    record_supporting_computation_disposition,
    record_supporting_reply_evidence,
)
from core.runtime.errors import record_degradation
from core.runtime.executors import run_interactive_cpu
from core.runtime.the_turn_clock import time_for_supporting_read

if TYPE_CHECKING:
    from core.cognition.invoking_herself import Concern
    from core.cognition.settled_from_the_words import SettledPart
    from core.cognition.worked_apart import Worked


logger = logging.getLogger("Aura.Chat")

#: How long her engines may take over the questions they can read. A filled grid is given eight seconds of its own
#: (core/brain/observable_registry.py), and a draft takes longer than that.
SETTLED_WITHIN_S = 10.0
#: The longest her model is waited for to say what a few words mean.
WORDS_WITHIN_S = 45.0
_MARKED_MATH = re.compile(r"\\\((?P<inline>[^\r\n]*?)\\\)|\\\[(?P<display>.*?)\\\]", re.DOTALL)


@dataclass(frozen=True, slots=True)
class _FormalSubproblem:
    source: str
    notation: str
    marked: bool = False
    equation: tuple[str, str] | None = None
    consumes_input: bool = True


@dataclass(frozen=True, slots=True)
class _ArithmeticFinding:
    source: str
    result: str
    span: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class _InventorySupport:
    source: str
    finding: str
    scope: str
    digest: str
    premises: tuple[str, ...]
    refuted_remainder: tuple[str, str, str] | None
    handoff: tuple[str, str] | None


@dataclass(frozen=True, slots=True)
class _WrittenSubproblems:
    arithmetic: tuple[_ArithmeticFinding, ...] = ()
    formal: tuple[_FormalSubproblem, ...] = ()


def _marked_inputs(request: str) -> tuple[tuple[_FormalSubproblem, ...], tuple[tuple[int, int], ...]]:
    """Read explicit specialist inputs before the optional language parser."""
    from core.conversation.request_coverage import markdown_fences
    from core.language.typography import quotation_spans

    quotations = quotation_spans(request, include_unclosed=True)
    fences = markdown_fences(request)
    typed = tuple(
        _FormalSubproblem(request[fence.start:fence.end], fence.body.strip())
        for fence in fences if fence.closed and fence.info == "aura-problem"
        and not any(left <= fence.start < right for left, right in quotations)
    )
    return typed, (*quotations, *((fence.start, fence.end) for fence in fences))


def _marked_subproblems(request: str, quoted: tuple[tuple[int, int], ...]) -> _WrittenSubproblems:
    from core.reasoning.mechanisms import arithmetic_equality_terms, arithmetic_equality_values

    observations = []
    formal: list[_FormalSubproblem] = []
    for match in _MARKED_MATH.finditer(request):
        if any(match.start() < right and left < match.end() for left, right in quoted):
            continue
        notation = match.group("inline") or match.group("display") or ""
        equality = arithmetic_equality_terms(notation)
        values = arithmetic_equality_values(equality) if equality is not None else None
        if values is not None:
            left, right = values
            verdict = "holds" if left == right else "is false"
            observations.append(_ArithmeticFinding(match[0], f"The equality {notation.strip()} {verdict}. Its sides evaluate to {left} and {right}."))
        elif (term := complete_arithmetic_term(notation.strip() + " = ?")) is not None:
            expression, value = term
            observations.append(_ArithmeticFinding(match[0], f"{expression} = {value}."))
        elif notation.strip():
            formal.append(_FormalSubproblem(match[0], notation, marked=True))
    return _WrittenSubproblems(tuple(observations), tuple(formal))


def _rests_on_the_rest(clause: str, request: str) -> bool:
    """Whether ``clause`` speaks of what another sentence of ``request`` tells of, and so is not worked out by itself."""
    from core.language.what_a_question_rests_on import speaks_of_what_is_told, tells_something
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her
    from core.runtime.structured_input import literal_sentence_segments

    source = clause.strip().rstrip(" .!?")
    others = [one for one in literal_sentence_segments(request) if source not in one]
    # The letters are looked at first: reading what every sentence does takes the grammar.
    if not speaks_of_what_is_told(clause, others):
        return False
    asked = [one.strip().rstrip(" .!?") for one in the_questions_put_to_her(request, separate_clauses=True) or ()]
    return speaks_of_what_is_told(clause, [one for one in others if tells_something(one) or not any(each in one for each in asked)])


def _written_subproblems(request: str, quoted: tuple[tuple[int, int], ...]) -> _WrittenSubproblems:
    from core.brain.tool_augmented_reasoning import read_equation_request
    from core.cognition.operation_requests import operation_clauses
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her
    from core.runtime.structured_input import literal_sentence_segments

    observations = []
    formal: list[_FormalSubproblem] = []
    # Preserve source offsets while keeping literals and formal inputs out of
    # the parser's decision about which independent questions were asked.
    prose = list(request)
    for start, end in quoted:
        prose[start:end] = " " * (end - start)
    plain = "".join(prose)
    if not any(mark in plain for mark in "+-*/%×÷−^=") and not contains_arithmetic_notation(plain):
        return _WrittenSubproblems(tuple(observations), tuple(formal))
    if not quoted and (equation := read_equation_request(plain)) is not None:
        return _WrittenSubproblems(formal=(_FormalSubproblem(plain.strip().rstrip(" .!?"), plain, equation=equation),))
    questions = the_questions_put_to_her(plain, separate_clauses=True) or ()
    split = operation_clauses(plain)
    requested = split.parts if split is not None and not split.denied and len(split.parts) > 1 else ()
    retained: list[tuple[int, int]] = []
    sentences = literal_sentence_segments(plain)
    for clause in dict.fromkeys((*sentences, *requested, *questions)):
        source = clause.strip().rstrip(" .!?")
        start = plain.find(source)
        end = start + len(source)
        if (not source or start < 0 or plain.find(source, start + 1) >= 0
                or request[start:end] != source
                or any(start < right and left < end for left, right in (*quoted, *retained))
                or _rests_on_the_rest(clause, plain)):
            continue
        term = complete_arithmetic_term(clause)
        coordinated = complete_arithmetic_terms(clause) if term is None else ()
        if (equation := read_equation_request(clause)) is not None:
            formal.append(_FormalSubproblem(source, clause, equation=equation))
            retained.append((start, end))
        elif term is not None:
            expression, value = term
            observations.append(_ArithmeticFinding(source, f"{expression} = {value}.", (start, end)))
            retained.append((start, end))
        elif coordinated:
            result = "\n".join(f"{expression} = {value}." for expression, value in coordinated)
            observations.append(_ArithmeticFinding(source, result, (start, end)))
            retained.append((start, end))
            if clause in sentences and (index := sentences.index(clause) + 1) < len(sentences):
                presentation = sentences[index].strip().rstrip(" .!?")
                following = plain.find(presentation, end)
                if (following >= end and plain.find(presentation, following + 1) < 0
                        and not any(following < right and left < following + len(presentation) for left, right in quoted)
                        and _requests_exact_results(presentation, len(coordinated))):
                    span = (following, following + len(presentation))
                    observations.append(_ArithmeticFinding(presentation, result, span))
                    retained.append(span)
        elif clause in requested or clause in questions:
            formal.append(_FormalSubproblem(source, clause))
    return _WrittenSubproblems(tuple(observations), tuple(formal))


def _requests_exact_results(text: str, count: int) -> bool:
    """Recognize a presentation clause whose only object is the results just computed."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her

    document = parse(text)
    if document is None or not the_acts_asked_of_her(text):
        return False
    sentences = tuple(document.sents)
    if len(sentences) != 1:
        return False
    root = sentences[0].root
    if root.lemma_ not in {"give", "provide", "report", "return", "show", "list"}:
        return False
    result = next((child for child in root.children if child.dep_ == "dobj"), None)
    if result is None or result.lemma_ not in {"result", "answer", "value"}:
        return False
    if any(not token.is_punct and token not in {root, result} and (
        token.head != result or token.lemma_ not in {"all", "both", "the", "exact"}
    ) for token in document):
        return False
    return count == 2 or all(token.lemma_ != "both" for token in document)


async def _retain_worker_finding(
    request: str, source: str, concern: Concern, way: str, answer: Worked, *, began: float, scope: str,
) -> None:
    from core.cognition.invoking_herself import record_closed_invocation
    from core.runtime.chat_delivery_journal import canonical_request_hash

    digest = canonical_request_hash({
        "engine": answer.engine, "inputs": concern.problems, "asked": answer.asked,
        "answer": answer.answer, "how": answer.how, "evidence": answer.evidence,
    })
    record_supporting_reply_evidence(
        request, producer=answer.engine, source=source,
        observed=f"{answer.asked[:1].upper()}{answer.asked[1:]} yielded {answer.answer}. {answer.how}",
        scope=scope, evidence_roots=(digest,),
    )
    await record_closed_invocation(
        concern, way, {"receipt_sha256": digest, "status": "checked"},
        time.monotonic() - began, verified=True,
    )


async def _work_typed_subproblem(request: str, problem: _FormalSubproblem) -> None:
    from core.cognition.invoking_herself import (
        Concern,
        publish_closed_invocation,
        record_closed_invocation,
    )
    from core.cognition.native_problem import work_out_native_problem

    budget = time_for_supporting_read(3.0)
    began = time.monotonic()
    result = await work_out_native_problem(
        problem.notation, within_s=budget, source_roots=(sha256(problem.source.encode()).hexdigest(),),
    )
    if result is None:
        return
    way = result.receipt["way"]
    concern = Concern(problem.source, way, task="conversation", private=True, has_s=budget, no_more_than="pure_compute")
    if not result.complete:
        method = result.receipt.get("method", "")
        detail = method.partition("\n\n```json\n")[0]
        if len(detail) > 720:
            detail = detail[:719] + "…"
        worker_evidence = result.receipt.get("worker_evidence")
        gap = None
        if result.receipt["status"] == "deferred":
            detail = result.text
            gap = "source_budget_exhausted"
        if isinstance(worker_evidence, dict):
            if worker_evidence.get("next_observation"):
                gap = "observation_needed"
            elif worker_evidence.get("budget_exhausted") is True:
                gap = "observation_budget_exhausted"
        record_supporting_computation_disposition(
            request, producer=result.backend, source=problem.source,
            status=result.receipt["status"], evidence_roots=(result.receipt["receipt_sha256"],), consumes_input=problem.consumes_input,
            detail=detail, gap=gap,
        )
        publish_closed_invocation(concern, way, result.receipt, verified=False)
        return
    record_supporting_reply_evidence(
        request, producer=result.backend, source=problem.source, observed=result.text,
        scope="This finding uses the supplied inputs. Its application depends on what those inputs represent.",
        evidence_roots=(result.receipt["receipt_sha256"],), consumes_input=problem.consumes_input, completes_clause=True,
    )
    await record_closed_invocation(concern, way, result.receipt, time.monotonic() - began, verified=True)


async def _prove_written_subproblem(request: str, problem: _FormalSubproblem) -> None:
    if problem.equation is not None:
        from core.cognition.native_problem import work_out_directed_equation

        result = await work_out_directed_equation(
            problem.source, problem.equation, within_s=time_for_supporting_read(3.0), activity_task="conversation",
        )
        if result is None:
            return
        roots = (result.receipt["receipt_sha256"],)
        if result.complete:
            record_supporting_reply_evidence(
                request, producer=result.backend, source=problem.source, observed=result.text,
                scope="The solutions respect the domain of the written equation.",
                evidence_roots=roots, completes_clause=True,
            )
        else:
            record_supporting_computation_disposition(
                request, producer=result.backend, source=problem.source, status=result.receipt["status"], evidence_roots=roots,
            )
        return

    from core.cognition.floor_execution import read_floor_input, work_out_floor_problem
    from core.cognition.her_ways_of_thinking import mathematics
    from core.cognition.invoking_herself import Concern
    from core.cognition.worked_apart import DeferredWork, Worked

    if (admitted := await read_floor_input(problem.notation)) is not None:
        answer = await work_out_floor_problem(problem.notation, admitted, task="conversation", origin="operator-floor-support")
        if answer is not None and answer.complete and answer.receipt is not None:
            record_supporting_reply_evidence(
                request, producer="floor", source=problem.source, observed=answer.text,
                scope="The proof is over the stated model and its constraints.",
                evidence_roots=(answer.receipt["receipt_sha256"],), completes_clause=not problem.marked,
            )
        else:
            receipt = answer.receipt if answer is not None and answer.receipt is not None else {}
            record_supporting_computation_disposition(
                request, producer="floor", source=problem.source,
                status="deferred" if receipt.get("resource_admission") is not None else "unresolved",
                evidence_roots=(receipt.get("receipt_sha256") or admitted.source_sha256,),
            )
        return
    if not problem.marked:
        return
    concern = Concern(problem.notation.strip(), "symbolic mathematics", task="conversation", private=True,
                      has_s=time_for_supporting_read(3.0), no_more_than="pure_compute")
    began = time.monotonic()
    answer = await mathematics(concern)
    if isinstance(answer, Worked) and answer.established:
        await _retain_worker_finding(
            request, problem.source, concern, "working out mathematics exactly", answer, began=began,
            scope="The result follows from the written mathematical problem. Its application depends on what the equation represents.",
        )
    elif isinstance(answer, (DeferredWork, Worked)):
        record_supporting_computation_disposition(
            request, producer="symbolic mathematics", source=problem.source,
            status="deferred" if isinstance(answer, DeferredWork) else "unresolved",
            evidence_roots=(sha256(problem.source.encode()).hexdigest(),),
        )


def _clauses_of_hers_to_read(request: str) -> Iterator[str]:
    """The sentences of ``request`` that stand once in it, and in no quotation and no fenced block."""
    from core.conversation.request_coverage import markdown_fences
    from core.language.typography import quotation_spans
    from core.runtime.structured_input import literal_sentence_segments

    if len(request) > 4096:
        return
    spans = (*quotation_spans(request, include_unclosed=True),
             *((fence.start, fence.end) for fence in markdown_fences(request)))
    for clause in literal_sentence_segments(request):
        start = request.find(clause)
        end = start + len(clause)
        if start >= 0 and request.find(clause, start + 1) < 0 and not any(start < right and left < end for left, right in spans):
            yield clause


def _named_specialist_inputs(request: str) -> tuple[_FormalSubproblem, ...]:
    """Bind complete independent clauses without reading them out of quoted examples."""
    from core.cognition.native_problem import read_native_request

    found = []
    for clause in _clauses_of_hers_to_read(request):
        if (notation := read_native_request(clause)) and not _rests_on_the_rest(clause, request):
            found.append(_FormalSubproblem(clause.rstrip(" .!?"), notation, consumes_input=False))
            if len(found) == 4:
                break
    return tuple(found)


async def _keep_what_a_reader_of_the_field_works_out(request: str) -> None:
    """Keep what a reader of a whole field makes of a request that nothing made for it has answered: of the whole of it, or else of
    each sentence that stands by itself and is not answered yet. What it cannot finish is left to the rest of her, and nothing is noted
    against the reply."""
    from core.cognition.invoking_herself import Concern, record_closed_invocation
    from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, read_native_request, work_out_native_problem
    from core.cognition.mathematics_asked import closed_quantity
    from core.language.how_an_answer_is_to_be_given import problem_span

    read = partial(read_native_request, of_a_whole_field=True)
    answered = {one["source_sha256"] for one in checked_specialist_observations() if one.get("clause_completed_by_specialist")}
    try:
        async with asyncio.timeout(time_for_supporting_read(6.0)):
            whole = await asyncio.to_thread(read, request)
            # Keep the original contract for a sentence already read whole.
            # Otherwise try a connected problem before splitting its premises.
            clauses = () if whole else tuple(_clauses_of_hers_to_read(request))
            span = None
            body = request.strip()
            if not whole and len(request) <= 4096 and (bounds := await asyncio.to_thread(problem_span, request)):
                body = request[slice(*bounds)]
                if body not in clauses and (whole := await asyncio.to_thread(read, body)):
                    span = bounds
            found = [(body, whole)] if whole else [
                (clause, notation) for clause in clauses
                if sha256(clause.rstrip(" .!?").encode()).hexdigest() not in answered
                and (notation := await asyncio.to_thread(read, clause))
                and not await asyncio.to_thread(_rests_on_the_rest, clause, request)]
            for clause, notation in found:
                source, began = clause if span else clause.rstrip(" .!?"), time.monotonic()
                result = await work_out_native_problem(
                    notation, within_s=time_for_supporting_read(6.0), source_roots=(sha256(source.encode()).hexdigest(),),
                    max_chars=OBSERVED_PROBLEM_CHARS,
                )
                if result is None or not result.complete:
                    continue
                if span and not await asyncio.to_thread(closed_quantity, str(result.receipt["answer"])):
                    continue
                record_supporting_reply_evidence(
                    request, producer=result.backend, source=source, observed=f"{result.receipt['answer']}.",
                    scope=result.receipt["method"], evidence_roots=(result.receipt["receipt_sha256"],), completes_clause=True,
                    short=str(result.receipt["answer"]), source_span=span, one_of=1 if span else 0,
                )
                concern = Concern(source, result.receipt["way"], task="conversation", private=True, has_s=6.0, no_more_than="pure_compute")
                await record_closed_invocation(concern, result.receipt["way"], result.receipt, time.monotonic() - began, verified=True)
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        record_degradation("chat.reader_of_the_field", exc, severity="info", enforce_failure_policy=False,
                           action="left the question to the rest of the turn")


async def _keep_what_her_engines_settle(request: str) -> None:
    """Keep the answer to each question ways of hers settle from the request's own words, with what it rests on, and put each
    use of one in her record of what turning to it came to."""
    from core.cognition.invoking_herself import Concern, record_closed_invocation
    from core.cognition.settled_from_the_words import asks_nothing_else, settled_parts
    from core.runtime.chat_delivery_journal import canonical_request_hash

    try:
        parts = await run_interactive_cpu(partial(settled_parts, unfinished=True), request, timeout_s=time_for_supporting_read(SETTLED_WITHIN_S))
        parts = [await _with_its_words_known(part) if part.lacks else part for part in parts]
        whole = bool(parts) and not any(part.lacks for part in parts) and await run_interactive_cpu(
            partial(asks_nothing_else, but_how_it_is_given=True), request, parts, timeout_s=time_for_supporting_read(SETTLED_WITHIN_S))
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        record_degradation(
            "chat.settled_from_the_words", exc, severity="info", enforce_failure_policy=False,
            action="left the question to the rest of the turn",
        )
        return
    for part in parts:
        digest = canonical_request_hash({"engine": part.producer, "asked": part.asked, "premises": part.premises,
                                         "answer": part.answer})
        record_supporting_reply_evidence(
            request, producer=part.producer, source=part.asked, observed=part.answer, scope=part.scope,
            evidence_roots=(digest,), completes_clause=not part.lacks, source_span=part.span,
            premises=(*part.premises, *(one.rstrip(" .!?") for one in part.sets_out)), short=part.short, one_of=len(parts) if whole else 0,
        )
        concern = Concern(part.asked, "a question put to her", task="conversation", private=True, has_s=SETTLED_WITHIN_S,
                          no_more_than="pure_compute")
        checked = not (part.lacks or part.on_trust)
        await record_closed_invocation(concern, part.producer, {"receipt_sha256": digest, "status": "checked" if checked else "unchecked"},
                                       part.took_s, verified=checked)


async def _with_its_words_known(part: SettledPart) -> SettledPart:
    """``part`` finished with what the words it lacked are said to mean, or as far as it came where nobody said."""
    from core.cognition.what_a_word_is_said_to_mean import said_to_mean

    if part.told is None:
        return part
    began = time.monotonic()
    try:
        async with asyncio.timeout(time_for_supporting_read(WORDS_WITHIN_S)):
            meanings = await said_to_mean(part.lacks, seen_in=part.beside)
    except TimeoutError:
        meanings = {}
    if not meanings:
        return part
    known = await run_interactive_cpu(part.told, meanings, timeout_s=time_for_supporting_read(SETTLED_WITHIN_S))
    return replace(known, took_s=part.took_s + time.monotonic() - began)


async def record_computational_support(request: str, *, allow_named: bool = True) -> None:
    """Carry what she can settle without her model into the reply: what she works out, and where she works nothing out, what her
    library says."""
    await _or_leave_it_to_the_rest(_record_what_she_works_out(request, allow_named=allow_named))
    if allow_named and not complete_supported_reply(request):
        await _or_leave_it_to_the_rest(_keep_what_a_reader_of_the_field_works_out(request))
    if allow_named and not complete_supported_reply(request):
        await _or_leave_it_to_the_rest(_keep_what_her_procedures_answer(request))
    if allow_named and not checked_specialist_observations():
        await _or_leave_it_to_the_rest(_keep_what_a_formula_works_out(request))
    if allow_named and not checked_specialist_observations():
        await _or_leave_it_to_the_rest(keep_what_her_library_says(request))


async def _or_leave_it_to_the_rest(part: Coroutine[Any, Any, None]) -> None:
    """Let one of her parts look at the question. One that fails has nothing to say about it, and the others still do: on
    27 December 2026 an overflow in the formulas ended a turn her library could have answered."""
    try:
        await part
    except Exception as exc:  # noqa: BLE001 - whatever it was, the person is still owed an answer
        record_degradation(f"chat.supporting_part.{part.cr_code.co_name.strip('_')}", exc, severity="warning",
                           enforce_failure_policy=False, action="left the question to the rest of the turn")


async def _keep_what_a_formula_works_out(request: str) -> None:
    """Keep the quantity a question asks for, where one reviewed formula works it out from every quantity the question gives."""
    from core.cognition.invoking_herself import Concern, record_closed_invocation
    from core.epistemics.what_her_record_refutes import how_likely_each_follows
    from core.reasoning.worked_by_a_formula import worked_by_a_formula
    from core.runtime.chat_delivery_journal import canonical_request_hash

    began = time.monotonic()
    try:
        async with asyncio.timeout(time_for_supporting_read(6.0)):
            came = await asyncio.to_thread(worked_by_a_formula, request, how_likely_each_follows)
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        record_degradation("chat.worked_by_a_formula", exc, severity="info", enforce_failure_policy=False,
                           action="left the question to the rest of the turn")
        return
    if came is None:
        return
    source = came.asked.rstrip(" .!?")
    digest = canonical_request_hash({"formula": came.written, "where": came.where, "given": came.given, "answer": came.answer})
    record_supporting_reply_evidence(
        request, producer="a reviewed formula", source=source, observed=came.answer, scope=came.scope, evidence_roots=(digest,),
        completes_clause=True, source_span=(came.span[0], came.span[0] + len(source)),
        premises=tuple(one.rstrip(" .!?") for one in _said_beside(request, came.span)),
    )
    await record_closed_invocation(
        Concern(source, "a quantity asked for", task="conversation", private=True, has_s=6.0, no_more_than="pure_compute"),
        "a reviewed formula", {"receipt_sha256": digest, "status": "checked"}, time.monotonic() - began, verified=True)


def _said_beside(request: str, span: tuple[int, int]) -> tuple[str, ...]:
    """The sentences beside the one question in ``request`` that give a number. All of them went into the answer, so they are what
    it rests on. A sentence that gives none may be a condition or a wish about the reply, and is left for the rest of her."""
    from core.runtime.structured_input import literal_sentence_segments

    asked = request[slice(*span)]
    return tuple(one for one in literal_sentence_segments(request) if re.search(r"\d", one) and one not in asked and asked not in one)


_A_NUMBER = r"-?\d+(?:\.\d+|/0*[1-9]\d*)?"


def _says(finding: str, answer: str) -> bool:
    """Whether ``answer`` stands in ``finding``, and not as a piece of a longer word or number. A number may be written as
    a fraction in one and a decimal in the other."""
    said = answer.strip()
    if re.fullmatch(_A_NUMBER, said):
        return any(Fraction(one) == Fraction(said) for one in re.findall(rf"(?<![\w.,/]){_A_NUMBER}(?!\w|[.,/]\d)", finding))
    return bool(re.search(rf"(?<!\w){re.escape(said)}(?!\w)", finding, re.IGNORECASE))


async def _keep_what_her_procedures_answer(request: str) -> None:
    """Answer a problem of a kind she has proven a procedure on, where nothing in it is new to that proof.

    The problem may be the whole request, or stand at its head with something said after it, such as the form the answer is
    to take. Then the answer goes into the reply beside the whole request, because what is said after a problem can change it.

    Another part of her may have answered a question in the request already. Then only a proof of the whole request adds to
    it, and it is kept where the two say the same. Until 23 December 2026 her procedures were not asked at all in that case:
    her model wrote for minutes with the answer in front of it, and the procedure's answer was sent in the end.
    """
    from core.phases.kept_procedures_in_a_turn import answer_her_proof_covers

    whole = request.strip()
    others = [one["observation"] for one in checked_specialist_observations() if one.get("clause_completed_by_specialist")]
    found_already = bool(checked_specialist_observations())
    ends = [len(whole), *(() if found_already else reversed([gap.start() for gap in re.finditer(r"\n\s*\n", whole)]))]
    try:
        async with asyncio.timeout(time_for_supporting_read(SETTLED_WITHIN_S)):
            for end in ends:
                if (kept := await answer_her_proof_covers(whole[:end])) is not None:
                    break
            else:
                return
    except TimeoutError:
        logger.info("her kept procedures were still at work when the turn went on")
        return
    except (OSError, RuntimeError, ValueError) as exc:
        record_degradation("chat.kept_procedures", exc, severity="info", enforce_failure_policy=False,
                           action="left the problem to the rest of the turn")
        return
    how = kept.receipt.cognitive_operations[0]
    if not all(_says(other, kept.answer) for other in others):
        logger.info("her procedure for %s and another part of her do not say the same; the turn goes on with both", how["family"])
        return
    source = whole[:end].rstrip(" .!?")
    start = request.find(whole)
    record_supporting_reply_evidence(
        request, producer=f"her procedure for {how['family']}", source=source, observed=kept.answer,
        scope=f"Worked out by a procedure that agreed with all {how['agreed_known']} known answers to problems of this kind."
        + ("" if end == len(whole) else " It takes no account of what is said after the problem."),
        evidence_roots=tuple(one["sha256"] for one in how["procedures"]), completes_clause=end == len(whole),
        source_span=(start, start + len(source)),
    )


async def _record_what_she_works_out(request: str, *, allow_named: bool) -> None:
    """Carry independent native calculations or proofs into a mixed reply."""
    from core.language.english_grammar import held as grammar_is_warm

    if allow_named:
        await _keep_what_her_engines_settle(request)

    possibly_bounded = len(request) <= 4096 and "?" in request and bool(
        re.search(r"\beach\b|\ball\s+(?:between|from|[0-9])\b", request, re.IGNORECASE)
    )
    named = _named_specialist_inputs(request) if allow_named else ()
    if not (named or "aura-problem" in request or any(mark in request for mark in "+-*/%×÷−^=")
            or contains_arithmetic_notation(request) or possibly_bounded):
        return
    try:
        async with asyncio.timeout(time_for_supporting_read(7.0)):
            typed, quoted = await run_interactive_cpu(
                _marked_inputs, request, timeout_s=time_for_supporting_read(2.0),
            )
            # A valid typed input only depends on the registered specialist.
            # Cold or contended parsing of prose cannot delay that worker.
            for problem in (*typed, *named):
                try:
                    await _work_typed_subproblem(request, problem)
                except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
                    record_degradation(
                        "chat.computational_support", exc, severity="info", enforce_failure_policy=False,
                        action="continued with the independent problems in the same request",
                    )
            if possibly_bounded:
                # A premise inside quoted evidence is not a supplied bound.
                plain = list(request)
                for start, end in quoted:
                    plain[start:end] = " " * (end - start)
                try:
                    proof = await run_interactive_cpu(
                        _inventory_support, "".join(plain),
                        timeout_s=time_for_supporting_read(2.0 if grammar_is_warm() else 6.0),
                    )
                except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
                    record_degradation(
                        "chat.computational_support", exc, severity="info", enforce_failure_policy=False,
                        action="left the inventory comparison open and continued with any other computations",
                    )
                    proof = None
                if proof is not None:
                    source = proof.source
                    start = request.find(source)
                    span = (start, start + len(source)) if start >= 0 and request.count(source) == 1 else None
                    record_supporting_reply_evidence(
                        request, producer="quantity bounds", source=source, observed=proof.finding,
                        scope=proof.scope, source_span=span,
                        evidence_roots=(proof.digest,), completes_clause=True, premises=proof.premises,
                        refuted_remainder=proof.refuted_remainder,
                    )
                    if proof.handoff is not None:
                        question, advice = proof.handoff
                        record_supporting_reply_evidence(
                            request, producer="inventory handoff", source=question, observed=advice,
                            scope=proof.scope, evidence_roots=(proof.digest,), completes_clause=True,
                        )
            if _MARKED_MATH.search(request):
                marked = await run_interactive_cpu(
                    _marked_subproblems, request, quoted, timeout_s=time_for_supporting_read(2.0),
                )
                await _keep_written_subproblems(request, marked)
            if len(request) <= 4096:
                written = await run_interactive_cpu(
                    _written_subproblems, request, quoted,
                    timeout_s=time_for_supporting_read(2.0 if grammar_is_warm() else 6.0),
                )
                await _keep_written_subproblems(request, written)
    except TimeoutError as exc:
        record_degradation("chat.computational_support", exc, severity="info", enforce_failure_policy=False)


def _inventory_support(plain: str) -> _InventorySupport | None:
    from fractions import Fraction

    from core.cognition.quantity_remainders import read_inventory_remainder
    from core.cognition.worked_apart import bound_supplied_quantity
    from core.engineering.units import rational_unit_scale
    from core.runtime.chat_delivery_journal import canonical_request_hash

    model = read_inventory_remainder(plain)
    if model is None:
        return None
    given = model.inputs()
    _, _, _, evidence = bound_supplied_quantity(given)
    result = evidence["computation"]["result"]
    scale, _ = rational_unit_scale(model.unit)
    lower, upper = Fraction(result["lower"]) / scale, Fraction(result["upper"]) / scale
    amount = f"{lower}" if lower == upper else f"{lower} to {upper}"
    finding = (
        f"With {model.total - model.removed} of the original {model.total} left, "
        f"the total would be {amount} {model.unit_words}."
    )
    guarantee = evidence["guarantee"]
    edge = "least" if model.relation == ">=" else "most"
    limit = f"at {edge} {model.threshold} {model.threshold_unit_words}"
    refuted_remainder = None
    if model.asks_possibility:
        if guarantee["status"] == "refuted":
            finding += f" It is possible for the total to be {limit}."
        elif guarantee["status"] == "proved":
            finding += f" The total cannot be {limit}."
        else:
            finding += f" The bounds leave it open whether the total can be {limit}."
    elif guarantee["status"] == "proved":
        finding += f" That guarantees {limit}."
    elif guarantee["status"] == "refuted":
        refuted_remainder = (edge, str(model.threshold), model.threshold_unit)
        finding += f" The total isn't guaranteed to be {limit}."
        endpoint = model.lower if model.relation == ">=" else model.upper
        finding += (
            f" If each item measures {endpoint} {model.unit_words}, any choice leaves "
            f"{endpoint * (model.total - model.removed)} {model.unit_words}."
        )
    else:
        finding += f" The bounds leave it open whether the total will always be {limit}."
    if model.hypothetical:
        finding = f"In that scenario, {finding[0].lower()}{finding[1:]}"
        scope = "This is conditional on the assumed inventory and per-item range."
    else:
        scope = "This assumes the remaining items stay available within their stated ranges."
    premises = tuple(sentence.rstrip(" .!?") for sentence in model.premises)
    handoff = None
    if model.handoff is not None:
        step = model.handoff
        if step.count == 0:
            advice = "There would be nothing left to pack or store after the stated use."
        elif step.count == 1:
            advice = (
                f"{step.operation} the remaining {step.items} and label it with its measured amount in {model.unit_words}. "
                f"Choose packaging to fit the actual {step.items}."
            )
        else:
            advice = (
                f"{step.operation} the {step.count} remaining {step.items} so each can be taken out separately. "
                f"Label each with its measured amount in {model.unit_words}. "
                f"Choose packaging to fit the actual {step.items}."
            )
        handoff = step.question.rstrip(" .!?"), advice
    digest = canonical_request_hash({"input": given, "evidence": evidence, "finding": finding, "scope": scope,
                                     "premises": premises, "handoff": handoff})
    return _InventorySupport(model.question.rstrip(" .!?"), finding, scope, digest, premises, refuted_remainder, handoff)


async def _keep_written_subproblems(
    request: str, subproblems: _WrittenSubproblems,
) -> None:
    for finding in subproblems.arithmetic:
        record_supporting_reply_evidence(
            request, producer="rational_arithmetic", source=finding.source, observed=finding.result,
            scope="This calculation uses the numbers supplied in the question.",
            evidence_roots=(sha256(f"{finding.source}\n{finding.result}".encode()).hexdigest(),), completes_clause=True,
            source_span=finding.span,
        )
    for problem in subproblems.formal:
        try:
            await _prove_written_subproblem(request, problem)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            record_degradation(
                "chat.computational_support", exc, severity="info", enforce_failure_policy=False,
                action="continued with the independent problems in the same request",
            )
