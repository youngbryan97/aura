"""Bring native results into an open conversation without closing the request."""

from __future__ import annotations

import re

from core.conversation.computable_math import complete_arithmetic_term
from core.conversation.supporting_evidence import record_supporting_reply_evidence
from core.runtime.executors import run_interactive_cpu
from core.runtime.the_turn_clock import time_for_supporting_read


_MARKED_MATH = re.compile(r"\\\((?P<inline>[^\r\n]*?)\\\)|\\\[(?P<display>.*?)\\\]", re.DOTALL)


def _arithmetic_questions(request: str) -> tuple[tuple[str, str], ...]:
    from core.language.typography import quotation_spans
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her

    parts = the_questions_put_to_her(request, separate_clauses=True) or []
    if not parts:
        return ()
    quoted = quotation_spans(request, include_unclosed=True)
    observations = []
    for match in _MARKED_MATH.finditer(request):
        if any(match.start() < right and left < match.end() for left, right in quoted):
            continue
        notation = match.group("inline") or match.group("display") or ""
        if (term := complete_arithmetic_term(notation.strip() + " = ?")) is not None:
            expression, value = term
            observations.append((match[0], f"{expression} = {value}."))
    for clause in dict.fromkeys(parts if len(parts) > 1 else ()):
        if (term := complete_arithmetic_term(clause)) is None:
            continue
        source = clause.rstrip(" ?")
        start = request.find(source)
        if (start < 0 or request.find(source, start + 1) >= 0
                or any(start < right and left < start + len(source) for left, right in quoted)):
            continue
        expression, value = term
        observations.append((source, f"{expression} = {value}."))
    return tuple(observations)


async def record_arithmetic_support(request: str) -> None:
    """Carry one or more independently asked calculations into a mixed reply."""
    if len(request) > 4096 or not any(mark in request for mark in "+-*/%×÷−^"):
        return
    try:
        observations = await run_interactive_cpu(
            _arithmetic_questions, request, timeout_s=time_for_supporting_read(2.0),
        )
    except TimeoutError:
        from core.runtime.errors import record_degradation

        record_degradation("chat.arithmetic_support", TimeoutError("the supporting calculation was deferred"),
                           severity="info", enforce_failure_policy=False)
        return
    for source, observed in observations:
        record_supporting_reply_evidence(
            request, producer="rational_arithmetic", source=source, observed=observed,
            scope="This calculation uses the numbers supplied in the question. Other parts need their own evidence.",
        )
