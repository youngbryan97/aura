"""Math truth engine — exact arithmetic / sympy / z3 checks on a candidate.

Wraps :class:`core.reasoning.symbolic_bridge.SymbolicBridge`. It does not ask the
LLM to be right — it re-checks every stated ``expr = value`` claim with exact
arithmetic and flags the wrong ones. This is the cheapest, highest-yield verifier:
a confident calculation error becomes a hard fail.
"""
from __future__ import annotations

import asyncio
import math
import re
from fractions import Fraction
from typing import Any

from core.runtime.errors import record_degradation

from .base import VerificationResult

_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/[-+]?\d+)?")
_ANSWER_TAG_RE = re.compile(r"<answer\b[^>]*>(.*?)</answer>", re.I | re.S)
_FINAL_MARKER_RE = re.compile(
    r"\s*(?:FINAL_ANSWER|final\s+answer|answer)\s*(?::|=|\bis\b)\s*(.+)",
    re.I,
)
# Bounds keep derivation exact and cheap (no giant powers/factorials).
_MAX_POW_EXP = 64
_MAX_FACT_N = 50


def _i(s: str) -> int:
    if not re.fullmatch(r"[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)", s):
        raise ValueError("invalid integer grouping")
    return int(s.replace(",", ""))


def _derive_exact_answer(question: str) -> tuple[str, str] | None:
    """Derive a canonical, exactly-computable answer from the QUESTION text.

    Returns (label, exact_value_as_str) for operation classes models reliably fumble
    — modulo, power, gcd, factorial, and binary arithmetic — or None when the question
    isn't one of these. This is what makes the verifier *sound* for these classes: a
    wrong final number becomes a hard fail the amplifier can filter out.
    """
    from core.conversation.computable_math import complete_arithmetic_term

    whole = complete_arithmetic_term(question)
    if whole is not None:
        return question.strip(), str(whole[1])
    q = str(question or "").lower().strip().rstrip("?.").strip()
    q = re.sub(r"^(?:what(?: is|'s)|calculate|compute|evaluate|find)\s+(?:the\s+)?", "", q)
    try:
        m = re.fullmatch(r"(?:gcd|greatest common divisor)\s*(?:of\s*)?\(?\s*([-+]?\d[\d,]*)\s*(?:and|,)\s*([-+]?\d[\d,]*)\s*\)?", q)
        if m:
            return f"gcd({_i(m.group(1))},{_i(m.group(2))})", str(math.gcd(_i(m.group(1)), _i(m.group(2))))

        m = re.fullmatch(r"(\d+)\s*(?:!|factorial)", q)
        if m and _i(m.group(1)) <= _MAX_FACT_N and "trailing" not in q and "zero" not in q:
            return f"{_i(m.group(1))}!", str(math.factorial(_i(m.group(1))))

        from core.reasoning.arithmetic_on_the_floor import integer_expression

        for token in re.findall(r"\d[\d,]*", q):
            if "," in token:
                _i(token)
        expression = q.replace(",", "").replace("^", "**")
        for phrase, operator in (("raised to the power of", "**"), ("to the power of", "**"),
                                 ("raised to", "**"), ("multiplied by", "*"), ("times", "*"),
                                 ("modulo", "%"), ("mod", "%")):
            expression = re.sub(rf"\b{phrase}\b", operator, expression)
        value = integer_expression(expression.strip())
        if value is not None:
            return q, str(value)
    # not a failure: a number this cannot read is not one this engine answers.
    except (ValueError, OverflowError):
        return None
    return None


def _scalar_surface(text: str) -> str | None:
    token = text.strip().removesuffix(".").rstrip()
    for left, right in (("**", "**"), ("$", "$"), (r"\boxed{", "}")):
        if token.startswith(left) and token.endswith(right):
            token = token[len(left):-len(right)].strip()
    token = token.replace("−", "-")
    return token if _NUM.fullmatch(token) else None


def _asserted_scalar(text: str) -> str | None:
    """Read a scalar or a closed equation whose right side gives it."""
    from core.conversation.computable_math import _exact_arithmetic, _normalize_notation

    literal = _scalar_surface(text)
    if literal is not None:
        return literal
    left, equal, right = text.partition("=")
    result = _scalar_surface(right) if equal else None
    if result is None:
        return None
    normalized_left = _normalize_notation(left)
    try:
        # Validate any thousands separators before the arithmetic reader
        # removes them.
        for number in re.findall(r"[\d,]+", normalized_left):
            if "," in number:
                _i(number)
        value = _exact_arithmetic(normalized_left)
        return result if value == _exact_number(result) else None
    except (ValueError, ZeroDivisionError):
        return None


def _labelled_answer(text: str) -> str | None:
    envelope = _ANSWER_TAG_RE.fullmatch(text)
    marker = envelope or _FINAL_MARKER_RE.fullmatch(text)
    return _asserted_scalar(marker[1]) if marker is not None else None


def _final_answer_surface(text: str) -> str | None:
    """Read a whole numeric conclusion with its assertion and scope intact."""
    from core.conversation.request_coverage import markdown_fences
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans

    rendered = str(text or "").strip()
    if not rendered:
        return None
    literal = _asserted_scalar(rendered)
    if literal is not None:
        return literal
    # Exact envelopes and labels are grounded in their whole payload.
    final_line = rendered.rsplit("\n", 1)[-1].strip()
    line_start = rendered.rfind(final_line)
    fences = markdown_fences(rendered)
    prose = rendered
    for fence in reversed(fences):
        prose = prose[:fence.start] + " " * (fence.end - fence.start) + prose[fence.end:]
    protected = (*quotation_spans(prose, include_unclosed=True), *((fence.start, fence.end) for fence in fences))
    if not any(end > line_start for _start, end in protected):
        labelled = _labelled_answer(final_line)
        if labelled is not None:
            return labelled

    document = parse(prose)
    if document is None:
        return None
    sentence = list(document.sents)[-1]
    if any(start < sentence.end_char and end > sentence.start_char for start, end in protected):
        return None
    labelled = _labelled_answer(sentence.text)
    if labelled is not None:
        return labelled
    predicate = sentence.root
    children = tuple(predicate.children)
    if predicate.lemma_ != "be" or sentence.text.endswith("?"):
        return None
    subjects = [child for child in children if child.dep_ == "nsubj"]
    values = [child for child in children if child.dep_ == "attr"]
    if len(subjects) != 1 or len(values) != 1 or subjects[0].i >= predicate.i:
        return None
    if any(child.dep_ not in {"nsubj", "attr", "punct"} for child in children):
        # A modal, scoped denial, or subordinate condition changes the claim.
        return None
    if any(token.dep_ == "det" and "Ind" in token.morph.get("Definite") for token in subjects[0].children):
        return None
    value = values[0]
    return _scalar_surface(value.doc[value.left_edge.i:value.right_edge.i + 1].text)


def _final_answer_matches(text: str, exact: str) -> bool:
    """Compare the exact target to the final asserted answer only."""

    surface = _final_answer_surface(text)
    if surface is None:
        return False
    try:
        return _exact_number(surface) == _exact_number(exact)
    # not a failure: a value that is not a number is not one this can read.
    except (ValueError, ZeroDivisionError):
        return False


def _exact_number(text: str) -> Fraction:
    for token in re.findall(r"\d[\d,]*", text):
        if "," in token:
            _i(token)
    cleaned = text.replace(",", "").strip()
    if len(cleaned) > 4096:
        raise ValueError("numeric comparison exceeds its budget")
    exponent = re.search(r"[eE]([-+]?\d+)", cleaned)
    if exponent and (len(exponent[1]) > 5 or abs(int(exponent[1])) > 4096):
        raise ValueError("numeric exponent exceeds its budget")
    return Fraction(cleaned)


class MathTruthEngine:
    name = "math"
    domains = ("math", "arithmetic", "calculation", "logic_math")

    def handles(self, task_type: str) -> bool:
        return task_type in self.domains

    def could_reach(self, context: dict[str, Any] | None) -> bool:
        """An exact value to compare an answer with is given, or can be derived from the question."""
        given = context or {}
        return bool(given.get("verify_expression")) or _derive_exact_answer(str(given.get("objective", ""))) is not None

    async def verify(self, candidate: str, *, context: dict[str, Any] | None = None) -> VerificationResult:
        return await asyncio.to_thread(self._verify_in_worker, candidate, context)

    def _verify_in_worker(self, candidate: str, context: dict[str, Any] | None) -> VerificationResult:
        text = str(candidate or "")
        try:
            from core.reasoning.symbolic_bridge import SymbolicBridge

            bridge = SymbolicBridge()
        except (ImportError, RuntimeError) as exc:  # pragma: no cover - import guard
            record_degradation("math_truth_engine", exc)
            return VerificationResult(domain="math", ok=True, checked=False, engine=self.name)

        arithmetic_errors = bridge.check_arithmetic_claims(text)
        # An explicit verification target lets us actually solve & compare.
        target = (context or {}).get("verify_expression") if context else None
        target_ok = None
        target_value: Any = None
        target_label: Any = target
        if target:
            res = bridge.evaluate(str(target))
            if res.ok:
                target_value = res.result
                target_ok = _final_answer_matches(text, str(res.result))

        # No explicit target — derive a canonical exact answer from the QUESTION so the
        # verifier is SOUND for modulo/power/gcd/factorial/arithmetic (the classes models
        # fumble). A wrong final number is now a hard fail amplification can filter out.
        if target_ok is None:
            derived = _derive_exact_answer(str((context or {}).get("objective", "")))
            if derived is not None:
                target_label, target_value = derived
                target_ok = _final_answer_matches(text, str(target_value))

        # Re-doing the working's arithmetic can refute an answer and cannot confirm one: only a final answer compared
        # with an exact value is a check of the answer. LIVE 2026-11-12 (F04 typed-lane proof): an AIME draft cut by
        # its token cap before it reached any answer passed as checked because its LaTeX held "=" signs, and the
        # amplifier kept it as a verified incumbent without searching. A clean working with nothing to compare is
        # accepted and unchecked; a wrong step below still fails it.
        if not arithmetic_errors and target_ok is None:
            return VerificationResult(domain="math", ok=True, checked=False,
                                      score=0.95 if "=" in text else 0.5, engine=self.name,
                                      detail={"arithmetic_errors": 0, "answer_compared": False})

        issues = [f"arithmetic error: {e['claim']} (correct: {e['correct']})" for e in arithmetic_errors]
        if target_ok is False:
            issues.append(f"answer does not match exact value {target_value} of {target_label}")
        ok = not arithmetic_errors and target_ok is not False
        score = 0.95 if ok else max(0.05, 0.5 - 0.2 * len(arithmetic_errors))
        evidence = [f"exact({target_label}) = {target_value}"] if target_value is not None else []
        return VerificationResult(
            domain="math",
            ok=ok,
            checked=True,
            reaches_the_answer=ok and target_ok is True,
            score=round(score, 4),
            engine=self.name,
            issues=issues,
            evidence=evidence,
            detail={"arithmetic_errors": len(arithmetic_errors), "answer_compared": target_ok is not None},
        )
