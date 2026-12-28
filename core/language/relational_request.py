"""Shared parsing and coverage for explicit two-subject relations."""

from __future__ import annotations

import re
from typing import Any

_WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_RELATION_PATTERNS = (
    (
        re.compile(
            r"\b(?:difference|differences|distinction|distinctions|contrast|contrasts)"
            r"\s+between\s+(?P<left>[^?.;\n]{2,80}?)\s+and\s+"
            r"(?P<right>[^?.;\n]{2,80}?)\s*[?.;\n]",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:compare|contrast)\s+(?P<left>[^?.;\n]{2,80}?)\s+"
            r"(?:and|with|to|against)\s+(?P<right>[^?.;\n]{2,80}?)\s*[?.;\n]",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?:distinguish|differentiate|separate)\s+"
            r"(?P<left>[^?.;\n]{2,80}?)\s+(?:from|and)\s+"
            r"(?P<right>[^?.;\n]{2,80}?)\s*[?.;\n]",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?:how\s+(?:does|do|did|would|will)\s+|what\s+makes\s+)"
            r"(?P<left>[^?.;\n]{2,80}?)\s+"
            r"(?:differ(?:s)?|different)\s+from\s+"
            r"(?P<right>[^?.;\n]{2,80}?)\s*[?.;\n]",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        re.compile(
            r"\b(?P<left>[^?.;\n]{2,80}?)\s+differs?\s+from\s+"
            r"(?P<right>[^?.;\n]{2,80}?)\s*[?.;\n]",
            re.IGNORECASE,
        ),
        True,
    ),
    (
        re.compile(
            r"\b(?P<left>[^?.;\n]{2,60}?)\s+(?:versus|vs\.?)\s+"
            r"(?P<right>[^?.;\n]{2,60}?)\s*[?.;\n]",
            re.IGNORECASE,
        ),
        True,
    ),
)
_INSTRUCTION_SIDE_RE = re.compile(
    r"\b(?:explain|describe|list|enumerate|verify|test|prove|validate|choose|"
    r"recommend|prefer|tell|show|why|how|what|give|walk)\b",
    re.IGNORECASE,
)
#: A question that opens on one of these asks for that thing, and a pair standing in it is only named.
_ASKS_FOR_ONE_THING_RE = re.compile(r"\W*(?:[a-z]+\s+)?(?:which|who|whom|whose|when|where)\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r"\"[^\"\n]+\"|\u201c[^\u201d\n]+\u201d")
_DELIVERY_SUFFIX_RE = re.compile(
    r"\s+(?:in|using|with)\s+(?:(?:exactly|at\s+most|at\s+least)\s+)?"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s+"
    r"(?:(?:short|brief|numbered|bullet|bulleted)\s+)*"
    r"(?:points?|sentences?|paragraphs?|bullets?|steps?|table|list)\b"
    r"|\s*,?\s+(?:and\s+)?then\s+(?:give|explain|describe|show|list)\b",
    re.IGNORECASE,
)
_SUBJECT_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "again",
        "against",
        "also",
        "among",
        "an",
        "and",
        "answer",
        "because",
        "before",
        "being",
        "both",
        "could",
        "design",
        "does",
        "each",
        "every",
        "explain",
        "enumerate",
        "from",
        "have",
        "into",
        "itself",
        "list",
        "more",
        "most",
        "other",
        "should",
        "some",
        "stronger",
        "such",
        "than",
        "that",
        "the",
        "this",
        "their",
        "then",
        "there",
        "these",
        "they",
        "through",
        "those",
        "under",
        "using",
        "verify",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
    }
)


def _subject_tokens(text: Any) -> tuple[str, ...]:
    return tuple(
        token
        for token in (word.casefold() for word in _WORD_RE.findall(str(text or "")))
        if token not in _SUBJECT_STOPWORDS and len(token) > 1
    )


def _only_names_the_pair(request: str, match: re.Match[str]) -> bool:
    """Whether the pair stands inside words the request quotes, or in a question that asks for something else.

    28 December 2026: a question for a month and a year quoted a plan's motto, one thing "versus" another. The motto was taken for
    two things to compare, and the right month and year were sent back twice for naming neither.
    """
    if match.start("left") == match.start() and _ASKS_FOR_ONE_THING_RE.match(match.group("left")):
        return True
    joined = (match.end("left"), match.start("right"))
    return any(
        quoted.start() < joined[0] and joined[1] < quoted.end() and quoted.group() != request.strip(" .?;")
        for quoted in _QUOTED_RE.finditer(request)
    )


def compared_subjects(
    request: Any,
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """Return the two named subjects of an explicit comparison request."""

    text = str(request or "").strip()
    if not text:
        return None
    probe = text if text.endswith(("?", ".", ";", "\n")) else text + "."
    for pattern, reject_instruction_sides in _RELATION_PATTERNS:
        match = pattern.search(probe)
        if match is None or _only_names_the_pair(text, match):
            continue
        left_text = match.group("left").strip()
        right_text = match.group("right").strip()
        # Presentation and subsequent commands modify the requested answer,
        # not the second entity being compared.
        right_text = _DELIVERY_SUFFIX_RE.split(right_text, maxsplit=1)[0].strip()
        if reject_instruction_sides and (
            _INSTRUCTION_SIDE_RE.search(left_text) or _INSTRUCTION_SIDE_RE.search(right_text)
        ):
            continue
        left = _subject_tokens(left_text)
        right = _subject_tokens(right_text)
        if left and right and set(left) != set(right):
            return left, right
    return None


def comparison_sides_are_covered(answer: Any, request: Any) -> bool | None:
    """Return side coverage, or ``None`` when no explicit pair was requested."""

    subjects = compared_subjects(request)
    if subjects is None:
        return None
    answer_tokens = set(_subject_tokens(answer))
    left, right = subjects
    return bool(answer_tokens & set(left)) and bool(answer_tokens & set(right))


__all__ = ["compared_subjects", "comparison_sides_are_covered"]
