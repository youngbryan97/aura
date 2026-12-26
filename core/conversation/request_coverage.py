"""Conservative semantic coverage for compound user requests.

This module is shared by both phase-level dialogue validation and the desktop
reliability gate. A prompt contract that detects multiple asks is useful only
if every production response path checks the same contract before surfacing a
reply.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from core.conversation.a_yes_or_a_no import gives_the_answer_asked_for
from core.conversation.left_unanswered import left_out
from core.conversation.requested_reply_shape import (
    is_reply_shape_constraint_segment,
    without_reply_shape_prefix,
)
from core.language import relational_request
from core.language.asking_clauses import (
    asks_for_a_quantity,
    asks_what_she_did,
    asks_what_the_person_said,
    recalls_what_the_person_said,
    recounts_what_she_did,
    states_a_quantity,
)
from core.language.how_a_reply_is_to_be_written import (
    only_says_how_to_write_it,
    without_its_length,
)
from core.language.word_forms import matching_word_forms

if TYPE_CHECKING:
    from core.reasoning.computational_knowledge import QuantityBounds

_COVERAGE_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "actually",
        "again",
        "and",
        "answer",
        "any",
        "anything",
        "are",
        "ask",
        "asked",
        "aura",
        "because",
        "been",
        "before",
        "being",
        "both",
        "but",
        "can",
        "chatgpt",
        "current",
        "could",
        "correct",
        "did",
        "does",
        "doing",
        "done",
        "for",
        "from",
        "get",
        "give",
        "had",
        "has",
        "have",
        "her",
        "here",
        "him",
        "his",
        "how",
        "its",
        "just",
        "hey",
        "like",
        "make",
        "many",
        "may",
        "mean",
        "might",
        "more",
        "most",
        "much",
        "must",
        "not",
        "now",
        "one",
        "only",
        "other",
        "out",
        "over",
        "naturally",
        "own",
        "really",
        "right",
        "say",
        "see",
        "separately",
        "she",
        "should",
        "some",
        "something",
        "still",
        "such",
        "take",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "this",
        "those",
        "through",
        "too",
        "use",
        "very",
        "want",
        "was",
        "way",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
    }
)

_MIN_COVERAGE_TOKENS = 2

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
_COUNT_TOKEN = r"(?:\d{1,3}|" + "|".join(_NUMBER_WORDS) + r")"
_MEASURED_NUMBER = r"[+-]?\d{1,64}(?:\.\d{1,64}|/\d{1,64})?"
_SIMPLE_UNIT = r"[a-zA-Z]+\b(?!\s*[/^*·]|[²³])"
_MEASURED_POINT = re.compile(
    rf"(?<![\w./])(?P<value>{_MEASURED_NUMBER}|{'|'.join(_NUMBER_WORDS)})\s+(?P<unit>{_SIMPLE_UNIT})",
    re.IGNORECASE,
)
_MEASURED_INTERVAL = re.compile(
    rf"\[\s*(?P<lower>{_MEASURED_NUMBER})\s*,\s*(?P<upper>{_MEASURED_NUMBER})\s*\]\s*(?P<unit>{_SIMPLE_UNIT})"
)
_MEASURED_INTERVAL_FORMS = (
    _MEASURED_INTERVAL,
    re.compile(rf"(?<![\w./])(?P<lower>{_MEASURED_NUMBER})\s+(?:to|through)\s+"
               rf"(?P<upper>{_MEASURED_NUMBER})\s+(?P<unit>{_SIMPLE_UNIT})", re.IGNORECASE),
    re.compile(rf"\bbetween\s+(?P<lower>{_MEASURED_NUMBER})\s+and\s+"
               rf"(?P<upper>{_MEASURED_NUMBER})\s+(?P<unit>{_SIMPLE_UNIT})", re.IGNORECASE),
)
_MINIMUM_QUANTITY_RE = re.compile(
    rf"\b(?:at\s+least|no\s+fewer\s+than|a\s+minimum\s+of|minimum(?:\s+of)?)\s+"
    rf"(?P<count>{_COUNT_TOKEN})\s+"
    r"(?P<label>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*){0,2})",
    re.IGNORECASE,
)
_BOTH_SIDES_RE = re.compile(
    r"\bboth\s+(?P<left>.+?)\s+and\s+(?P<right>.+?)(?=\s*[,.;]|$)",
    re.IGNORECASE,
)
_SHARED_HEAD_PAIR_RE = re.compile(
    r"\b(?P<left>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*)?)\s+and\s+"
    r"(?P<right>[A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*)?)\s+"
    r"(?P<head>complexit(?:y|ies)|comparison|contrast|tradeoffs?|effects?|results?)\b",
    re.IGNORECASE,
)
_CORRECT_ALTERNATIVE_RE = re.compile(
    r"\b(?:the\s+)?correct\s+alternative\b", re.IGNORECASE
)
_ALTERNATIVE_REQUEST_RE = re.compile(
    r"(?:"
    r"\bcorrect\s+(?:alternative|replacement)\b"
    r"|\b(?:alternative|replacement)\s+"
    r"(?:algorithm|method|approach|procedure|technique|tool|system)\b"
    r"|\b(?:what|which)\s+(?:is|would\s+be)\s+(?:the\s+|an?\s+)?"
    r"(?:alternative|replacement)\s+(?:to|for)\b"
    r"|\b(?:what|which)\s+(?:alternative|replacement)\s+"
    r"(?:should|can|could|would)\b[^.!?;]{0,40}\b(?:use|choose|select|apply|run)\b"
    r"|\b(?:algorithm|method|approach|procedure|technique|tool|system)\b"
    r"[^.!?;]{0,80}\b(?:used?\s+instead|alternative|replacement)\b"
    r"|\b(?:what|which|name|identify|explain)\b[^.!?;]{0,80}"
    r"\b(?:use|choose|select|apply|run|switch\s+to)\b[^.!?;]{0,50}"
    r"\binstead\b"
    r")",
    re.IGNORECASE,
)
_ALTERNATIVE_ACTION_RE = re.compile(
    r"\b(?:use|choose|select|prefer|apply|run|switch(?:es|ed)?\s+to|"
    r"replace(?:s|d)?(?:\s+[^.!?;]{0,60}?)?\s+with)\s+"
    r"(?:the\s+|an?\s+)?(?P<candidate>"
    r"[A-Za-z][A-Za-z0-9+*'-]*(?:\s+[A-Za-z][A-Za-z0-9+*'-]*){0,4}"
    r")",
    re.IGNORECASE,
)
_ALTERNATIVE_NOMINAL_RE = re.compile(
    r"(?P<candidate>[A-Za-z][A-Za-z0-9+*'-]*(?:\s+[A-Za-z][A-Za-z0-9+*'-]*){0,4})"
    r"\s+(?:is|would\s+be|becomes)\s+(?:the\s+|an?\s+)?"
    r"(?:alternative|replacement)\b",
    re.IGNORECASE,
)
_ALTERNATIVE_REVERSE_NOMINAL_RE = re.compile(
    r"\b(?:the\s+)?(?:alternative|replacement)\s+"
    r"(?:is|would\s+be|becomes)\s+(?:the\s+|an?\s+)?"
    r"(?P<candidate>[A-Za-z][A-Za-z0-9+*'-]*"
    r"(?:\s+[A-Za-z][A-Za-z0-9+*'-]*){0,4})",
    re.IGNORECASE,
)
_ALTERNATIVE_LABEL_RE = re.compile(
    r"\b(?:correct\s+|recommended\s+|safe\s+)?"
    r"(?:alternative|replacement)\s*(?::|=|[-\u2013\u2014])\s*"
    r"(?:[*_`]{1,3})?(?P<candidate>"
    r"[A-Za-z][A-Za-z0-9+*'-]*(?:\s+[A-Za-z][A-Za-z0-9+*'-]*){0,4}"
    r")",
    re.IGNORECASE,
)
_ALTERNATIVE_CAPABILITY_RE = re.compile(
    r"(?P<candidate>[A-Za-z][A-Za-z0-9+*'-]*"
    r"(?:[ \t]+[A-Za-z][A-Za-z0-9+*'-]*){0,4})[ \t]+"
    r"(?:handles?|supports?|accepts?|works?|operates?|applies?)\b"
    r"(?P<context>[^.!?;]{0,120})",
    re.IGNORECASE,
)

_ALTERNATIVE_PREDICATE_SCAFFOLD = frozenset(
    {
        "cannot",
        "can't",
        "did",
        "didn't",
        "do",
        "does",
        "doesn't",
        "never",
        "no",
        "not",
        "won't",
    }
)
_ALTERNATIVE_EXPLICIT_RELATION_RE = re.compile(
    r"\b(?:alternative|instead|replacement|replaces?|switch(?:es|ed)?\s+to)\b",
    re.IGNORECASE,
)
_ALTERNATIVE_CONDITION_RE = re.compile(
    r"\b(?:when|if)\b(?P<condition>[^.!?;]+)",
    re.IGNORECASE,
)
_GENERIC_ALTERNATIVE_TOKENS = frozenset(
    {
        "algorithm",
        "another",
        "approach",
        "alternative",
        "answer",
        "care",
        "caution",
        "different",
        "generic",
        "instead",
        "method",
        "other",
        "option",
        "replacement",
        "something",
        "solution",
        "technique",
        "the",
        "safe",
        "safer",
        "appropriate",
        "better",
        "capable",
        "more",
        "reliable",
        "resilient",
        "robust",
        "suitable",
    }
)
_QUALIFIED_COMPLEXITY_REQUEST_RE = re.compile(
    r"\b(?:time|space|runtime|memory|computational|algorithmic)\s+"
    r"complexit(?:y|ies)\b",
    re.IGNORECASE,
)
_PLAIN_COMPLEXITY_REQUEST_RE = re.compile(r"\bcomplexit(?:y|ies)\b", re.IGNORECASE)
_COMPUTATIONAL_CONTEXT_RE = re.compile(
    r"\b(?:algorithm|array|code|computation|data\s+structure|edge|graph|heap|"
    r"input\s+size|queue|runtime|sort|vertex)\w*\b",
    re.IGNORECASE,
)
_ASYMPTOTIC_NOTATION_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:O|Θ|Ω)\s*\([^\n)]{1,120}(?:\)[^\n)]{0,80})?\)",
    re.IGNORECASE,
)
_NAMED_COMPLEXITY_RE = re.compile(
    r"(?:"
    r"\b(?:time|space|runtime|memory|complexity|work|operations?|steps?)\b"
    r"[^.!?;]{0,48}"
    r"\b(?:constant|linear|logarithmic|quadratic|cubic|polynomial|"
    r"exponential|factorial|amortized|linearly|logarithmically|quadratically|"
    r"cubically|polynomially|exponentially|factorially)\b"
    r"|\b(?:constant|linear|logarithmic|quadratic|cubic|polynomial|"
    r"exponential|factorial|amortized)\s+(?:time|space|runtime|memory)\b"
    r")",
    re.IGNORECASE,
)
_SYMBOLIC_OPERATION_COUNT_RE = re.compile(
    r"\b(?:[A-Za-z]\s+log\s+[A-Za-z]|[A-Za-z]\s*(?:\^|\*\*)\s*\d+|"
    r"[A-Za-z]\s+(?:squared|cubed))\b[^.!?;]{0,32}"
    r"\b(?:operations?|steps?|work)\b",
    re.IGNORECASE,
)
_SCALING_RELATION_RE = re.compile(
    r"\b(?:runtime|memory|operations?|steps?|work|time|space)\b[^.!?;]{0,48}"
    r"\b(?:grows?|scales?|increases?)\b[^.!?;]{0,48}"
    r"\bin\s+(?:direct|inverse)?\s*proportion\s+to\b",
    re.IGNORECASE,
)
_RATE_VARIABLE_RE = re.compile(
    r"\b(?:with|as|in|per|over|against|according\s+to|relative\s+to|"
    r"depending\s+on|given)\b(?P<variable>[^.!?;]{1,80})",
    re.IGNORECASE,
)
_CHANGING_SUBJECT_RE = re.compile(
    r"\b(?:when|while)\b(?P<variable>[^.!?;]{1,80})\b"
    r"(?:expands?|grows?|increases?|changes?|varies?|shrinks?|decreases?)\b",
    re.IGNORECASE,
)
_EXTENT_MARKER_RE = re.compile(
    r"\b(?:size|length|count|number|cardinality|dimension|volume)\b",
    re.IGNORECASE,
)
_COMPUTATIONAL_EXTENT_RE = re.compile(
    r"(?:"
    r"\b(?:input|problem|data)\s+(?:size|length|count|cardinality|dimension|volume)\b"
    r"|\b(?:set|sequence|list|array|graph|tree|heap|queue|record|item|element|"
    r"vertex|edge|token|sample|batch|request)s?\s+"
    r"(?:size|length|count|cardinality|dimension|volume)\b"
    r"|\bnumber\s+of\s+(?:records?|items?|elements?|vertices|edges|tokens?|"
    r"samples?|requests?)\b"
    r"|(?<![A-Za-z0-9_])(?:n|v|e)(?![A-Za-z0-9_])"
    r")",
    re.IGNORECASE,
)
# A modifier at the head of a phrase modifies the word after it: "faster
# algorithm", "more efficient approach". Read alone, the suffix rule took
# "answer", "earlier" and "five" for modifiers (formed constraint: a token
# is not a decision), so the pattern asks for the word it would modify.
_QUALITATIVE_MODIFIER_RE = re.compile(
    r"(?:"
    r"\b(?:more|less|most|least)\b"
    r"|[A-Za-z]+(?:able|ible|ful|less|ous|ive|ent|ant|ed|er|est)\b"
    r")(?=\s+[A-Za-z])",
    re.IGNORECASE,
)
_NAMED_ENUMERATION_RE = re.compile(
    r"\b(?:vertices|nodes|items|options|cases|stages|phases)\s+"
    r"(?P<items>[A-Z0-9][A-Z0-9_-]*(?:\s*,\s*[A-Z0-9][A-Z0-9_-]*){1,15})",
)
_NUMBERED_ANSWER_SECTION_RE = re.compile(
    # A section marker starts at a token boundary.  Punctuation is not enough:
    # ``C-D:5. next`` is a weighted edge followed by prose, not answer item 5.
    # Whitespace still admits compact inline lists (``1. ... 2. ...``) and an
    # optional opening parenthesis admits Markdown headings such as ``## (2)``.
    # The existing exponent case remains excluded for the same structural
    # reason.
    r"(?<!\S)(?:\(\s*)?(?P<number>\d{1,2})\s*[.)]\s+"
)
_GRAPH_EDGE_RE = re.compile(
    r"(?:"
    r"\(\s*[A-Z]\s*[,\-]\s*[A-Z]\s*\)"
    r"|\(\s*[A-Z]{2}\s*\)"
    r"|\b[A-Z]\s*(?:->|→|--?|–|—|\bto\b)\s*[A-Z]\b"
    # A Markdown table separates the endpoint pair and weight with a cell
    # boundary (``| A-B | 4 |``).  That is the same structured edge witness as
    # ``A-B: 4``; dropping it made a five-row table count as zero edges.
    r")\s*(?:(?::|=|\(|\[)\s*|\|\s*)?-?\d+(?:\.\d+)?",
    re.IGNORECASE,
)

# Surface forms that prove the same side of a requested distinction.  These
# are deliberately narrow semantic families, not a general synonym table.
# The important case is epistemic provenance: saying the word ``state`` does
# not satisfy "distinguish what you know from what you can only infer".
_COVERAGE_EQUIVALENCE = {
    # Natural check-ins commonly restate one intent twice: "Are you okay?
    # Feeling fine?" is not two independent tasks.  Collapsing these surface
    # forms into one semantic side lets concise direct answers satisfy the
    # request without disabling coverage for genuinely compound turns.
    "okay": "self_condition",
    "fine": "self_condition",
    "feel": "self_condition",
    "feeling": "self_condition",
    "steady": "self_condition",
    "condition": "self_condition",
    "know": "epistemic_known",
    "known": "epistemic_known",
    "knowing": "epistemic_known",
    "observe": "epistemic_known",
    "observed": "epistemic_known",
    "observation": "epistemic_known",
    "observations": "epistemic_known",
    "measure": "epistemic_known",
    "measured": "epistemic_known",
    "measurement": "epistemic_known",
    "measurements": "epistemic_known",
    "confirmed": "epistemic_known",
    "direct": "epistemic_known",
    "directly": "epistemic_known",
    "evidence": "epistemic_known",
    "infer": "epistemic_inferred",
    "inferred": "epistemic_inferred",
    "inference": "epistemic_inferred",
    "inferences": "epistemic_inferred",
    "inferential": "epistemic_inferred",
    "inferentially": "epistemic_inferred",
    "estimate": "epistemic_inferred",
    "estimated": "epistemic_inferred",
    "apparently": "epistemic_inferred",
    "likely": "epistemic_inferred",
    "presumably": "epistemic_inferred",
    "probably": "epistemic_inferred",
    "perhaps": "epistemic_inferred",
    "maybe": "epistemic_inferred",
    "seem": "epistemic_inferred",
    "seems": "epistemic_inferred",
    "seemed": "epistemic_inferred",
    "uncertain": "epistemic_inferred",
    "failed": "failure",
    "fails": "failure",
    "failing": "failure",
    "weighted": "weight",
    "weights": "weight",
    "instead": "alternative",
}

_EPISTEMIC_SIDES = frozenset({"epistemic_known", "epistemic_inferred"})
_CLAUSE_BOUNDARY_RE = re.compile(r"(?:[.!?;]+|\n+)")
_DIRECT_ASSERTION_RE = re.compile(
    r"\b(?:"
    r"i(?:'m|\s+am|\s+have|\s+feel|\s+see|\s+observe|\s+remember|"
    r"\s+can|\s+cannot|\s+do|\s+don't)|"
    r"my\s+[a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,3}\s+"
    r"(?:is|are|was|were|has|had|feels?|remains?|ended)|"
    r"(?:the|this|that|these|those)\s+[a-z][a-z'-]*"
    r"(?:\s+[a-z][a-z'-]*){0,4}\s+"
    r"(?:is|are|was|were|has|have|shows?|reads?|reports?|contains?|remains?|ended)"
    r")\b",
    re.IGNORECASE,
)


def coverage_tokens(text: Any) -> set[str]:
    """Return distinctive words that can prove an ask was engaged."""

    words = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", str(text or "").lower())
    tokens: set[str] = set()
    for word in words:
        candidates = (word, *word.split("-")) if "-" in word else (word,)
        for candidate in candidates:
            stem = candidate.split("'", 1)[0]
            if candidate in _COVERAGE_STOPWORDS or stem in _COVERAGE_STOPWORDS:
                continue
            if len(stem) <= 2:
                continue
            tokens.add(_COVERAGE_EQUIVALENCE.get(stem, stem))
    return tokens


def _epistemic_partition_is_covered(body: Any) -> bool:
    """Return whether prose separates asserted evidence from inference.

    A direct assertion is not automatically synonymous with knowledge. It is
    admitted here only as one side of an explicit epistemic partition and only
    when another substantive clause marks itself as inference. This recognizes
    natural discourse such as ``I am steady. Inferentially, that may persist``
    without accepting a wholly speculative answer or requiring magic words.
    """

    direct_witness = False
    inferred_witness = False
    for raw_clause in _CLAUSE_BOUNDARY_RE.split(str(body or "")):
        clause = raw_clause.strip()
        words = re.findall(r"[A-Za-z][A-Za-z'-]{1,}", clause)
        if len(words) < 4:
            continue
        tokens = coverage_tokens(clause)
        if "epistemic_inferred" in tokens:
            inferred_witness = True
            continue
        if "epistemic_known" in tokens or _DIRECT_ASSERTION_RE.search(clause):
            direct_witness = True
    return direct_witness and inferred_witness


def requested_epistemic_partition_is_covered(request: Any, body: Any) -> bool:
    """Return whether a requested known/inferred distinction has both sides."""

    subjects = relational_request.compared_subjects(request)
    if subjects is None:
        return True
    left = coverage_tokens(" ".join(subjects[0]))
    right = coverage_tokens(" ".join(subjects[1]))
    if (left | right) != _EPISTEMIC_SIDES or left == right:
        return True
    return _epistemic_partition_is_covered(body)


def complete_epistemic_partition_from_evidence(
    request: Any,
    body: Any,
    evidence_body: Any,
) -> str:
    """Append only missing epistemic witnesses from an authoritative answer.

    This is a semantic merge, not a model instruction or a regenerated reply.
    It is deliberately usable only when the evidence answer itself proves both
    sides of the requested distinction.  A model-authored direct answer is
    retained; the smallest evidence clauses needed to satisfy the omitted
    known/inferred predicate are appended in their original wording.
    """

    draft = str(body or "").strip()
    evidence = str(evidence_body or "").strip()
    if requested_epistemic_partition_is_covered(request, draft):
        return draft
    if not draft or not evidence:
        return draft
    if not requested_epistemic_partition_is_covered(request, evidence):
        return draft

    draft_tokens = coverage_tokens(draft)
    needed = set(_EPISTEMIC_SIDES - draft_tokens)
    evidence_clauses = [
        clause.strip()
        for clause in _CLAUSE_BOUNDARY_RE.split(evidence)
        if clause.strip()
    ]
    explicit: dict[str, str] = {}
    fallback_known = ""
    for clause in evidence_clauses:
        explicit_sides = coverage_tokens(clause) & _EPISTEMIC_SIDES
        for side in explicit_sides:
            explicit.setdefault(side, clause)
        if not fallback_known and _DIRECT_ASSERTION_RE.search(clause):
            fallback_known = clause

    additions: list[str] = []
    for side in ("epistemic_known", "epistemic_inferred"):
        if side not in needed:
            continue
        clause = explicit.get(side) or (
            fallback_known if side == "epistemic_known" else ""
        )
        if not clause:
            continue
        additions.append(clause.rstrip(".!?; ") + ".")
        needed.remove(side)
    if needed:
        return draft
    merged = " ".join((draft, *additions)).strip()
    return (
        merged
        if requested_epistemic_partition_is_covered(request, merged)
        else draft
    )


def _relation_sides_are_covered(
    segment: Any,
    body: Any,
    answered: set[str],
) -> bool | None:
    """Return whether both sides of an explicit relation were addressed.

    ``None`` means the segment is not an explicit compare/contrast request.
    A relation is stronger than ordinary lexical engagement: each named side
    needs its own witness in the answer.  Otherwise one shared context word
    can make a reply look complete while the requested distinction is absent.
    """

    subjects = relational_request.compared_subjects(segment)
    if subjects is None:
        return None
    left = coverage_tokens(" ".join(subjects[0]))
    right = coverage_tokens(" ".join(subjects[1]))
    if not left or not right:
        return None
    if (left | right) == _EPISTEMIC_SIDES and left != right:
        return _epistemic_partition_is_covered(body)
    return bool(left & answered) and bool(right & answered)


def _count_value(raw: Any) -> int | None:
    text = str(raw or "").strip().lower()
    if text.isdigit():
        return int(text)
    return _NUMBER_WORDS.get(text)


def _numbered_answer_sections(body: Any) -> dict[int, str]:
    """Return numbered response bodies without confusing exponents for items."""

    text = str(body or "")
    fenced_spans = _markdown_fence_spans(text)
    matches = [
        match
        for match in _NUMBERED_ANSWER_SECTION_RE.finditer(text)
        if not _offset_is_inside_markdown_fence(fenced_spans, match.start())
    ]
    # When an answer uses numbered Markdown headings, those headings are the
    # strongest available section boundary.  Numbered pseudocode inside the
    # section can otherwise become the first observed ``3``/``4``/``5`` and
    # steal the identity of later answer sections.  Prefer the authored
    # headings as one structural family; retain the compact-list fallback for
    # answers that do not use headings.
    heading_matches = [
        match for match in matches if _numbered_match_is_markdown_heading(text, match)
    ]
    if len({int(match.group("number")) for match in heading_matches}) >= 2:
        matches = heading_matches
    if len(matches) < 2:
        return {}
    sections: dict[int, str] = {}
    for index, match in enumerate(matches):
        number = int(match.group("number"))
        if number in sections:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        sections[number] = text[match.end() : end].strip()
    return sections


@dataclass(frozen=True)
class MarkdownFence:
    """One source-aligned fenced Markdown block."""

    start: int
    end: int
    body_start: int
    body_end: int
    marker: str
    info: str
    body: str
    closed: bool

    @property
    def language(self) -> str:
        info = self.info.strip().lower()
        return info.split(maxsplit=1)[0] if info else ""


_MARKDOWN_FENCE_LINE_RE = re.compile(
    r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})(?P<info>[^\r\n]*)"
)


def markdown_fences(text: Any) -> tuple[MarkdownFence, ...]:
    """Parse fenced Markdown once for all semantic consumers.

    Backticks, tildes, longer closing fences, indentation, and unclosed blocks
    share one source-span contract. A closing line contains only the matching
    marker and whitespace; a fence-shaped line with text is content.
    """

    source = str(text or "")
    fences: list[MarkdownFence] = []
    opening: tuple[int, int, str, str] | None = None
    offset = 0
    for line in source.splitlines(keepends=True):
        marker_match = _MARKDOWN_FENCE_LINE_RE.match(line)
        if opening is None:
            if marker_match is not None:
                marker = marker_match.group("fence")
                opening = (
                    offset,
                    offset + len(line),
                    marker,
                    str(marker_match.group("info") or "").strip(),
                )
        else:
            start, body_start, marker, info = opening
            close_re = re.compile(
                rf"^[ \t]{{0,3}}{re.escape(marker[0])}{{{len(marker)},}}[ \t]*(?:\r?\n)?$"
            )
            if close_re.fullmatch(line):
                fences.append(
                    MarkdownFence(
                        start=start,
                        end=offset + len(line),
                        body_start=body_start,
                        body_end=offset,
                        marker=marker,
                        info=info,
                        body=source[body_start:offset],
                        closed=True,
                    )
                )
                opening = None
        offset += len(line)
    if opening is not None:
        start, body_start, marker, info = opening
        fences.append(
            MarkdownFence(
                start=start,
                end=len(source),
                body_start=body_start,
                body_end=len(source),
                marker=marker,
                info=info,
                body=source[body_start:],
                closed=False,
            )
        )
    return tuple(fences)


def protected_reply_material(
    text: str, *, quote_overlap: bool = False,
) -> Callable[[int, int], bool]:
    """Return a span check for supplied code or complete quotations.

    A whole claim can contain a quotation. An edit must preserve every byte
    inside it, including when the quotation is only part of the matched span.
    """
    from core.language.typography import quotation_spans

    fences = markdown_fences(text)
    visible = text
    for fence in reversed(fences):
        visible = visible[:fence.start] + " " * (fence.end - fence.start) + visible[fence.end:]
    quotes = quotation_spans(visible)

    def protected(start: int, end: int) -> bool:
        return (any(fence.start < end and start < fence.end for fence in fences)
                or any((low < end and start < high) if quote_overlap else (low <= start and end <= high)
                       for low, high in quotes))

    return protected


def _markdown_fence_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return byte-aligned spans occupied by fenced Markdown code blocks."""

    return tuple((fence.start, fence.end) for fence in markdown_fences(text))


def _offset_is_inside_markdown_fence(
    spans: tuple[tuple[int, int], ...], offset: int
) -> bool:
    return any(start <= offset < end for start, end in spans)


def _numbered_match_is_markdown_heading(text: str, match: re.Match[str]) -> bool:
    line_start = text.rfind("\n", 0, match.start()) + 1
    prefix = text[line_start : match.start()]
    return bool(re.fullmatch(r"[ \t]{0,3}#{1,6}[ \t]*", prefix))


def merge_numbered_answer_section(
    body: Any,
    number: int,
    completion: Any,
) -> str:
    """Compose model-authored text into one numbered answer section.

    A generation can stop after opening the section it has not finished.  An
    append-only retry must then extend that section rather than add a duplicate
    marker: the coverage reader deliberately treats the first marker as the
    authoritative structural position.  If the marker is absent, insert it
    before the next higher numbered section so the user's order is preserved.
    """

    text = str(body or "").rstrip()
    tail = str(completion or "").strip()
    try:
        target = int(number)
    except (TypeError, ValueError, OverflowError):
        return text
    if target <= 0 or not tail:
        return text

    matches = list(_NUMBERED_ANSWER_SECTION_RE.finditer(text))
    for index, match in enumerate(matches):
        if int(match.group("number")) != target:
            continue
        section_end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(text)
        )
        section_body = text[match.end() : section_end].rstrip()
        addition = f"{section_body}\n\n{tail}" if section_body else tail
        return f"{text[:match.end()]}{addition}{text[section_end:]}".rstrip()

    marker = f"{target}. {tail}"
    for match in matches:
        if int(match.group("number")) > target:
            prefix = text[: match.start()].rstrip()
            suffix = text[match.start() :].lstrip()
            return f"{prefix}\n\n{marker}\n\n{suffix}".strip()
    if not text:
        return marker
    return f"{text}\n\n{marker}"


def _semantic_group_is_covered(group: set[str], body: Any) -> bool:
    """Require every distinctive term in one explicitly named obligation."""

    if not group:
        return True
    return group <= coverage_tokens(body)


def _alternative_candidate_tokens(candidate: Any) -> set[str]:
    """Return the substantive name carried by a replacement-method witness."""

    return {
        token
        for token in coverage_tokens(candidate)
        if token not in _GENERIC_ALTERNATIVE_TOKENS
    }


def _concept_tokens(text: Any) -> set[str]:
    """Normalize light inflection without introducing a domain ontology."""

    normalized: set[str] = set()
    for token in coverage_tokens(text):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("es") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        normalized.add(token)
    return normalized


def _computational_complexity_requested(segment: Any) -> bool:
    text = str(segment or "")
    if _QUALIFIED_COMPLEXITY_REQUEST_RE.search(text):
        return True
    return bool(
        _PLAIN_COMPLEXITY_REQUEST_RE.search(text)
        and _COMPUTATIONAL_CONTEXT_RE.search(text)
    )


def _candidate_is_substantive(candidate: Any) -> bool:
    raw = str(candidate or "").strip()
    tokens = _alternative_candidate_tokens(raw)
    if not tokens:
        return False
    if tokens <= {
        "care",
        "caution",
        "different",
        "other",
        "something",
    }:
        return False
    # An adjective plus a generic method class does not identify a replacement.
    # The grammatical shape admits named and symbolic candidates and concrete
    # noun compounds without an approved-algorithm registry.
    words = re.findall(r"[A-Za-z][A-Za-z0-9+*'-]*", raw)
    while words and words[-1].casefold() in {
        "instead",
        "alternative",
        "replacement",
    }:
        words.pop()
    if not words:
        return False
    # A negative capability clause is not the name of a replacement. Regex
    # backtracking can otherwise reinterpret "Dijkstra's algorithm does not
    # work" as candidate="Dijkstra's algorithm does not", predicate="work".
    # Keep this grammar-level: it rejects auxiliary/negation scaffolding
    # without maintaining a registry of valid algorithms or tools.
    if {word.casefold() for word in words} & _ALTERNATIVE_PREDICATE_SCAFFOLD:
        return False
    has_identity_shape = any(
        any(char.isupper() or char.isdigit() for char in word) or "-" in word
        for word in words
    )
    if has_identity_shape:
        return True
    if len(words) >= 2 and _QUALITATIVE_MODIFIER_RE.match(" ".join(words[:2])):
        return False
    # Lowercase candidates need positive structural identity. Three-token names
    # carry enough internal structure to distinguish them from adjective-plus-
    # category advice. Short names need a symbol, capitalization, or hyphen.
    if len(words) >= 3:
        return True
    return False


def _computational_complexity_is_covered(body: Any) -> bool:
    """Require a quantitative growth witness tied to problem size."""

    text = str(body or "")
    if _ASYMPTOTIC_NOTATION_RE.search(text) or _SYMBOLIC_OPERATION_COUNT_RE.search(text):
        return True
    for clause in _CLAUSE_BOUNDARY_RE.split(text):
        if not clause.strip():
            continue
        has_rate = _NAMED_COMPLEXITY_RE.search(clause)
        has_proportion = _SCALING_RELATION_RE.search(clause)
        if has_rate is None and has_proportion is None:
            continue
        explicit_variable = _RATE_VARIABLE_RE.search(clause)
        changing_subject = _CHANGING_SUBJECT_RE.search(clause)
        variable = explicit_variable or changing_subject
        if variable is None:
            return True
        variable_text = variable.group("variable")
        if _COMPUTATIONAL_EXTENT_RE.search(variable_text):
            return True
        if (
            changing_subject is None
            and has_proportion is None
            and _EXTENT_MARKER_RE.search(variable_text) is None
        ):
            # "quadratic with an array" names the implementation, while
            # "quadratic in font size" names a non-computational variable.
            return True
    return False


def _alternative_is_covered(segment: Any, body: Any) -> bool | None:
    """Require an actual replacement method when the request asks for one.

    A bare occurrence of ``algorithm`` or ``use`` is not an answer to "what
    should be used instead?".  The response must bind the replacement relation
    to a substantive candidate (for example ``use Bellman-Ford`` or
    ``breadth-first search is the alternative``).  This is domain-neutral: the
    candidate is extracted from the response rather than looked up in a table
    of known algorithms.
    """

    request = str(segment or "")
    if _ALTERNATIVE_REQUEST_RE.search(request) is None:
        return None
    response = str(body or "")
    condition = _ALTERNATIVE_CONDITION_RE.search(request)
    condition_tokens = (
        _concept_tokens(condition.group("condition")) if condition is not None else set()
    )

    if _ALTERNATIVE_EXPLICIT_RELATION_RE.search(response):
        for pattern in (
            _ALTERNATIVE_ACTION_RE,
            _ALTERNATIVE_NOMINAL_RE,
            _ALTERNATIVE_REVERSE_NOMINAL_RE,
            _ALTERNATIVE_LABEL_RE,
        ):
            for match in pattern.finditer(response):
                candidate = match.group("candidate")
                if _candidate_is_substantive(candidate):
                    return True

    for match in _ALTERNATIVE_CAPABILITY_RE.finditer(response):
        if not _candidate_is_substantive(match.group("candidate")):
            continue
        if not condition_tokens:
            return True
        if condition_tokens & _concept_tokens(match.group("context")):
            return True
    return False


def _measured_quantity(lower: int | str, unit: str, upper: str | None = None) -> QuantityBounds:
    from core.reasoning.computational_knowledge import QuantityBounds

    try:
        return QuantityBounds.of(lower, upper, unit=unit)
    except ValueError:
        if len(unit) <= 3 or not unit.endswith("s"):
            raise
        return QuantityBounds.of(lower, upper, unit=unit[:-1])


def _addresses_measured_minimum(request: re.Match[str], minimum: int, body: str) -> bool:
    """Recognize a threshold comparison or an interval that answers a threshold question.

    Coverage measures what the reply addresses. Correctness of its measured
    values and stated conclusion requires the separate computation receipt.
    """
    label = request["label"].split()[0]
    end_of_unit = request.start("label") + len(label)
    if request.string[end_of_unit:].lstrip().startswith(("/", "*", "^", "·", "²", "³")):
        return False
    try:
        target = _measured_quantity(minimum, label)
    except ValueError:
        return False
    if target.dimension.dimensionless:
        return False
    intervals = set()
    if request.string.rstrip().endswith("?"):
        for form in _MEASURED_INTERVAL_FORMS:
            for match in form.finditer(body):
                try:
                    interval = _measured_quantity(match["lower"], match["unit"], match["upper"])
                except (ValueError, ZeroDivisionError):
                    continue
                if interval.dimension == target.dimension:
                    intervals.add(interval)
    declared_minima = {match.start("count") for match in _MINIMUM_QUANTITY_RE.finditer(body)}
    for match in _MEASURED_POINT.finditer(body):
        try:
            value = match["value"].casefold()
            measured = _measured_quantity(_NUMBER_WORDS.get(value, value), match["unit"])
        except (ValueError, ZeroDivisionError):
            continue
        if measured != target:
            continue
        prefix = body[:match.start()].rstrip()
        if prefix.endswith((">=", "≥")) or match.start() in declared_minima:
            return True
        if len(intervals) == 1:
            return True
    return False


def _minimum_quantity_is_covered(segment: Any, body: Any) -> bool | None:
    """Prove a requested minimum from an explicit or structured witness.

    This does not infer that mentioning a plural noun satisfies a cardinality.
    Domain readers can supply exact structured counts; graph edges are the first
    such reader because their endpoint/weight syntax is independently parsable.
    ``None`` means no minimum quantity was requested, or one of things that
    nothing here can count. Until 25 December 2026 those were told short: a
    whole reply was asked four more times for ten words of a kind, because
    nowhere did it say that it held ten.
    """

    request = _MINIMUM_QUANTITY_RE.search(str(segment or ""))
    if request is None:
        return None
    minimum = _count_value(request.group("count"))
    if minimum is None:
        return None
    if _addresses_measured_minimum(request, minimum, str(body or "")):
        return True
    label_tokens = coverage_tokens(request.group("label"))
    label_head = next(reversed(sorted(label_tokens, key=len)), "")
    text = str(body or "")

    explicit = re.compile(
        rf"\b(?P<count>{_COUNT_TOKEN})\s+"
        rf"(?:[A-Za-z][A-Za-z'-]*\s+){{0,2}}{re.escape(label_head)}(?:s|es)?\b",
        re.IGNORECASE,
    ) if label_head else None
    if explicit is not None:
        for match in explicit.finditer(text):
            value = _count_value(match.group("count"))
            if value is not None and value >= minimum:
                return True

    if "edge" in label_tokens or "edges" in str(request.group("label")).lower():
        unique_edges = {match.group(0).casefold() for match in _GRAPH_EDGE_RE.finditer(text)}
        return len(unique_edges) >= minimum
    return False if _is_a_measure(request.group("label")) else None


def _is_a_measure(label: str) -> bool:
    """Whether what a number is asked of is a unit, whose amounts can be read in a reply."""
    try:
        return not _measured_quantity(1, label.split()[0]).dimension.dimensionless
    except ValueError:
        return False


def _strong_segment_obligations_are_covered(segment: Any, body: Any) -> bool:
    """Check constraints whose semantics are stronger than lexical overlap."""

    text = str(segment or "")
    quantity = _minimum_quantity_is_covered(text, body)
    if quantity is False:
        return False

    if _computational_complexity_requested(text) and not _computational_complexity_is_covered(
        body
    ):
        return False

    alternative = _alternative_is_covered(text, body)
    if alternative is False:
        return False

    both = _BOTH_SIDES_RE.search(text)
    if both is not None:
        left = coverage_tokens(both.group("left"))
        right = coverage_tokens(both.group("right"))
        if not (
            _semantic_group_is_covered(left, body)
            and _semantic_group_is_covered(right, body)
        ):
            return False

    shared_head = _SHARED_HEAD_PAIR_RE.search(text)
    if shared_head is not None:
        left = coverage_tokens(shared_head.group("left"))
        right = coverage_tokens(shared_head.group("right"))
        if not (
            _semantic_group_is_covered(left, body)
            and _semantic_group_is_covered(right, body)
        ):
            return False

    if _CORRECT_ALTERNATIVE_RE.search(text) and alternative is not True:
        return False

    enumeration = _NAMED_ENUMERATION_RE.search(text)
    if enumeration is not None:
        requested = [item.strip() for item in enumeration.group("items").split(",")]
        answer_text = str(body or "")
        if any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(item)}(?![A-Za-z0-9_])", answer_text)
            is None
            for item in requested
        ):
            return False
    return True


_ASKS_TO_READ_RE = re.compile(
    r"^\s*(?:please\s+)?(?:read|open|look\s+at|check|inspect|go\s+through|"
    r"take\s+a\s+look\s+at)\b(?:\s+(?:the|this|that|my|your))?\s*(?:file\s+)?"
    r"(?P<name>[\w./~-]+)",
    re.IGNORECASE,
)


def _what_the_turn_read() -> tuple[str, ...]:
    """The objects of this turn's read receipts, by basename, or ()."""
    try:
        from core.conversation.surface_disposition import turn_tool_receipts

        receipts = turn_tool_receipts()
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return ()
    read: list[str] = []
    for receipt in receipts:
        if not isinstance(receipt, dict) or not receipt.get("ok"):
            continue
        if str(receipt.get("action") or "") != "read":
            continue
        if not str(receipt.get("observed_content") or "").strip():
            continue
        ref = str(receipt.get("object_ref") or "").strip()
        if ref:
            read.append(ref.rstrip("/").rsplit("/", 1)[-1].lower())
    return tuple(read)


def _asks_for_a_read_the_turn_made(segment: str, read: tuple[str, ...]) -> bool:
    """Whether ``segment`` is an instruction to read something the turn read."""
    match = _ASKS_TO_READ_RE.match(str(segment or ""))
    if match is None:
        return False
    name = match.group("name").rstrip(".,;:").rsplit("/", 1)[-1].lower()
    return bool(name) and name in read


def _a_clause_for_every_part(body: Any, parts: int) -> bool:
    """Whether the reply says as many things as the question asked for.

    For a question about what the PERSON said, the answer's words come from
    what they said — which this gate has never seen, so word overlap can only
    be wrong. What it can see is whether the reply says more than one thing.
    LIVE 2026-09-20: "Payment service retry logic, this week. And short,
    concrete answers — got it pinned." answers both parts and shares no word
    with either question segment.

    A clause counts when it carries at least two content words, so an
    attribution the generator never finished — "And you want" — is not a
    second answer.
    """
    if parts < 2:
        return False
    clauses = [
        clause
        for clause in re.split(r"(?<=[.!?;])\s+|\s+—\s+|\n+", str(body or ""))
        if len(coverage_tokens(clause)) >= 2
    ]
    return len(clauses) >= parts


#: "I cannot" as the whole of a reply. The verbs are first-person and
#: negated; the second pattern is what turns a decline into a partial answer,
#: because "I can't open that, but here are three others" IS three things.
_DECLINES_ENTIRELY_RE = re.compile(
    # About ABILITY or ACCESS, not about anything she happens to negate.
    # A bare "I don't" is not a decline: "I don't have anything to do" is
    # content, and matching it skipped a coverage check that was right.
    r"\bI\s+(?:can\s?not|can'?t|am\s+not\s+able\s+to)\b"
    r"|\bI\s+(?:do\s+not|don'?t)\s+have\s+(?:access|a\s+way|any\s+way|"
    r"the\s+ability)\b"
    r"|\bI\s+have\s+no\s+(?:access|way|means)\b",
    re.IGNORECASE,
)
_OFFERS_SOMETHING_INSTEAD_RE = re.compile(
    r"\b(?:but|however|instead|although|though|here(?:'s| is| are))\b",
    re.IGNORECASE,
)


def declines_the_whole_request(body: Any) -> bool:
    """Whether the reply's substance is that she cannot do what was asked.

    LIVE, 2026-09-21. Asked "What files are in the current working directory
    of the process you are running in? Name three." she answered "I don't
    have access to the current working directory of the process I'm running
    in" — true, complete, and the only honest answer available. This gate
    read the request as two parts, found "Name three." unengaged, and the
    repair loop rejected the draft six times until the error boundary raised
    ``Foreground conversation lane produced only unsafe drafts`` and the
    person got nothing at all.

    You cannot name three of a thing you have just said you cannot see. A
    reply that declines the request AS A WHOLE has answered every part of
    it, and the parts are not separately checkable.

    Whole is the load-bearing word. A decline followed by content — "I can't
    open that one, but here are three others" — is a partial answer, and so
    is a decline with a list in it. Both keep the per-part check.
    """

    text = str(body or "").strip()
    if not text or not _DECLINES_ENTIRELY_RE.search(text):
        return False
    if _OFFERS_SOMETHING_INSTEAD_RE.search(text):
        return False
    # The same marker this module already counts an enumerated answer by.
    if len(re.findall(r"(?:^|\n|\s)\d+\s*[.)]", text)) >= 2:
        return False
    if len(re.findall(r"(?:^|\n)\s*[-*\u2022]\s+", text)) >= 2:
        return False
    return True


def unanswered_question_parts(
    body: Any, contract: object | None, *, checked_parts: frozenset[str] = frozenset(),
) -> list[str]:
    """Return substantive asks a reply never engages with at all.

    This intentionally fails open unless the upstream prompt-shape contract
    already classified the turn as requiring single-reply coverage. A segment
    with one distinctive word needs a positive semantic miss as well as
    no overlap with the reply. The check catches a wholly dropped part without grading
    answer quality or punishing concise prose.
    """

    segments = tuple(getattr(contract, "question_segments", ()) or ())
    relational_segments = {
        index
        for index, segment in enumerate(segments)
        if relational_request.compared_subjects(segment)
    }
    if (
        not getattr(contract, "requires_single_reply_coverage", False)
        and not relational_segments
    ):
        return []
    if len(segments) < 2 and not relational_segments:
        return []

    # A reply that declines the whole request has engaged every part of it.
    if declines_the_whole_request(body):
        return []
    # So has the word, number, or yes or no a closed request asked for: "No" to
    # "would your answer be longer than 40 words? Answer yes or no" answers the
    # question, and the quoted question before it only framed it.
    if gives_the_answer_asked_for(getattr(contract, "closed_request", "") or " ".join(map(str, segments)), body):
        return []

    answered = coverage_tokens(body)
    numbered_sections = _numbered_answer_sections(body)
    numbered_markers = re.findall(r"(?:^|\n|\s)\d+\s*[.)]", str(body or ""))
    if len(numbered_markers) >= 2:
        answered.add("numbered")
    try:
        numbered_parts = max(0, int(getattr(contract, "numbered_parts", 0) or 0))
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        numbered_parts = 0
    numbered_start = max(0, len(segments) - numbered_parts)
    missed: list[str] = []
    done_this_turn = _what_the_turn_read()
    for index, segment in enumerate(segments):
        if segment in checked_parts or is_reply_shape_constraint_segment(segment) or only_says_how_to_write_it(str(segment)):
            continue
        # "Read the file CLAUDE.md" is covered by the reading, not by a
        # sentence about it. LIVE 2026-09-21: the reply quoted the rule the
        # second part asked for, this counted the first part unanswered
        # because the reply never said "I read the file", and the turn was
        # re-planned into four tool calls and a wrong answer.
        if done_this_turn and _asks_for_a_read_the_turn_made(segment, done_this_turn):
            continue
        numbered_section = index - numbered_start + 1
        local_body = str(body or "")
        local_answered = answered
        if numbered_parts >= 3 and index >= numbered_start and numbered_sections:
            local_body = numbered_sections.get(numbered_section, "")
            if not local_body:
                missed.append(str(segment))
                continue
            local_answered = coverage_tokens(local_body)
            # The parsed section marker is itself the structural witness for
            # "numbered". Requiring the section body to repeat that adjective
            # made a natural heading such as ``## (2) Pseudocode`` impossible
            # to satisfy even though the answer was visibly numbered.
            local_answered.add("numbered")
        if not _strong_segment_obligations_are_covered(segment, local_body):
            missed.append(str(segment))
            continue
        local_answered = set(local_answered)
        if (
            _computational_complexity_requested(segment)
            and _computational_complexity_is_covered(local_body)
        ):
            local_answered.add("complexity")
        if _alternative_is_covered(segment, local_body) is True:
            local_answered.add("alternative")
        relation_covered = _relation_sides_are_covered(
            segment, local_body, local_answered
        )
        if relation_covered is False:
            missed.append(str(segment))
            continue
        if relation_covered is True:
            continue
        # A question answered by a number is engaged by a number. "How long
        # until it is empty?" shares no word with "240 minutes", and a
        # correct answer to a word problem was rejected as an unanswered
        # part for that (LIVE 2026-09-19).
        if (threshold := _MINIMUM_QUANTITY_RE.search(segment)) is not None:
            minimum = _count_value(threshold["count"])
            if minimum is not None and _addresses_measured_minimum(threshold, minimum, local_body):
                local_answered.update(coverage_tokens(threshold["label"]))
        if asks_for_a_quantity(segment) and states_a_quantity(local_body):
            continue
        # And a question about what the PERSON said is engaged by saying what
        # they said. "what preference did I state?" is answered by "you want
        # answers short and concrete", which contains neither "preference"
        # nor "state" (LIVE 2026-09-20: a correct two-part recall rejected
        # four times, and the turn ended with nothing served). Likewise what SHE did is engaged by telling it.
        if asks_what_the_person_said(segment) and (
            recalls_what_the_person_said(local_body)
            or _a_clause_for_every_part(local_body, len(segments))
        ) or (asks_what_she_did(segment) and recounts_what_she_did(local_body)):
            continue
        # Measured on what was ASKED, not on how the answer was to be
        # presented. A segment that is a delivery instruction wearing a
        # question — "Answer directly in two sentences: what did I just ask you
        # to do?" — has all of its distinctive words in the instruction, so
        # coverage was demanding the reply mention its own format.
        asked = without_its_length(without_reply_shape_prefix(segment))
        wanted = coverage_tokens(asked)
        if len(wanted) < _MIN_COVERAGE_TOKENS:
            # A one-word focus can carry a whole ask. With so little text,
            # absence of overlap alone is never grounds for retry. Require
            # affirmative evidence that meaning was missed as well.
            if (
                wanted and not numbered_parts and str(segment).rstrip().endswith("?")
                and not wanted.intersection(local_answered)
                and not matching_word_forms(wanted, local_answered)
                and left_out(asked, local_body) is True
            ):
                missed.append(str(segment))
            continue
        overlap = wanted & local_answered
        if not overlap:
            overlap = matching_word_forms(wanted, local_answered)
        # Numbered multipart requests carry independent explicit obligations.
        # One shared context word cannot prove one of those obligations was
        # answered: "weights" in a graph example must not satisfy a later ask
        # about negative-weight failure. Ordinary short conversation keeps the
        # one-anchor rule so concise natural answers remain valid.
        required_anchors = (
            min(2, len(wanted))
            if numbered_parts >= 3 and index >= numbered_start
            else 1
        )
        if len(overlap) >= required_anchors:
            continue
        # A numbered part is told missing by its words. A question of a conversation is answered in other words more often
        # than in its own, so it is left out only where what the reply means leaves it out too.
        if not (numbered_parts and index >= numbered_start) and left_out(asked, local_body) is False:
            continue
        missed.append(str(segment))
    return missed


__all__ = [
    "complete_epistemic_partition_from_evidence",
    "coverage_tokens",
    "merge_numbered_answer_section",
    "requested_epistemic_partition_is_covered",
    "unanswered_question_parts",
]
