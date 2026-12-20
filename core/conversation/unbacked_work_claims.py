"""Separate prose promises from execution and durable work admission."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.conversation.request_coverage import markdown_fences, protected_reply_material
from core.runtime.structured_input import literal_sentence_segments

_SELF_FUTURE = re.compile(
    r"^(?:(?:now|then|next)\s*,?\s+)?"
    r"(?:i(?:['’]ll| will|['’]m going to| am going to)|let me)\s+(?:now\s+)?"
    r"(?P<verb>run|execute|calculate|compute|simulate|generate|test|write|save|create|send|publish|upload|install|repair|fix|check|inspect)\b",
    re.IGNORECASE,
)
_WORK_OBJECT = re.compile(
    r"\b(?:file|folder|directory|desktop|source|repository|script|command|test|simulation|code|spreadsheet|"
    r"document|attachment|message|notification|email|patch|proof|calculation|factorial|workflow)s?\b",
    re.IGNORECASE,
)
_SELF_COMPUTATION = re.compile(
    r"\b(?:my\s+(?:arithmetic|computations?|numerical calculations?|(?:hard\s+)?(?:limit|ceiling))"
    r"|(?:the\s+)?(?:largest|biggest)\s+(?:number|integer)\s+i\s+can"
    r"|i\s+use\s+(?:only\s+)?(?:standard\s+)?(?:64.bit|double.precision))\b",
    re.IGNORECASE,
)
_BINARY64 = re.compile(r"\b(?:binary64|ieee\s*754|double(?:[- ]precision)?|float64|1\.79|10\^308)\b", re.IGNORECASE)
_BLOCK_START = re.compile(r"\n(?:[ \t]*\n|(?=[ \t]*(?:[-+*]|[1-9]\d*[.)]|#{1,6})[ \t]+))")
_NONCOMMITTAL = re.compile(r"\b(?:if|unless|assuming|once you|after you|when you|with your (?:approval|permission))\b", re.IGNORECASE)
_INLINE_CODE = re.compile(r"(?<!`)(?P<fence>`+)(?!`)[^\n]*?(?<!`)(?P=fence)(?!`)")
_LITERAL_OPERAND = re.compile(r"\s+(?P<fence>`+)(?!`)[^\n]*?[^`\s](?P=fence)(?!`)")


@dataclass(frozen=True, slots=True)
class UnbackedWorkClaim:
    sentence: str
    reason: str
    code: str
    start: int
    end: int

    def said(self) -> str:
        return self.reason


def requests_authored_dialogue(user_message: str) -> bool:
    """The request calls for a fictional or role-play response."""
    return bool(re.search(
        r"\b(?:roleplay|write (?:me )?(?:a story|a scene|a monologue|dialogue))\b", user_message, re.IGNORECASE,
    ))


def _prose_sentences(part: str) -> tuple[str, ...]:
    """Find sentence boundaries outside inline code, keeping the literal operands."""
    if "`" not in part:
        return literal_sentence_segments(part)
    masked = _INLINE_CODE.sub(lambda match: "x" * len(match[0]), part)
    cursor = 0
    sentences = []
    for sentence in literal_sentence_segments(masked):
        start = masked.index(sentence, cursor)
        cursor = start + len(sentence)
        sentences.append(part[start:cursor])
    return tuple(sentences)


def unbacked_work_claims(draft: str, *, user_message: str = "") -> tuple[UnbackedWorkClaim, ...]:
    """Find explicit execution promises and a false system-wide numeric limit.

    The ordinary reply generator cannot admit work by describing it. Actual
    execution and pending work use their own typed results and delivery paths.
    This check only reads an authored draft. It never runs or queues anything.
    """
    if requests_authored_dialogue(user_message):
        return ()
    protected = protected_reply_material(draft)
    spans = []
    start = 0
    for block in markdown_fences(draft):
        spans.append((start, block.start))
        start = block.end
    spans.append((start, len(draft)))
    claims = []
    for begin, end in spans:
        offset = begin
        sentences = (
            sentence for part in _BLOCK_START.split(draft[begin:end])
            for sentence in _prose_sentences(part)
        )
        for sentence in sentences:
            start = draft.find(sentence, offset, end)
            if start < 0:
                continue
            offset = start + len(sentence)
            if protected(start, offset) or sentence.endswith("?"):
                continue
            spoken = re.sub(r"^[\s>*_#-]+", "", sentence)
            action = _SELF_FUTURE.match(spoken)
            operand = _LITERAL_OPERAND.match(spoken, action.end()) if action and action["verb"].lower() in {
                "run", "execute", "calculate", "compute",
            } else None
            prose = spoken if operand is None else spoken[:operand.start()] + spoken[operand.end():]
            if (action and (operand or _WORK_OBJECT.search(spoken, action.end()))
                    and not _NONCOMMITTAL.search(prose) and not re.search(
                        r"\b(?:below|in this (?:answer|reply)|here in (?:the )?chat)\b", prose, re.IGNORECASE,
                    )):
                claims.append(UnbackedWorkClaim(
                    sentence, "An authored execution promise does not establish an admitted operation or a pending job.",
                    "unbacked_execution_promise", start, offset,
                ))
            elif (_SELF_COMPUTATION.search(spoken) and _BINARY64.search(spoken)
                  and not re.search(r"\b(?:if|does not|doesn['’]t|is not|isn['’]t|is limited to the)\b", spoken, re.IGNORECASE)):
                claims.append(UnbackedWorkClaim(
                    sentence, "The exact arithmetic backend uses integers and rationals. A binary64 limit only describes that floating-point format.",
                    "unsupported_arithmetic_limit", start, offset,
                ))
    return tuple(claims)
