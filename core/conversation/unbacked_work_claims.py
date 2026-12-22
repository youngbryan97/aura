"""Separate prose promises from execution and durable work admission."""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.conversation.request_coverage import markdown_fences, protected_reply_material
from core.runtime.structured_input import literal_sentence_segments

_SELF_COMPUTATION = re.compile(
    r"\b(?:my\s+(?:arithmetic|computations?|numerical calculations?|(?:hard\s+)?(?:limit|ceiling))"
    r"|(?:the\s+)?(?:largest|biggest)\s+(?:number|integer)\s+i\s+can"
    r"|i\s+use\s+(?:only\s+)?(?:standard\s+)?(?:64.bit|double.precision))\b",
    re.IGNORECASE,
)
_BINARY64 = re.compile(r"\b(?:binary64|ieee\s*754|double(?:[- ]precision)?|float64|1\.79|10\^308)\b", re.IGNORECASE)
_BLOCK_START = re.compile(r"\n(?:[ \t]*\n|(?=[ \t]*(?:[-+*]|[1-9]\d*[.)]|#{1,6})[ \t]+))")
_INLINE_CODE = re.compile(r"(?<!`)(?P<fence>`+)(?!`)[^\n]*?(?<!`)(?P=fence)(?!`)")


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


#: The title of a part, as Markdown marks one or as a line all in bold.
_HEADING = re.compile(r"[ \t]{0,3}(?:#{1,6}[ \t]+\S|\*\*[^*\n]+\*\*:?[ \t]*$)", re.MULTILINE)


def _announces_nothing(draft: str, start: int, end: int, maths: tuple[tuple[int, int], ...]) -> bool:
    """Whether what stands at ``start`` is a part of the page and no announcement: an equation, or the title of a
    section that has its section under it.

    LIVE 21 December 2026 "A = LW = L(100-L)" was taken out of a worked answer as work never done, and of 400 finished
    answers to closed questions 25 lost a line this way, "# Finding the Remainder" among them. One long answer the same
    day lost six of its titles, "**Checking all options:**" the last of them. A title over nothing, or
    over a block of commands, is still read as what it says. So is a step that ends on a colon: "I'll solve:" with the
    equation after it has not solved it.
    """
    if any(low <= start and end <= high for low, high in maths):
        return True
    line = draft.rfind("\n", 0, start) + 1
    if not _HEADING.match(draft, line):
        return False
    under = [text for text in draft[start:].splitlines()[1:] if text.strip()]
    section = next((text.lstrip() for text in under if not _HEADING.match(text)), "")
    return bool(section) and not section.startswith(("```", "~~~"))


def unbacked_work_claims(draft: str, *, user_message: str = "") -> tuple[UnbackedWorkClaim, ...]:
    """Find explicit execution promises and a false system-wide numeric limit.

    The ordinary reply generator cannot admit work by describing it. Actual
    execution and pending work use their own typed results and delivery paths.
    This check only reads an authored draft. It never runs or queues anything.
    """
    if requests_authored_dialogue(user_message):
        return ()
    from core.conversation.response_reliability import drawn_maths_spans
    from core.epistemics.acts_she_claims import acts_she_announces
    from core.language.typography import fold_typography

    protected = protected_reply_material(draft)
    maths = drawn_maths_spans(draft)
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
            if sentence.lstrip().startswith(">"):
                continue
            # An equation set on its own is a block, and any equation is one piece. The sentence before one ends where it
            # begins, so taking the sentence out leaves the equation whole.
            ends = next((low for low, high in maths if start < low < offset
                         and (offset < high or draft.startswith(("$$", "\\["), low))), offset)
            sentence = draft[start:ends].rstrip()
            spoken = re.sub(r"^[\s*_#-]+", "", sentence)
            if (acts_she_announces(fold_typography(spoken), include_progress=True)
                    and not _announces_nothing(draft, start, start + len(sentence), maths)):
                claims.append(UnbackedWorkClaim(
                    sentence, "An authored announcement carries no admitted operation or pending job.",
                    "unbacked_execution_promise", start, start + len(sentence),
                ))
            elif (_SELF_COMPUTATION.search(spoken) and _BINARY64.search(spoken)
                  and not re.search(r"\b(?:if|does not|doesn['’]t|is not|isn['’]t|is limited to the)\b", spoken, re.IGNORECASE)):
                claims.append(UnbackedWorkClaim(
                    sentence, "The exact arithmetic backend uses integers and rationals. A binary64 limit only describes that floating-point format.",
                    "unsupported_arithmetic_limit", start, start + len(sentence),
                ))
    return tuple(claims)
