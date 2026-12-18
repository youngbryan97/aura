"""Text after something was taken out of it: the gaps closed, its lines and its code as they were.

A check that removes a sentence, a citation with no source, or a maths delimiter leaves two spaces where one was,
a space before a full stop, or a blank line too many. Each closed those gaps over the whole reply, and each did it
by rewriting every line: `" ".join(line.split())`, `[ \\t]{2,}` to one space, `(?m)^\\s+` to nothing. A line's
leading whitespace is its indentation, and in code it is the program. LIVE 12 and 17 November 2026, two code
answers she wrote were stored with every line flush left, a Python function among them, after a sentence elsewhere
in the reply was taken out.

Here a gap is closed only inside a line, after its first visible character; a line's indentation and every line of
a fenced code block are left as they were written.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

__all__ = ["closed_up", "with_brackets_left_whole", "without_spans", "without_wrapping_quotes"]

_FENCE = re.compile(r"^[ \t]*(```|~~~)")
_INNER_RUN = re.compile(r"(?<=\S)[ \t]{2,}")
_SPACE_BEFORE_MARK = re.compile(r"(?<=\S)[ \t]+(?=[.,;:!?](?:\s|$))")
_LINE_BREAKS = re.compile(r"[\r\n]+")


def closed_up(text: str) -> str:
    """``text`` with the gaps a removal left closed: runs of spaces inside a line made one, no space before a
    sentence mark, no trailing whitespace, no more than one blank line in a row. Indentation and fenced code are kept.
    """
    out: list[str] = []
    in_code = False
    blank = 0
    for line in str(text or "").splitlines():
        if _FENCE.match(line):
            in_code = not in_code
            out.append(line.rstrip())
            blank = 0
            continue
        if in_code:
            out.append(line)
            continue
        line = _SPACE_BEFORE_MARK.sub("", _INNER_RUN.sub(" ", line)).rstrip()
        if not line.strip():
            blank += 1
            if blank > 1:
                continue
            line = ""
        else:
            blank = 0
        out.append(line)
    return "\n".join(out).strip("\n")


_BRACKETS = {"(": ")", "[": "]"}


def with_brackets_left_whole(text: str, spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """``spans`` drawn in so that taking them out of ``text`` leaves no bracket without its other half.

    A note in brackets can run over several sentences. Taking out its first sentence would take the opening bracket
    and leave the closing one, so a bracket at the edge of a span whose other half is outside it stays.
    """
    joined: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if joined and not text[joined[-1][1]:start].strip():
            joined[-1] = (joined[-1][0], max(end, joined[-1][1]))
        else:
            joined.append((start, end))
    whole: list[tuple[int, int]] = []
    for start, end in joined:
        opened: list[int] = []
        unopened: list[int] = []
        for at in range(start, end):
            if text[at] in _BRACKETS:
                opened.append(at)
            elif text[at] in _BRACKETS.values():
                if opened and _BRACKETS[text[opened[-1]]] == text[at]:
                    opened.pop()
                else:
                    unopened.append(at)
        for at in opened:
            if not text[start:at].strip():
                start = at + 1
        for at in reversed(unopened):
            if not text[at + 1:end].strip():
                end = at
        if start < end:
            whole.append((start, end))
    return whole


def without_spans(text: str, spans: Iterable[tuple[int, int]]) -> str:
    """Excise source intervals and their adjacent separating space."""
    joined: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        end += text.startswith(" ", end)
        if joined and start <= joined[-1][1]:
            before, after = joined[-1]
            joined[-1] = (before, max(end, after))
        else:
            joined.append((start, end))

    cursor = 0
    sections = []
    for start, end in joined:
        if start > cursor and text[start - 1] == " " and (end == len(text) or text[end] in "\r\n"):
            start -= 1
        section = text[cursor:start]
        if section.endswith(("\r", "\n")) and (following := _LINE_BREAKS.match(text, end)):
            left = section.rstrip("\r\n")
            before = section[len(left):]
            after = following.group()
            if len(before.splitlines()) >= len(after.splitlines()):
                end = following.end()
            else:
                section = left
        sections.append(section)
        cursor = end
    sections.append(text[cursor:])
    return "".join(sections).strip("\r\n")



def without_wrapping_quotes(text: str) -> str:
    """``text`` with the quotes around the whole of it taken off, where there are such quotes: the same straight quote
    opens and closes it and appears nowhere between. A quotation it only begins or ends with keeps its marks.

    LIVE 22 November 2026, typed into her window: her answer ended `rather than just "playing well."`, every straight
    quote at either end of a reply was stripped, and the closing one went. With an odd count of quotes left, her
    whole answer was read as cut off mid-quotation and refused, and after three more tries and 512 s the person was
    told "I lost the reply lane for a moment".
    """
    body = str(text or "").strip()
    for mark in ('"', "'"):
        if len(body) >= 2 and body[0] == mark == body[-1] and mark not in body[1:-1]:
            return body[1:-1].strip()
    return body
