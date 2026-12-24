"""Classify and repair literal whitespace escapes on a rendered text surface.

Backslash escapes in prose are serialization residue. The same bytes inside
code or mathematical notation are authored syntax. One parser owns that
distinction so validation and repair cannot disagree about the same draft.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

_PROTECTED_MARKUP_RE = re.compile(
    r"```[\s\S]*?(?:```|\Z)"
    r"|~~~[\s\S]*?(?:~~~|\Z)"
    r"|`[^`\n]*`"
    r"|\$\$[\s\S]*?(?:\$\$|\Z)"
    r"|(?<!\\)\$(?:\\.|[^$\n])+?(?<!\\)\$"
    # A formula may run over the end of its line, where its dollars hug what they hold: "$2\times" and "1$" on the next. Not
    # known for one, it had every formula after it taken for prose, and 20 of 7,500 published solutions had a "\times" or a
    # "\right" broken. "$5" on one line and "$x$" on the next is money and a formula.
    r"|(?<!\\)\$(?=\S)(?:\\.|[^$\n]|\n(?![ \t]*\n))+?(?<![\\\s])\$(?!\d)"
    r"|\\\([\s\S]*?(?:\\\)|\Z)"
    r"|\\\[[\s\S]*?(?:\\\]|\Z)"
    # A block of mathematics set by its own name, and a command with what it is given: \boxed{\text{east}}. Before MATH-500,
    # 23 December 2026: 384 of 7,500 published solutions were held to be damaged, most of them by the \t of a \text in such a
    # block, and the repair would have put a tab there.
    r"|\\begin\{(?P<block>[A-Za-z]+\*?)\}[\s\S]*?(?:\\end\{(?P=block)\}|\Z)"
    r"|\\[A-Za-z]{2,}\*?\{(?:[^{}\n]|\{(?:[^{}\n]|\{[^{}\n]*\})*\})*\}",
)
_LITERAL_WHITESPACE_ESCAPE_RE = re.compile(r"(?<!\\)\\(?:r\\n|[nrt])")


def _unprotected_markup_segments(text: str) -> Iterator[tuple[int, int]]:
    """Yield prose spans outside fenced/inline code and mathematical spans."""

    cursor = 0
    for match in _PROTECTED_MARKUP_RE.finditer(text):
        if match.start() > cursor:
            yield cursor, match.start()
        cursor = match.end()
    if cursor < len(text):
        yield cursor, len(text)


#: What opens a block that may run over many lines, and what opens code or mathematics inside one line and is not closed there.
_OPENS_A_BLOCK = re.compile(r"(?:```|~~~)[^\n]*|\$\$|\\[(\[]|\\begin\{[A-Za-z]+\*?\}")
_OPENS_IN_A_LINE = re.compile(r"(`)[^`\n]*\Z|(?<!\\)(\$)(?=[^\s\d.,;:!?)])[^$\n]*\Z")


def left_open(text: object) -> str:
    """What opened the code or the mathematics that ``text`` stops inside of; "" where it stops in prose.

    A long reply is written in pieces, and one may stop in the middle of a block. Judged alone the next piece begins in
    prose, so the ``\\n`` in its code is a damaged line break. 24 December 2026: two such pieces were refused, and the
    3,058 characters before them went with them.
    """
    said, prose_from = str(text or ""), 0
    # An open block runs to the end of the text, wherever that is, so it takes in one more character too.
    for match in _PROTECTED_MARKUP_RE.finditer(f"{said}x"):
        if match.end() > len(said):
            opened = _OPENS_A_BLOCK.match(match[0])
            return opened[0].removesuffix("x") + "\n" if opened else ""
        prose_from = match.end()
    begun = _OPENS_IN_A_LINE.search(said, prose_from)
    return begun[1] or begun[2] if begun else ""


def drawn_maths_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Where ``text`` holds mathematics marked as such and closed, as interface/static/chat_reading.js draws it with KaTeX.

    One dollar is money unless it hugs what it holds: "$5 and $6" has no equation in it, and "$x$" is one.
    """
    spans: list[tuple[int, int]] = []
    for match in _PROTECTED_MARKUP_RE.finditer(text):
        said = match[0]
        ends = {"$$": "$$", "\\(": "\\)", "\\[": "\\]"}.get(said[:2])
        if ends is not None:
            drawn = len(said) > 4 and said.endswith(ends)
        else:
            drawn = (said[0] == "$" and not said[1].isspace() and not said[-2].isspace()
                     and not text[match.end():match.end() + 1].isdigit())
        if drawn:
            spans.append(match.span())
    return tuple(spans)


def maths_blocks(text: str) -> tuple[tuple[int, int], ...]:
    """``drawn_maths_spans``, and each closed block of mathematics set by its own name outside them (``\\begin{align*}``)."""
    drawn = drawn_maths_spans(text)
    named = [match.span() for match in _PROTECTED_MARKUP_RE.finditer(text)
             if match["block"] and match[0].endswith(f"\\end{{{match['block']}}}")]
    return tuple(sorted((*drawn, *named)))


def without_maths(text: str) -> str:
    """The text with each formula and each block of mathematics out of it: what is left to be read as words."""
    for start, end in reversed(maths_blocks(text)):
        text = f"{text[:start]} {text[end:]}"
    return text


def has_escaped_whitespace_artifact(value: object) -> bool:
    """Return whether prose contains a literal CR/LF/tab escape.

    The answer is syntax-bound. A ``\\text`` command inside ``$...$`` is not
    guessed from a command-name allowlist, and a ``\\n`` inside source code is
    not treated as damaged prose.
    """

    text = str(value or "")
    return any(
        _LITERAL_WHITESPACE_ESCAPE_RE.search(text, start, end) is not None
        for start, end in _unprotected_markup_segments(text)
    )


def repair_escaped_whitespace_artifacts(value: object) -> str | None:
    """Repair prose escapes while returning protected markup byte-for-byte."""

    text = str(value or "")
    if not text:
        return None
    pieces: list[str] = []
    cursor = 0
    changed = False
    for match in _PROTECTED_MARKUP_RE.finditer(text):
        prose = text[cursor : match.start()]
        repaired = _repair_prose(prose)
        changed = changed or repaired != prose
        pieces.extend((repaired, match.group(0)))
        cursor = match.end()
    prose = text[cursor:]
    repaired = _repair_prose(prose)
    changed = changed or repaired != prose
    pieces.append(repaired)
    if not changed:
        return None
    return re.sub(r"\n{3,}", "\n\n", "".join(pieces))


def _repair_prose(text: str) -> str:
    return _LITERAL_WHITESPACE_ESCAPE_RE.sub(
        lambda match: "\t" if match.group(0) == r"\t" else "\n",
        text,
    )
