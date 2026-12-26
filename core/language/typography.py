"""Fold the punctuation a model writes into the punctuation patterns expect.

LIVE, 2026-08-22. A check that strikes a refuted claim about her own uptime
did not fire on "I’ve been up since 0600", because the pattern was written
with an ASCII apostrophe and the reply carried the typographic one. The rule
was right, the text was right, and they could not meet.

This is not one pattern's problem. Anything in this tree that matches
contractions, quotes or dashes against model output has the same blind spot,
and the fix belongs in one place rather than in each of them.
"""

from __future__ import annotations

__all__ = ["fold_typography", "quotation_spans"]

#: Characters a language model writes where a pattern expects ASCII.
_FOLD = {
    "‘": "'",  # left single quote
    "’": "'",  # right single quote, the one that breaks contractions
    "‚": "'",
    "‛": "'",
    "ʼ": "'",  # modifier letter apostrophe
    "′": "'",  # prime
    "“": '"',
    "”": '"',
    "„": '"',
    "″": '"',
    "–": "-",  # en dash
    "—": "-",  # em dash
    "−": "-",  # minus sign
    "…": "...",
    " ": " ",  # non-breaking space
    " ": " ",  # narrow no-break space
    " ": " ",  # thin space
}

_TABLE = str.maketrans({key: value for key, value in _FOLD.items()})


def fold_typography(text: object) -> str:
    """The same text with typographic punctuation written the plain way."""
    return str(text or "").translate(_TABLE)


#: The double marks, straight and curly. People and programs mix them: a line opened with one is closed with the other.
_DOUBLE = "\"\u201c\u201d"
_BRACKETS = "([{<"
_STOPS = ".,;:!?)]}>"


def _can_only(text: str, index: int) -> str:
    """What a straight double mark can only do where it stands: "open" ( "word ), "close" ( word" ) or "" where it could do either."""
    before, after = text[index - 1:index], text[index + 1:index + 2]
    if after and not after.isspace() and after not in _STOPS and (not before or before.isspace() or before in _BRACKETS):
        return "open"
    if before and not before.isspace() and before not in _BRACKETS and (not after or after.isspace() or after in _STOPS):
        return "close"
    return ""


def _own_close_comes(text: str, index: int, opened: str) -> bool:
    """Whether the mark that belongs to ``opened`` still comes after ``index``, before another quotation opens. The one at ``index`` is
    of the other style then, and closes nothing."""
    for at in range(index + 1, len(text)):
        char = text[at]
        if char == "\u201c" or (char == '"' and _can_only(text, at) == "open"):
            return False
        if char == ("\u201d" if opened == "\u201c" else '"'):
            return True
    return False


def quotation_spans(text: str, *, include_unclosed: bool = False) -> tuple[tuple[int, int], ...]:
    """Balanced outer quotations as half-open offsets, including delimiters.

    Apostrophes inside words and escaped delimiters are not quote boundaries.
    Nor is a mark straight after a number, unless it closes one: 12" is a length.
    "Is a 6" pot big enough? Set a timer." read as one unfinished quotation from
    the 6 on, and nobody was heard to ask for a timer (23 December 2026).

    One mark that is missing or of another style does not turn the rest inside out. A line of a story opened with a
    straight mark and closed with a curly one, and in the twenty lines after it her reader took what was said for what was
    told: two things the people in it said to each other were done as orders (25 December 2026). So a straight and a curly mark
    close each other where the right one does not come, a mark that can only open closes nothing, and a quotation that
    is closed counts though an earlier one never was.

    Instruction readers use balanced spans. Evidence readers can exclude an
    unfinished quotation through the end of an observed document.
    """
    pairs = {'"': '"', "'": "'", "\u201c": "\u201d", "\u2018": "\u2019"}
    stack: list[tuple[str, int]] = []
    closed: list[tuple[int, int]] = []
    escaped = False

    def close(depth: int, index: int) -> None:
        start = stack[depth][1]
        del stack[depth:]
        while closed and closed[-1][0] > start:
            closed.pop()
        closed.append((start, index + 1))

    for index, char in enumerate(text):
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char in {"'", "\u2019"} and index > 0 and text[index - 1].isalnum():
            if index + 1 < len(text) and text[index + 1].isalnum():
                continue
            if not stack or stack[-1][0] != char:
                continue
        if char in _DOUBLE:
            depth = next((at for at in range(len(stack) - 1, -1, -1) if text[stack[at][1]] in _DOUBLE), None)
            opened = text[stack[depth][1]] if depth is not None else ""
            only = "open" if char == "\u201c" else "close" if char == "\u201d" else _can_only(text, index)
            if only == "open":
                # Straight marks at the head of each paragraph of one long speech open it once.
                if not (char == opened == '"' and "\n" in text[stack[depth][1]:index]):
                    stack.append((pairs[char], index))
            elif depth is not None and (stack[depth][0] == char or not _own_close_comes(text, index, opened)):
                close(depth, index)
            elif only != "close" and not text[index - 1:index].isnumeric():
                stack.append((pairs[char], index))
        elif stack and char == stack[-1][0]:
            close(len(stack) - 1, index)
        elif char in pairs:
            stack.append((pairs[char], index))
    if include_unclosed and stack:
        return (*(span for span in closed if span[1] <= stack[0][1]), (stack[0][1], len(text)))
    return tuple(closed)
