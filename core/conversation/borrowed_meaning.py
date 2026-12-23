"""Follow the speaker's own definitions through a bounded conversation history.

Only complete statements of a correspondence are edges. A recurrence is a
candidate reading, even if the graph is unambiguous. Nothing here rewrites
a request, supplies a tool argument, or establishes what happened outside chat.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.conversation.transcript_recall import PriorStatement
from core.language.typography import quotation_spans

_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
# Parse the shape left after replacing two balanced quotations with slots.
_FRAMES = {
    "when i say □ i mean □": ("definition", False),
    "by □ i mean □": ("definition", False),
    "i call □ □": ("nickname", True),
    "we call □ □": ("nickname", True),
    "□ is our inside joke for □": ("inside joke", False),
    "□ is our name for □": ("nickname", False),
    "□ is shorthand for □": ("shorthand", False),
    "think of □ as □": ("analogy", False),
    "□ is like □": ("analogy", False),
    "□ are like □": ("analogy", False),
}
_REPAIR = re.compile(r"^(?:correction|actually|sorry|no)[:,]\s*", re.I)


@dataclass(frozen=True, slots=True)
class Link:
    turn: PriorStatement
    label: str
    sense: str
    kind: str
    revision: bool


def _parse(turn: PriorStatement) -> Link | None:
    text = turn.passage.strip()
    # Refuse excerpts or prefix-truncated transcript rows, including any
    # with unseen qualifications at the end.
    if len(turn.passage) > 400 or "…" in text or "□" in text or "\n" in text:
        return None
    repair = _REPAIR.match(text)
    if repair:
        text = text[repair.end():]
    text = text.removesuffix(".")
    spans = quotation_spans(text, include_unclosed=True)
    if len(spans) != 2:
        return None
    (a, b), (c, d) = spans
    if any(text[j - 1] != {'"': '"', "'": "'", "“": "”", "‘": "’"}[text[i]] for i, j in spans):
        return None
    shape = text[:a] + "□" + text[b:c].removeprefix(",") + "□" + text[d:]
    key = " ".join(shape.casefold().split())
    if key not in _FRAMES:
        return None
    kind, inverse = _FRAMES[key]
    left, right = text[a + 1:b - 1], text[c + 1:d - 1]
    if inverse:
        left, right = right, left
    if any(not 1 <= len(s) <= 80 or " ".join(_WORD.findall(s)) != s for s in (left, right)):
        return None
    if left.casefold() == right.casefold():
        return None
    return Link(turn, left, right, kind, bool(repair))


def borrowed_readings(cue: str, rows: list[PriorStatement], *, before: float) -> tuple[dict, ...]:
    """Recover explicit links. Preserve rival readings, cycles and source IDs."""
    if not cue or len(cue) > 4096:
        return ()
    links: dict[str, list[Link]] = {}
    for row in sorted(rows, key=lambda x: x.created_at):
        if not row.turn_id or not 0 < row.created_at < before:
            continue
        edge = _parse(row)
        if edge is None:
            continue
        values = links.setdefault(edge.label.casefold(), [])
        if edge.revision:
            values[:] = [old for old in values if old.turn.created_at == row.created_at]
        values.append(edge)
    if not links:
        return ()
    mentions = []
    for name in links:
        for hit in re.finditer(r"(?<![\w'’-])" + re.escape(name) + r"(?![\w'’-])", cue, re.I):
            if cue[hit.start():hit.end()].casefold() == name:
                mentions.append((hit.span(), name))
                if len(mentions) > 8:
                    return ()
    readings = []
    for (a, b), name in sorted(mentions):
        chain = []
        seen = set()
        status = "candidate"
        while name in links:
            if name in seen or len(chain) == 4:
                status = "cycle" if name in seen else "depth_limit"
                break
            seen.add(name)
            # Repeat mentions add support, never a majority vote.
            choices = {(e.sense.casefold(), e.kind): e for e in links[name]}
            if len(choices) > 3:
                return ()
            for edge in choices.values():
                chain.append({"name": edge.label, "meaning": edge.sense, "relation": edge.kind,
                              "turn": edge.turn.turn_id, "revised": edge.revision})
            if len(choices) > 1:
                status = "disputed"
                break
            name, kind = next(iter(choices))
            # Similarity is not equality and cannot be chained transitively.
            if kind == "analogy":
                break
        readings.append({"mention": cue[a:b], "span": [a, b], "links": chain, "status": status})
    return tuple(readings)
