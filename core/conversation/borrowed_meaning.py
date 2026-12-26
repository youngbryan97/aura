"""Follow the speaker's own definitions through a bounded conversation history.

Only complete statements of a correspondence are edges. A recurrence is a
candidate reading, even if the graph is unambiguous. Nothing here rewrites
a request, supplies a tool argument, or establishes what happened outside chat.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from core.conversation.interlocutor_identity import is_relayed_message
from core.conversation.quoted_speech_attribution import speaker_framing
from core.conversation.transcript_recall import PriorStatement
from core.language.english_grammar import PARSER, proves_nominal_operand
from core.language.typography import quotation_spans

_WORD = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
# Relations with two slots. Adjacent slots require two explicit boundaries.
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
    "i no longer use □ for □": ("withdrawal", False),
    "we no longer call □ □": ("withdrawal", True),
    "i no longer call □ □": ("withdrawal", True),
    "when i say □ i don't mean □": ("withdrawal", False),
    "by □ i don't mean □": ("withdrawal", False),
}
_REPAIR = re.compile(r"^(?:correction|actually|sorry|no)[:,]\s*", re.I)
_BARE_NAME_QUESTION = re.compile(
    r"\s*what (?:does (?P<current>[^?]+?) mean|did (?:i|we) mean by (?P<earlier>[^?]+?))\??\s*", re.I,
)


@dataclass(frozen=True, slots=True)
class Link:
    turn: PriorStatement
    label: str
    sense: str
    kind: str
    revision: bool


def _operand(slot: str, quotes: list[str]) -> str:
    if slot in {"□0", "□1"}:
        return quotes[int(slot[-1])]
    # Bare operands need independent grammatical boundaries. Use the
    # ordinary parser alone so recall never loads alternate grammars.
    if not 1 <= len(slot) <= 80 or len(slot.split()) > 6 or " ".join(_WORD.findall(slot)) != slot:
        return ""
    return slot if proves_nominal_operand(slot, parsers=(PARSER,)) else ""


def _relations(turn: PriorStatement) -> tuple[Link, ...]:
    """Accept a whole turn of complete declarations, including any repairs."""
    text = turn.passage.strip()
    # The recent-turn query requests 401 characters to detect truncation.
    if len(turn.passage) > 400 or is_relayed_message(text) or any(mark in text for mark in ("…", "□", "\n", "\r")):
        return ()
    spans = quotation_spans(text, include_unclosed=True)
    start = 0
    parts = []
    for mark in re.finditer(r"[.;](?=\s)", text):
        if any(a <= mark.start() < b for a, b in spans):
            continue
        parts.append(text[start:mark.start()].strip())
        start = mark.end()
    parts.append(text[start:].removesuffix(".").strip())
    links = []
    for part in parts:
        # Even a well-formed prefix may be disowned by the next sentence.
        edge = _parse(turn, part)
        if edge is None:
            return ()
        links.append(edge)
    return tuple(links)


def _parse(turn: PriorStatement, text: str) -> Link | None:
    if not text or is_relayed_message(text):
        return None
    repair = _REPAIR.match(text)
    if repair:
        text = text[repair.end():]
    quotes = []
    spans = quotation_spans(text, include_unclosed=True)
    if len(spans) > 2:
        return None
    for a, b in spans:
        if text[b - 1] != {'"': '"', "'": "'", "“": "”", "‘": "’"}[text[a]]:
            return None
        quotes.append(text[a + 1:b - 1])
    for index, (a, b) in reversed(list(enumerate(spans))):
        text = text[:a] + f"□{index}" + text[b:]
    text = " ".join(text.replace("’", "'").split())
    folded = text.lower()
    possibilities = []
    for shape, (kind, inverse) in _FRAMES.items():
        prefix, separator, _ = shape.split("□")
        if len(quotes) < 2 and (not separator.strip() or kind == "analogy"):
            continue
        if not folded.startswith(prefix) or separator not in folded:
            continue
        body = text[len(prefix):]
        boundaries = list(re.finditer(re.escape(separator), body, re.I))
        if len(boundaries) != 1:
            continue
        split = boundaries[0]
        left = _operand(body[:split.start()].removesuffix(","), quotes)
        right = _operand(body[split.end():], quotes)
        if inverse:
            left, right = right, left
        if any(not 1 <= len(s) <= 80 or " ".join(_WORD.findall(s)) != s for s in (left, right)):
            continue
        if left.casefold() != right.casefold():
            possibilities.append(Link(turn, left, right, kind, bool(repair)))
    return possibilities[0] if len(possibilities) == 1 else None


def _explicit_name(cue: str) -> tuple[int, int] | None:
    """Read the whole object of a direct question about shared meaning."""
    if not cue or len(cue) > 240 or is_relayed_message(cue):
        return None
    spans = quotation_spans(cue)
    if not spans:
        match = _BARE_NAME_QUESTION.fullmatch(cue)
        if match is not None and match.lastgroup is not None:
            start, end = match.span(match.lastgroup)
            phrase = cue[start:end].rstrip()
            if _operand(phrase, []):
                return start, start + len(phrase)
        return None
    if len(spans) != 1:
        return None
    a, b = spans[0]
    shape = cue[:a] + "□" + cue[b:]
    name = cue[a + 1:b - 1]
    if (1 <= len(name) <= 80 and " ".join(_WORD.findall(name)) == name
            and re.fullmatch(r"\s*what (?:does □ mean|did (?:i|we) mean by □)\??\s*", shape, re.I)):
        return a + 1, b - 1
    return None


def _mention_surface(cue: str) -> str:
    if is_relayed_message(cue) or _relations(PriorStatement("", "", 0, cue)):
        return ""
    return speaker_framing(cue)


def recall_explicit_reference(
    cue: str, lookup: Callable[[str], list[PriorStatement]], *, before: float, limit: int,
) -> tuple[dict, ...] | None:
    """Follow the named referent through complete, scoped passages.

    None leaves the ordinary recent reader in charge. An empty result
    suppresses older links when a withdrawal or a truncated read intervenes.
    """
    span = _explicit_name(cue)
    if span is None:
        return None
    label = cue[slice(*span)].casefold()
    seen = set()
    rows: dict[str, PriorStatement] = {}
    for _ in range(4):
        seen.add(label)
        matched = lookup(label)
        if len(matched) >= limit:
            return ()
        rows.update((row.turn_id, row) for row in matched)
        # A single passage may include several steps of the chain. Each
        # name needs its own search for later corrections or withdrawals.
        readings = _readings(cue, list(rows.values()), before=before, checked=seen)
        if not readings or readings[0]["status"] != "candidate":
            return readings
        edge = readings[0]["links"][-1]
        label = edge["meaning"].casefold()
        if label in seen or edge["relation"] == "analogy":
            return readings
    return tuple({**reading, "status": "depth_limit"} for reading in readings)


def borrowed_readings(cue: str, rows: list[PriorStatement], *, before: float) -> tuple[dict, ...]:
    """Recover explicit links. Preserve rival readings, cycles and source IDs."""
    return _readings(cue, rows, before=before, checked=None)


def _readings(cue: str, rows: list[PriorStatement], *, before: float, checked: set[str] | None) -> tuple[dict, ...]:
    if not cue or len(cue) > 4096:
        return ()
    links: dict[str, list[Link]] = {}
    withdrawn: dict[tuple[str, str], set[str]] = {}
    instant = None
    edges = (edge for row in sorted(rows, key=lambda x: x.created_at)
             if row.turn_id and 0 < row.created_at < before for edge in _relations(row))
    for edge in edges:
        row = edge.turn
        name, meaning = edge.label.casefold(), edge.sense.casefold()
        if checked is not None and name not in checked:
            continue
        if row.created_at != instant:
            instant = row.created_at
            withdrawn.clear()
        if edge.kind == "withdrawal":
            # Remove only this correspondence, including simultaneous
            # claims of the same meaning when their order is unknowable.
            withdrawn.setdefault((name, meaning), set()).add(row.turn_id)
            if name in links:
                links[name] = [old for old in links[name] if old.sense.casefold() != meaning]
                if not links[name]:
                    del links[name]
            continue
        if withdrawn.get((name, meaning), set()) - {row.turn_id}:
            continue
        values = links.setdefault(name, [])
        if edge.revision:
            # Equal clocks on different turns give no order. Within one
            # turn the speaker's own sentence order is available.
            values[:] = [old for old in values if old.turn.created_at == row.created_at
                         and old.turn.turn_id != row.turn_id]
        values.append(edge)
    if not links:
        return ()
    mentions = []
    if span := _explicit_name(cue):
        name = cue[slice(*span)].casefold()
        if name in links:
            mentions.append((span, name))
    else:
        visible = _mention_surface(cue)
        for name in links:
            for hit in re.finditer(r"(?<![\w'’-])" + re.escape(name) + r"(?![\w'’-])", visible, re.I):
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
