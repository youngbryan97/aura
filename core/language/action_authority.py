"""Keep the source of an act when a reader points inside the person's words.

The intervals here can rule an act out. The request reader must still establish
the operation and its inputs. Quoted operands keep their original spelling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.conversation.interlocutor_identity import is_relayed_message
from core.language.typography import quotation_spans

_END = re.compile(r"(?<![.!?;])[.!?;]+(?=\s|$)|[\r\n]+")
_BLOCKQUOTE = re.compile(r"^[ \t]*>[^\r\n]*", re.M)
_CODE = re.compile(r"`+")
_WORD = re.compile(r"\w")
# Explicit frames for reported and imagined speech. A request to write a
# joke, laughter, or a change of tone alone says nothing about the act.
_IMAGINED = re.compile(
    r"(?:hypothetically\b|what if\b|suppose\b|imagine (?:if|that|you|i|we)\b|"
    r"(?:let['’]s |let us )?pretend\b|(?:let['’]s|let us) say\b|"
    r"(?:as (?:a )?joke|in jest|for example|for the sake of argument)\b|"
    r"(?:i(?:['’]m| am| was) )?(?:just |only )?(?:kidding|joking)\s*(?:[:,—–]|--|\s-)|"
    r"(?:(?:i|we)(?:['’]m|['’]re| am| are| was| were) )?(?:just |only )?(?:spitballing|brainstorming)\b|"
    r"(?:(?:can|could|shall|should|would) (?:we|you)|let['’]s|let us) (?:talk about|discuss|brainstorm|spitball)\b|"
    r"i(?:['’]m| am| was) (?:just )?wondering (?:what (?:would|could|might) happen if|what if)\b|"
    r"if (?:i|we) (?:asked|said|told|were to ask)\b)",
    re.I,
)
_WITHDRAWN = re.compile(
    r"(?:i(?:['’]m| am| was) )?(?:just |only )?(?:kidding|joking)|"
    r"i (?:kid|take (?:it|that) back)|scratch that|never ?mind|jk|/[js]", re.I,
)
_ASIDE = re.compile(r"\s*(?:[,—–]|--|\s-|\s(?=/[js]\b))\s*", re.I)
_REPORT = re.compile(r"\b(?:said|wrote|asked|replied|responded)\s*[:,]?\s*$", re.I)
_REPORTED_AFTER = re.compile(r"[ \t]*,?[ \t]*(?:[\w'’]+[ \t]+){0,2}(?:said|wrote|asked|replied|responded)\b", re.I)


@dataclass(frozen=True, slots=True)
class ActionSource:
    """Offsets in the original turn, before any clause or operand was extracted."""

    text: str
    quoted: tuple[tuple[int, int], ...]
    withheld: tuple[tuple[int, int], ...]

    def allows(self, start: int, end: int) -> bool:
        """Check a predicate or a proposed request that is in the speaker's own words.

        A request may open with a quotation it holds whole: what is quoted is then
        what the request is about ("“Turn the eggs” is the message for a popup").
        A few words inside a quotation, or a quotation alone, ask for nothing.
        """
        if not 0 <= start < end <= len(self.text) or any(a < end and start < b for a, b in self.withheld):
            return False
        for word in _WORD.finditer(self.text, start, end):
            around = [span for span in self.quoted if span[0] <= word.start() < span[1]]
            if not around:
                return True
            if any(a < start or end < b for a, b in around):
                return False
        return False


def _quoted(text: str) -> tuple[tuple[int, int], ...]:
    spans = list(quotation_spans(text, include_unclosed=True))
    opening = None
    for mark in _CODE.finditer(text):
        if opening is None:
            opening = mark
        elif mark[0] == opening[0]:
            spans.append((opening.start(), mark.end()))
            opening = None
    if opening is not None:
        spans.append((opening.start(), len(text)))
    return tuple(sorted(spans))


def action_source(text: str) -> ActionSource:
    """Find the words that cannot authorize an effect, without assigning speaker intent."""
    quoted = _quoted(text)
    withheld = [match.span() for match in _BLOCKQUOTE.finditer(text)]
    visible = list(text)
    for start, end in quoted:
        visible[start:end] = " " * (end - start)
        # A closed quotation can end a relay before a fresh command.
        prefix = max(text.rfind(mark, 0, start) for mark in ".!?;\n") + 1
        if _REPORT.search(text[prefix:start]) or is_relayed_message(text[prefix:start + 1]):
            withheld.append((prefix, end))
        elif after := _REPORTED_AFTER.match(text, end):
            withheld.append((start, after.end()))
    for start, end in withheld:
        visible[start:end] = " " * (end - start)
    outside = "".join(visible)

    previous = None
    introduced = False
    relay = False
    start = 0
    for end in [*(match.end() for match in _END.finditer(outside)), len(text)]:
        clause = " ".join(outside[start:end].strip(" \t\r\n.!?;").split())
        if clause:
            # Unquoted relays can continue over several sentences. A blank
            # line ends the paragraph attributed to the other speaker.
            relay = relay or is_relayed_message(clause) or (
                clause.endswith(":") and is_relayed_message(outside[start:])
            )
            if _WITHDRAWN.fullmatch(clause):
                withheld.append((previous if previous is not None else start, end))
            elif (introduced or relay or _IMAGINED.match(clause)
                  or any(_WITHDRAWN.fullmatch(clause[match.end():]) for match in _ASIDE.finditer(clause))):
                withheld.append((start, end))
            introduced = clause.endswith(":") and bool(_IMAGINED.match(clause))
            previous = start
        if outside[start:end].count("\n") > 1:
            relay = introduced = False
            previous = None
        start = end
    return ActionSource(text, quoted, tuple(withheld))
