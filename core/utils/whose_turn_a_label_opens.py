"""Where a reply runs on into somebody else's turn, and where it only uses the word for one.

A small model decoded without its control tokens can go on past its answer and write the next message too: "It is done.User:
And now?" Her replies were cut at such a label from May 2026, by the word. The words are ordinary ones. On 27 December 2026
"Operating System: macOS 26", with a page after it, came out of the clean-up as "Operating", "Admin User: can change anything"
as "Admin", "User can reset a password" ended a list, and a letter signed "Aura" lost its signature.

A turn begins where one can: on a line of its own, after a sentence that has ended, or after a bare number. A word that names
the kind of user or of system stands before the label on the same line, and that is a name. Nobody's next turn is "System". A
speaker the person's own words speak of ("a talk between a user and an assistant") is what was asked for, and so is whatever
stands in a block of code.
"""
from __future__ import annotations

import re

__all__ = ["roles_spoken_of", "where_another_turn_begins", "without_a_label_left_at_the_end"]

_BEGINS = r"(?:(?<=[.!?])\s*|(?<=\d)[ \t]+|\n\s*)(?:>[ \t]*)?"
_LABELLED = re.compile(_BEGINS + r"(?P<role>User|Human|Assistant|Aura)\s*[:：]")
_UNLABELLED = re.compile(
    r"(?:(?<=\S)[ \t]+|\n\s*)(?P<role>User|Human)[ \t]+"
    r"(?=(?:What|Who|When|Where|Why|How|Can|Could|Would|If|I|You|Yes|No|Tell|Translate|Name|Write|Hello|Hi)\b)"
)
_LEFT_AT_THE_END = re.compile(_BEGINS + r"(?P<role>User|Human|Assistant)\s*\Z")
_ROLE = re.compile(r"\b(user|human|assistant|aura)s?\b", re.IGNORECASE)
_FENCE = re.compile(r"(?m)^[ \t]*(?:```|~~~)")


def roles_spoken_of(said: object) -> frozenset[str]:
    """The speakers the person's own words name."""
    return frozenset(match[1].casefold() for match in _ROLE.finditer(str(said or "")))


def _opens(match: re.Match[str], text: str, spoken_of: frozenset[str]) -> bool:
    return match["role"].casefold() not in spoken_of and len(_FENCE.findall(text, 0, match.start("role"))) % 2 == 0


def where_another_turn_begins(text: str, spoken_of: frozenset[str] = frozenset()) -> int | None:
    """Where the reply ends and another speaker's turn begins; None where it is one reply to its end."""
    found = [match.start() for pattern in (_LABELLED, _UNLABELLED) for match in pattern.finditer(text)
             if match.start("role") > 0 and _opens(match, text, spoken_of)]
    return min(found, default=None)


def without_a_label_left_at_the_end(text: str, spoken_of: frozenset[str] = frozenset()) -> str:
    """The reply without the bare label of a turn that was begun and never written."""
    match = _LEFT_AT_THE_END.search(text)
    return text[:match.start()] if match is not None and match.start() > 0 and _opens(match, text, spoken_of) else text
