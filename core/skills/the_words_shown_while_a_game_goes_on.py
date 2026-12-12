"""What a game's window has shown while the game went on: words that cannot say it is over.

How a game ended is read off the words newly shown in its window (screen_pursuit_what_a_window_says_at_an_end.py),
and new was whatever the window had not shown as the game began. A window shows a good deal as a game goes on: the
moves made, a clock, a judgement of the position. LIVE 12 December 2026 En Croissant's list of moves came to show a
castling, "0-0", which was read as a number for each side, and neither the more: the practice game she had kept was
taken for a draw each of the four times she came back to it.

So the window is read now and then as she plays, and what it showed is known to be no ending once the game has gone on
after it: once the other side has answered and she has moved again. Nothing here knows a game or an application."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["READ_AGAIN_AFTER", "TheWordsShownWhileItGoesOn"]

#: The window is read again once as many times as long as its last reading took has gone by: a fiftieth of the time she
#: plays for, however long a reading takes on the machine she is on.
READ_AGAIN_AFTER = 50
#: Runs of words kept for one game: the move list of a long one, several times over.
KEPT_AT_MOST = 4_000


@dataclass
class TheWordsShownWhileItGoesOn:
    """The runs of words one game's window has shown, the latest reading apart until the game has gone on after it."""

    as_it_went: list[str] = field(default_factory=list)
    last_read: list[str] = field(default_factory=list)
    #: When the window may be read again, by the clock the caller keeps.
    again_at: float = 0.0

    def read(self, words: Iterable[str], *, began: float, ended: float) -> None:
        """The window's words, read from ``began`` to ``ended``."""
        self.last_read = list(dict.fromkeys(word for word in words if word))
        self.again_at = ended + READ_AGAIN_AFTER * max(0.0, ended - began)

    def went_on(self) -> None:
        """The game has gone on since the window was last read: what it showed then was no ending."""
        self.as_it_went = list(dict.fromkeys([*self.as_it_went, *self.last_read]))[-KEPT_AT_MOST:]
        self.last_read = []

    def before_she_left(self) -> list[str] | None:
        """What the window showed up to when she left the game, so that what it shows since stands out. None where it was
        never read as she played: nothing then tells a word of the game from a word of its end."""
        return [*self.as_it_went, *self.last_read] or None

    def as_memory(self) -> dict[str, Any]:
        return {"as_it_went": self.as_it_went, "last_read": self.last_read}

    @classmethod
    def from_memory(cls, kept: Mapping[str, Any] | None) -> TheWordsShownWhileItGoesOn:
        kept = kept or {}
        return cls(as_it_went=[str(word) for word in kept.get("as_it_went") or []],
                   last_read=[str(word) for word in kept.get("last_read") or []])
