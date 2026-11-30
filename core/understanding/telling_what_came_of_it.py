"""Whether something she undertakes is only to tell them what came of the rest of it.

"I'll look into that and come back to you" is one thing to do. Coming back to them is what she does with whatever came
of it, and nothing of hers has to be found for it. "I'll work that out and remind you" is two, and where nothing sets a
reminder she has to say so. Neither says more of the second than who it is for, so its grammar is the same.

It is read by her encoder from examples of each, by the side of a line between them (ridge regression). Nothing it was
read from was said by anybody. Measured 30 November 2026, each of the 80 read by what the other 79 say: 37 of the 40 that
only tell were read so, and none of the 40 that do something was. The line was not moved to get that. None in 40 can
still be as many as 7 in 100, and all 80 were thought of by one author, so others may be read less well. How she was
described as telling them told the two apart less well: 2 of 12 were no nearer to it than something to do was. Where
her encoder is not there, nothing is read as only telling.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from core.runtime.lockdep import checked_lock

__all__ = ["DOING", "TELLING", "only_tells_them"]

TELLING: tuple[str, ...] = (
    "Come back to you", "Get back to you", "Let you know", "Tell you what I find", "Report back", "Update you",
    "Let you know how it goes", "Come back with an answer", "Share what I learn", "Get back to you with what I find",
    "Fill you in", "Tell you tomorrow", "Let you know what I turn up", "Come back to you on that", "Get back to you about it",
    "Tell you how it went", "Keep you posted", "Give you an update", "Report what I learned", "Let you know when it's done",
    "Come back and tell you", "Explain what I found", "Tell you the answer", "Give you a proper answer",
    "Get back to you shortly", "Bring you the answer", "Say what I think of it", "Tell you once I know",
    "Give you my answer later", "Follow up with you", "Circle back to you", "Return with the details",
    "Let you know either way", "Come back once I've checked", "Pass on what I learn", "Walk you through what I found",
    "Report my findings", "Tell you if I find anything", "Give you the results", "Share the results with you",
)
DOING: tuple[str, ...] = (
    "Remind you at six", "Remind you", "Email it to Sam", "Call you", "Send you the file", "Wake you up",
    "Show you the page", "Play you a song", "Book you a table", "Read it to you", "Write you a poem",
    "Find the next low tide", "Work out when to leave", "Message you the link", "Draw you a map", "Teach you the rules",
    "Text you when the train leaves", "Remind you tomorrow", "Set you an alarm", "Order you a pizza",
    "Add it to your calendar", "Email you a summary", "Save it for you", "Print it for you", "Turn the lights off",
    "Put it in a note for you", "Open it for you", "Make you a timer", "Write it down for you", "Translate it for you",
    "Build you a small game", "Sort the photos for you", "Make you a playlist", "Send them a reply", "Post it for you",
    "Wake you at seven", "Remind you before the meeting", "Ring you later", "Move the file", "Nudge you on Friday",
)
#: How little is made of any one example.
EVENED_OUT = 1.0

_LOCK = checked_lock("understanding.telling_what_came_of_it")


def _unit(vectors: object) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    return matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)


@lru_cache(maxsize=1)
def _the_line(examples: bytes, shape: tuple[int, int], telling: int) -> tuple[np.ndarray, np.ndarray, float]:
    """The line between the first ``telling`` examples and the rest: their middle, which way it faces, and where it is."""
    read = np.frombuffer(examples, dtype=np.float64).reshape(shape)
    says = np.r_[np.ones(telling), -np.ones(len(read) - telling)]
    middle = read.mean(axis=0)
    apart = read - middle
    faces = apart.T @ np.linalg.solve(apart @ apart.T + EVENED_OUT * np.eye(len(read)), says - says.mean())
    return middle, faces, float(says.mean())


def how_far_it_tells(what: np.ndarray, telling: np.ndarray, doing: np.ndarray) -> float:
    """Which side of the line between ``telling`` and ``doing`` it is on, and how far: above nothing, it only tells."""
    read = _unit(np.vstack([telling, doing]))
    with _LOCK:
        middle, faces, where = _the_line(read.tobytes(), (len(read), read.shape[1]), len(telling))
    return float((_unit(np.atleast_2d(what))[0] - middle) @ faces + where)


def only_tells_them(what: str) -> bool:
    """Whether ``what`` is only to tell them what came of the rest. Not where her encoder cannot read it now."""
    from core.cognition.evidence_relevance import vectors_if_ready

    said = " ".join(str(what).split())
    vectors = vectors_if_ready([said, *TELLING, *DOING]) if said else []
    if len(vectors) != 1 + len(TELLING) + len(DOING):
        return False
    matrix = np.asarray(vectors, dtype=np.float64)
    if not np.isfinite(matrix).all():
        return False
    return how_far_it_tells(matrix[0], matrix[1:1 + len(TELLING)], matrix[1 + len(TELLING):]) > 0.0
