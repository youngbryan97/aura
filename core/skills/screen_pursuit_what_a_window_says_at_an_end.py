"""What an application's window says when a game ends, learned from the games whose end her own rules settled.

A game can end in ways the board does not show: one side gives up, or its time runs out. Then only the window's words
say how it ended. Which words say what is learned the way a person learns an application. When a game ends where her
rules settle how (a side left no move with the piece it keeps safe attacked, a position counted out), the words the
window newly shows are kept with that ending, by which side won rather than by whether she did, so what she learns as
one side holds when she plays the other. When a game ends where her rules cannot say, words the window has shown only
at one kind of ending, every time, are read as saying that one, once endings of more than one kind have been seen: words
that come up at every ending, a button's, tell none of them apart.

Her model used to read the words and say who won, and her encoder cannot: it puts "Stockfish wins by resignation"
nearer "Stockfish lost the game" than "Stockfish won the game" (measured 30 November 2026), for winning and losing differ
by a word it barely weighs. Words she has never seen at an ending settled by her rules say nothing yet, and the ending
is left unknown rather than guessed. Bryan, 30 November 2026: a model that reads and decides for her suppresses what she
can do.

Nothing here knows a game or an application: words are what a window showed, a side the first to move or the second.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger("Aura.ScreenPursuit.WhatAWindowSaysAtAnEnd")

__all__ = ["KEPT", "ENDS", "noted", "said"]

#: The record she keeps, per application, of the words newly shown at each ending her rules settled.
KEPT = "what-a-window-says-at-an-end"
#: How a game ended, by side: the side that moved first won, the side that moved second won, or neither.
ENDS = ("first won", "second won", "drawn")
#: Endings a run of words must have been seen at, all of one kind, before it is read as saying that kind: once could be
#: a button that happened to come up.
SEEN_AT_LEAST = 2
#: Runs of words kept for one application, those seen at most endings: a window's worth.
KEPT_AT_MOST = 200


def _plain(text: str) -> str:
    return " ".join(str(text or "").split())


def by_side(result: str, first_is_hers: bool) -> str:
    """Her result ("won", "lost", "drawn") as which side won."""
    if result == "drawn":
        return "drawn"
    if result not in ("won", "lost"):
        return ""
    return "first won" if (result == "won") == bool(first_is_hers) else "second won"


def for_her(end: str, first_is_hers: bool) -> str:
    """Which side won, as her result."""
    if end == "drawn":
        return "drawn"
    if end not in ("first won", "second won"):
        return ""
    return "won" if (end == "first won") == bool(first_is_hers) else "lost"


def noted(application: str, shown: Iterable[str], end: str) -> None:
    """The words newly shown when a game in ``application`` ended as ``end``, an ending her rules settled."""
    from core.runtime.what_she_learned import change

    app = _plain(application)
    words = [w for w in dict.fromkeys(_plain(t) for t in shown) if w]
    if not app or not words or end not in ENDS:
        return

    def counted(kept: dict[str, Any]) -> dict[str, Any]:
        runs = dict(kept.get(app) or {})
        for run in words:
            seen = dict(runs.get(run) or {})
            seen[end] = int(seen.get(end, 0)) + 1
            runs[run] = seen
        top = sorted(runs.items(), key=lambda kv: -sum(int(n) for n in kv[1].values()))[:KEPT_AT_MOST]
        kept[app] = dict(top)
        return kept

    change(KEPT, counted)


def said(application: str, shown: Iterable[str]) -> tuple[str, str]:
    """How the game ended by side, as the newly shown words say it where she has learned them: ("first won", the
    words) and so on, or ("", "") where none she has seen says, or those that do disagree."""
    from core.runtime.what_she_learned import recall

    runs = dict((recall(KEPT) or {}).get(_plain(application)) or {})
    # Words say which ending it was only where they tell endings apart: until endings of two kinds have been seen, a
    # button that comes up at every ending is as pure as the words of the result.
    if len({end for seen in runs.values() for end, n in seen.items() if int(n) > 0}) < 2:
        return "", ""
    readings: list[tuple[int, str, str]] = []
    for run in dict.fromkeys(_plain(t) for t in shown):
        seen = runs.get(run) or {}
        kinds = [end for end, n in seen.items() if int(n) > 0]
        if len(kinds) == 1 and int(seen[kinds[0]]) >= SEEN_AT_LEAST:
            readings.append((int(seen[kinds[0]]), kinds[0], run))
    if not readings or len({end for _n, end, _run in readings}) > 1:
        return "", ""
    _n, end, run = max(readings)
    logger.info("the window in %r says %r, which she has seen only at endings where the %s", application, run[:60],
                end.replace("first", "side that moved first").replace("second", "side that moved second"))
    return end, run
