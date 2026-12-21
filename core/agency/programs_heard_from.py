"""The programs she has heard from as they ran on this Mac, and the first thing each said, read from where what they said is
kept.

A program another program drives can have a recorder put in its place (tools/a_conversation_with_a_program_kept.py). It
keeps every line said to the program and by it, with a "began" line naming the program at each run. Nothing here knows
what any program is for. Each file such a conversation is kept in is named in ``KEPT``, by the part of her that put the
recorder there. On 20 December 2026 there was one: the conversation of the programs her board player plays against.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from core.runtime.errors import record_degradation

__all__ = ["KEPT", "programs_heard_from", "where_kept"]

#: Each file a recorder keeps a program's conversation in, under her project folder.
KEPT = ("data/board_games/engine_conversation.jsonl",)

#: What is read from the end of each file, where the newest runs are.
_READ_BACK = 1 << 21

#: What was read of each file, by when it last changed.
_HEARD_FROM: dict[str, tuple[float, list[tuple[str, str]]]] = {}


def where_kept() -> list[Path]:
    """The files conversations with programs are kept in."""
    from core.config import config

    return [Path(config.paths.project_root) / place for place in KEPT]


def _heard_in(path: Path) -> list[tuple[str, str]]:
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return []
    held = _HEARD_FROM.get(str(path))
    if held is not None and held[0] == stamp:
        return held[1]
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - _READ_BACK))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()[1:]
    except OSError as exc:
        record_degradation("programs_heard_from", exc, severity="info", action="named no program heard from there")
        return []
    began: dict[str, str] = {}
    programs: dict[str, str] = {}
    for raw in lines:
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        session, said, words = str(line.get("session") or ""), str(line.get("said") or ""), str(line.get("line") or "")
        if said == "began":
            began[session] = words
        elif said == "by" and words.strip() and session in began and began[session] not in programs:
            programs[began[session]] = words.strip()
    found = list(programs.items())
    _HEARD_FROM[str(path)] = (stamp, found)
    return found


def programs_heard_from() -> list[tuple[str, str]]:
    """Each program a kept conversation holds: (where it ran from, the first thing it said)."""
    found: dict[str, str] = {}
    for path in where_kept():
        for where, first in _heard_in(path):
            found.setdefault(where, first)
    return list(found.items())
