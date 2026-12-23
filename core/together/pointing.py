"""Bind an explicit reference to a recent view, with its audience and time.

A window observed on a participant's display is not proof they looked at it.
Nothing here changes a request or supplies an argument to an operation.
"""
from __future__ import annotations

import json
import re
from itertools import groupby
from typing import TYPE_CHECKING

from core.conversation.quoted_speech_attribution import speaker_framing

if TYPE_CHECKING:
    from core.together.a_with import Shown

# A reference to the present or the immediately preceding observation,
# not permission to search all past material for something that fits.
_RECENT_SECONDS = 30
_POINT = re.compile(
    r"\b(?:(?:this|that|the)\s+(?:(?P<before>previous|earlier|preceding)\s+)?"
    r"(?:one|thing|scene|frame|shot|image|picture|part|moment)|"
    r"(?:this|that)\s+(?:right\s+)?there)\b", re.I,
)


def pointing_depth(said: str) -> int | None:
    if not _POINT.search(said):
        return None
    matches = list(_POINT.finditer(speaker_framing(said)))
    if len(matches) != 1:
        return None
    match = matches[0]
    if match.group().lower().startswith("the ") and not match["before"]:
        return None
    return int(bool(match["before"]))


def reading(views: tuple[Shown, ...], *, at: float, depth: int, allow_display: bool) -> str:
    """Private, simultaneous rival and missing observations break the chain."""
    eligible = sorted(
        (v for v in views if 0 <= at - v.at <= _RECENT_SECONDS),
        key=lambda v: v.at, reverse=True,
    )
    last = None
    for stamp, group in groupby(eligible, key=lambda v: v.at):
        frame = list(group)
        if len(frame) != 1:
            return ""
        view = frame[0]
        label = view.what if view.shared else (view.on_display if allow_display else "")
        if not label.strip():
            return ""
        if label == last:
            continue
        if depth == 0:
            return json.dumps({
                "kind": "possible_visual_referent",
                "source": "shared_view" if view.shared else "observed_playback_window",
                "seconds_before_speech": round(at - stamp, 3),
                "observation": label[:400],
                "attention_confirmed": False,
                "authority": "interpretation_only",
            }, ensure_ascii=False)
        depth -= 1
        last = label
    return ""
