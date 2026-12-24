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


def pointing_references(said: str) -> tuple[tuple[tuple[int, int], int], ...]:
    if not _POINT.search(said):
        return ()
    terms = []
    for match in _POINT.finditer(speaker_framing(said)):
        if match.group().lower().startswith("the ") and not match["before"]:
            return ()
        terms.append((match.span(), int(bool(match["before"]))))
    # Distinct temporal roles can distinguish two views. Two unqualified
    # pointers leave the referents ambiguous within this instrument.
    return tuple(terms) if 1 <= len(terms) <= 2 and len({depth for _, depth in terms}) == len(terms) else ()


def reading(
    views: tuple[Shown, ...], *, at: float, references: tuple[tuple[tuple[int, int], int], ...],
    allow_display: bool,
) -> str:
    """Private, simultaneous rival and missing observations break the chain."""
    if not references:
        return ""
    eligible = sorted(
        (v for v in views if 0 <= at - v.at <= _RECENT_SECONDS),
        key=lambda v: v.at, reverse=True,
    )
    readings = []
    last = None
    required_depth = max(depth for _, depth in references)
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
        readings.append({
            "source": "shared_view" if view.shared else "observed_playback_window",
            "seconds_before_speech": round(at - stamp, 3),
            "observation": label[:400],
            "attention_confirmed": False,
        })
        if len(readings) > required_depth:
            break
        last = label
    if len(readings) <= required_depth:
        return ""
    bound = [{"span": span, **readings[depth]} for span, depth in references]
    return json.dumps({
        "authority": "interpretation_only",
        **({"kind": "possible_visual_referent", **bound[0]} if len(bound) == 1
           else {"kind": "possible_visual_referents", "references": bound}),
    }, ensure_ascii=False)
