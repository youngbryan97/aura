"""A tool loop that uses every turn calling has none left to answer.

LIVE, 2026-08-28: "read the docs at <path>, then actually use it" was given two
tools and five turns. It spent one on a path that was denied, one on an
execution that was refused, and three on reads that worked — and the person got
a list of what ran instead of an answer.

Two separate faults met in that turn. The loop itself went on 2 December 2026, when her own dispatch took its place. The
other is here.
"""

from __future__ import annotations

from pathlib import Path
from tests.source_contract import family_text_at

_GATE = Path("core/brain/inference_gate.py")


def test_the_self_service_ceiling_carries_its_own_authority() -> None:
    """It is defined as the most a turn may do WITHOUT anybody asking.

    "The most a turn may do without the person having asked for that effect.
    Sandboxed computation is the ceiling: it can calculate anything and change
    nothing outside its own sandbox." Something that by definition needs no
    permission was refused for want of one: "Permission denied: Requires user
    confirmation: Typed execution contract: scope=sandboxed_compute".
    """

    from core.brain.inference_gate import (
        _REQUESTED_ARTIFACT_EFFECT_CEILING,
        _SELF_SERVICE_EFFECT_CEILING,
    )
    from core.phases.response_contract import (
        _REQUESTED_ARTIFACT_CEILING,
        _SELF_SERVICE_CEILING,
    )

    # Read from the one place that decides them, not spelled twice.
    assert _SELF_SERVICE_EFFECT_CEILING == _SELF_SERVICE_CEILING
    assert _REQUESTED_ARTIFACT_EFFECT_CEILING == _REQUESTED_ARTIFACT_CEILING

    body = family_text_at(_GATE)
    start = body.index('"user_explicitly_authorized"')
    window = body[start : start + 300]
    assert "_SELF_SERVICE_EFFECT_CEILING" in window
    assert "_REQUESTED_ARTIFACT_EFFECT_CEILING" in window


def test_nothing_above_those_two_ceilings_is_authorised() -> None:
    """Deleting, sending and spending still need their own consent."""

    from core.brain.inference_gate import (
        _REQUESTED_ARTIFACT_EFFECT_CEILING,
        _SELF_SERVICE_EFFECT_CEILING,
    )

    carried = {_SELF_SERVICE_EFFECT_CEILING, _REQUESTED_ARTIFACT_EFFECT_CEILING}
    for scope in (
        "external_io",
        "privileged_mutation",
        "state_mutation",
        "foreground_desktop_control",
    ):
        assert scope not in carried, scope
