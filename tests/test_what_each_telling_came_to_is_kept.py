"""What each reader of hers told her a kind of thing is for, and what meeting the kind then showed of it, is kept across
places (core/agency/what_tellings_came_to.py). Nothing kept it before 7 December 2026, so a reader wrong half the time
was trusted as far as one never wrong.
"""
from __future__ import annotations

import pytest

from core.agency import what_tellings_came_to as came
from core.agency.what_meeting_things_does import (
    A_LEGEND,
    AVOID,
    ITS_CODE,
    MEET,
    OVERRULES,
    SHOOT,
    THE_RULES_BY_COLOUR,
    WhatMeetingDoes,
)

pytestmark = pytest.mark.unit


def _row(meet: float, touches: int = 3, passes: int = 0) -> list[float]:
    """A kept evidence row whose touches each came to ``meet`` and whose passes came to nothing."""
    return [meet * touches, 0.0, touches, passes, 0, 0.0, touches, passes, 0]


def test_a_telling_is_borne_out_overruled_or_undecided_by_the_bar_that_would_overrule_it() -> None:
    assert came.outcome(MEET, _row(OVERRULES)) == came.BORNE_OUT
    assert came.outcome(MEET, _row(-OVERRULES)) == came.OVERRULED
    assert came.outcome(MEET, _row(0.1)) == came.UNDECIDED
    assert came.outcome(AVOID, _row(-OVERRULES)) == came.BORNE_OUT
    assert came.outcome(AVOID, _row(OVERRULES)) == came.OVERRULED
    # Not met enough, or a stance meetings do not weigh: nothing yet.
    assert came.outcome(MEET, _row(1.0, touches=2)) is None
    assert came.outcome(SHOOT, _row(1.0)) is None


def test_who_told_her_is_kept_with_what_she_learned_of_a_place() -> None:
    from types import SimpleNamespace

    from core.agency.what_she_keeps_of_a_game import kept_from, to_keep

    meeting = WhatMeetingDoes()
    meeting.tell(0, AVOID, THE_RULES_BY_COLOUR)
    meeting.tell(1, MEET, A_LEGEND)
    kinds = [SimpleNamespace(colour=(200, 30, 30), size=40.0), SimpleNamespace(colour=(240, 220, 20), size=12.0)]
    held = to_keep({"kinds": kinds, "meeting": meeting})
    assert held["told_by"] == {"0": THE_RULES_BY_COLOUR, "1": A_LEGEND}
    assert kept_from(held)["meeting"].told_by == {0: THE_RULES_BY_COLOUR, 1: A_LEGEND}


def test_the_tally_counts_each_place_and_kind_once_and_says_how_far_each_reader_is_borne_out(tmp_path, monkeypatch):
    from core.runtime import what_she_learned

    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    record = {"kinds": [{"colour": [200, 30, 30], "size": 40.0}, {"colour": [240, 220, 20], "size": 12.0},
                        {"colour": [10, 10, 200], "size": 9.0}],
              "told": {"0": AVOID, "1": MEET, "2": MEET},
              "told_by": {"0": THE_RULES_BY_COLOUR, "1": THE_RULES_BY_COLOUR, "2": ITS_CODE},
              "evidence": {"0": _row(-1.0), "1": _row(-1.0), "2": _row(0.1, touches=1)}}
    came.keep_what_tellings_came_to("a place", record)
    tally = came.keep_what_tellings_came_to("a place", record)        # the same place kept again counts once
    assert tally[THE_RULES_BY_COLOUR] == {"a place|(200, 30, 30)": came.BORNE_OUT,
                                          "a place|(240, 220, 20)": came.OVERRULED}
    assert ITS_CODE not in tally                                          # met once: nothing yet
    assert came.how_far_borne_out(tally[THE_RULES_BY_COLOUR]) == (0.5, 2)


def test_a_kept_reader_that_is_no_reader_of_hers_is_found_when_her_worlds_are_read_again() -> None:
    record = {"told": {"0": MEET}, "told_by": {"0": "her model", "1": ITS_CODE}}
    found = came._told_by_still_reads("a place", record)
    assert len(found) == 2 and "her model" in found[0]
