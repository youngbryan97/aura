"""Coming back to them with what came of it is no step of its own, and reminding them is. With what her encoder made of
the examples, which are all made up."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core.understanding import telling_what_came_of_it as telling
from core.understanding.steps_of_a_promise import the_steps_in, what_she_undertakes
from core.understanding.telling_what_came_of_it import (
    DOING,
    TELLING,
    how_far_it_tells,
    only_tells_them,
)

pytestmark = pytest.mark.unit

MEASURED = Path(__file__).parent / "fixtures" / "telling_or_doing_measured.npz"


@pytest.fixture
def measured(monkeypatch):
    held = np.load(MEASURED)
    meta = json.loads(str(held["meta"]))
    assert (tuple(meta["telling"]), tuple(meta["doing"])) == (TELLING, DOING), "they are what was measured"
    where = dict(zip((*TELLING, *DOING), np.vstack([held["telling"], held["doing"]]).astype(float), strict=True))
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready",
                        lambda texts: [where[text] for text in texts] if all(text in where for text in texts) else [])
    return held["telling"].astype(float), held["doing"].astype(float)


def test_each_read_by_what_the_others_say_comes_to_what_was_measured(measured):
    tells, does = measured
    found = sum(how_far_it_tells(tells[at], np.delete(tells, at, 0), does) > 0.0 for at in range(len(tells)))
    taken = [DOING[at] for at in range(len(does)) if how_far_it_tells(does[at], tells, np.delete(does, at, 0)) > 0.0]
    assert (found, taken) == (37, []) and len(tells) == len(does) == 40
    assert "37 of the 40" in telling.__doc__ and "none of the 40" in telling.__doc__


def test_the_examples_are_many_different_and_name_nobody_she_knows():
    assert len({one.casefold() for one in (*TELLING, *DOING)}) == 80
    assert not any(name in one for one in (*TELLING, *DOING) for name in ("Bryan", "Aura"))


@pytest.mark.parametrize(("said", "undertakes"), [
    ("I'll find the next low tide and get back to you.", ["Find the next low tide"]),
    ("I'm going to find the next low tide, and report back.", ["Find the next low tide"]),
    ("I'll find the next low tide, work out when to leave, and remind you.", ["Find the next low tide", "Work out when to leave", "Remind you"]),
    # All there is to it is telling them, and it is still undertaken.
    ("I'll get back to you.", ["Get back to you"]), ("I'll report back and get back to you.", ["Report back"]),
    # Only what comes last can be what she does at the end.
    ("I'll get back to you and find the next low tide.", ["Get back to you", "Find the next low tide"]),
])
def test_where_telling_them_is_all_the_last_one_is_it_is_none_of_the_steps(measured, said, undertakes):
    assert what_she_undertakes(said) == undertakes
    assert [step.do for step in the_steps_in(said)] == (undertakes if len(undertakes) > 1 else [])


def test_where_her_encoder_cannot_read_it_nothing_is_read_as_only_telling(monkeypatch):
    said = "I'll find the next low tide and get back to you."
    for vectors in ([], [[0.1, 0.2]] * 3, [[float("nan"), 1.0]] * 81):
        monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda _texts, made=vectors: made)
        assert only_tells_them("Get back to you") is False
        assert what_she_undertakes(said) == ["Find the next low tide", "Get back to you"]
    monkeypatch.setattr("core.cognition.evidence_relevance.vectors_if_ready", lambda texts: pytest.fail("there is nothing to read"))
    assert only_tells_them("  ") is False
