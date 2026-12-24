"""She works a hidden rule's value out from measurements in plain sentences, and asks for the ones she needs."""
from __future__ import annotations

from fractions import Fraction

import pytest

from tools.check_predictions_from_measurements import KINDS, measure, ratio_settles, settled


def test_every_kind_of_rule_is_settled_at_the_hidden_value(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    found = measure(0, 16)
    assert found["settled and the judge agrees"] == sum(found[f"{kind}: the hidden rule's value"] for kind in KINDS) == 16
    assert found["called open"] == found["called open and two rules differ there"] > 0
    assert max(one["most"] for one in found["measurements_she_asked_for"].values()) <= 5


@pytest.mark.parametrize(("rows", "asked", "came"), [
    ([((Fraction(1),), Fraction(3)), ((Fraction(2),), Fraction(5))], Fraction(4), ("degree 1", Fraction(9))),
    ([((Fraction(1),), Fraction(1)), ((Fraction(2),), Fraction(4)), ((Fraction(3),), Fraction(9))], Fraction(5), ("degree 2", Fraction(25))),
    ([((Fraction(1),), Fraction(1))], Fraction(5), ("degree 1", None)),
    ([((Fraction(1),), Fraction(1)), ((Fraction(1),), Fraction(2))], Fraction(5), ("none", None)),
])
def test_the_judge_finds_what_the_measurements_settle(rows, asked, came):
    assert settled(rows, (asked,)) == came


def test_the_judge_of_ratios_can_say_no():
    rows = [((Fraction(x),), Fraction(2 * x + 1, x + 3)) for x in (1, 2, 4, 7)]
    assert ratio_settles(rows, (Fraction(5),), Fraction(11, 8)) and not ratio_settles(rows, (Fraction(5),), Fraction(12, 8))
    assert not ratio_settles(rows[:2], (Fraction(5),), Fraction(11, 8))
