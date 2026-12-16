"""What she is taught is not read in the zone her royal piece stands in until a measure by play shows it better
(core/agency/learning_from_a_better_one_at_a_board.py, ``ZONES_TAUGHT``): her fit is asked for no zones."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import core.agency.learning_from_a_better_one_at_a_board as taught

pytestmark = pytest.mark.unit


def test_her_fit_is_asked_for_no_zones(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dict] = []

    def learned_together_from(by, **kwargs):
        asked.append(kwargs)
        return None

    def no_zones(*_args, **_kwargs):
        raise AssertionError("zones were read for her fit")

    monkeypatch.setattr(taught, "learned_together_from", learned_together_from)
    monkeypatch.setattr(taught, "zones_where_royal_pieces_stand", no_zones)
    monkeypatch.setattr(taught, "the_same_in_a_mirror", lambda family: False)
    monkeypatch.setattr(taught.PiecesAlone, "of", staticmethod(lambda *args: None))
    pieces = np.zeros((3, 4), dtype=np.int16)
    store = SimpleNamespace(kinds=["a", "b"], squares=16, columns=4, scales=[1.0])
    learning = SimpleNamespace(teachers=["teacher"], units={"teacher": 1.0})
    better = SimpleNamespace(taught=store, learning=learning,
                             told_by=lambda teacher, unit: iter([(pieces, np.zeros(3), np.zeros(3), np.arange(3))]))
    family = SimpleNamespace(kind=lambda letter: SimpleNamespace(royal=letter == "a"))
    weights = SimpleNamespace(learned=None)

    assert taught.ZONES_TAUGHT is False
    taught._fitted(better, family, weights, seed=1, threads=1, did={})
    assert asked and asked[0]["zone_of"] is None


def test_a_fit_made_with_zones_is_made_again_without() -> None:
    """Her last fit read zones and its test is over; with them no longer read, the fit is made another way, so a fit is
    due though what she was told has not doubled."""
    from core.cognition.a_quick_judgement_from_slow_ones import how_it_fits
    from core.cognition.learning_from_a_better_one import LearningFromABetterOne

    learning = LearningFromABetterOne(teachers=["teacher"])
    learning.told(1000)
    learning.to_be_tested({}, how_it_fits(zones=True))
    learning.told(10)
    assert not learning.a_fit_is_due(1, how_it_fits(zones=True))
    assert learning.a_fit_is_due(1, how_it_fits(zones=taught.ZONES_TAUGHT))
