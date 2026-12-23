"""A goal an event serves or sets back moves the need in her state, once, and never past either end."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.container import ServiceContainer
from core.drive_engine import DriveEngine
from core.interiority.ledger import RelationalLedger
from core.interiority.service import InteriorityService
from core.motivation import what_she_made_of_it as needs
from core.state.aura_state import AuraState


@pytest.fixture(autouse=True)
def nothing_waiting():
    needs._LANDED.clear()
    yield
    needs._LANDED.clear()


def _budgets() -> dict:
    budgets = AuraState.default().motivation.budgets
    budgets["social"]["level"] = 60.0
    return budgets


def test_what_the_engine_was_given_reaches_her_state(monkeypatch) -> None:
    engine = DriveEngine()
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None, **_: engine if name == "drive_engine" else default)
    service = InteriorityService(ledger=RelationalLedger())
    goals = [SimpleNamespace(goal="repair:ines", delta=0.5), SimpleNamespace(goal="write_the_letter", delta=0.9)]
    said = asyncio.run(service._push_drives(SimpleNamespace(goals=goals)))
    assert said["budgets_touched"] == 1
    budgets = _budgets()
    assert needs.met_or_set_back(budgets) == 1
    assert budgets["social"]["level"] == pytest.approx(60.0 + 0.05 * 40.0)
    assert needs.met_or_set_back(budgets) == 0


def test_served_and_set_back_move_it_opposite_ways() -> None:
    served, set_back = _budgets(), _budgets()
    needs.landed("social", 0.1)
    needs.met_or_set_back(served)
    needs.landed("social", -0.1)
    needs.met_or_set_back(set_back)
    assert served["social"]["level"] > 60.0 > set_back["social"]["level"]


@pytest.mark.parametrize("part", [1.0, -1.0, 40.0, -40.0])
def test_no_run_of_events_takes_it_past_either_end(part) -> None:
    budgets = _budgets()
    for _ in range(200):
        needs.landed("social", part)
        needs.met_or_set_back(budgets)
        assert 0.0 <= budgets["social"]["level"] <= budgets["social"]["capacity"]


def test_a_need_she_does_not_have_moves_nothing() -> None:
    budgets = _budgets()
    before = {name: dict(budget) for name, budget in budgets.items()}
    needs.landed("applause", 0.5)
    assert needs.met_or_set_back(budgets) == 0
    assert budgets == before
