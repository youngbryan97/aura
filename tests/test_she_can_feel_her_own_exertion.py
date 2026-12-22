"""The body sensed the machine's load and never her own work.

Interoception read cpu, memory and temperature from psutil. Those are facts
about the computer she runs on, and most of the load on them is not hers.
Nothing anywhere reported how hard *she* was working, so nothing she chose
could come back to her as a felt cost — and an experiment that holds the host
still to keep two arms comparable held still the only body channel she had.
"""

from __future__ import annotations

import pytest

from core.soma.effort import (
    UNIT_COST,
    EffortLedger,
    get_effort_ledger,
    note_effort,
    reset_effort_for_test,
)


@pytest.fixture(autouse=True)
def _fresh() -> None:
    reset_effort_for_test()
    yield
    reset_effort_for_test()


def test_a_drain_reports_what_was_spent_and_clears_it() -> None:
    note_effort("recall", 12)
    note_effort("substrate_steps", 40)
    note_effort("recall", 3)
    ledger = get_effort_ledger()
    assert ledger.drain() == {"recall": 15.0, "substrate_steps": 40.0}
    assert ledger.drain() == {}


def test_lifetime_keeps_what_the_drain_took() -> None:
    note_effort("recall", 5)
    get_effort_ledger().drain()
    assert get_effort_ledger().lifetime()["recall"] == 5.0


def test_exertion_adds_ratios_not_counts() -> None:
    """A hundred characters and a hundred steps are not the same work.

    One unit of every kind is an unremarkable turn, and an unremarkable turn
    reads half, so the reading can move either way from it. This asserted the
    old ceiling of 1.0 after `exertion` stopped pinning an ordinary turn there.
    """
    one_unit_each = {kind: cost for kind, cost in UNIT_COST.items()}
    assert EffortLedger.exertion(one_unit_each) == pytest.approx(0.5)
    twice = {kind: 2 * cost for kind, cost in UNIT_COST.items()}
    assert EffortLedger.exertion(twice) > EffortLedger.exertion(one_unit_each)
    assert EffortLedger.exertion({}) == 0.0
    assert 0.0 < EffortLedger.exertion({"recall": UNIT_COST["recall"]}) < 1.0


def test_nonsense_is_not_effort() -> None:
    note_effort("recall", float("nan"))
    note_effort("recall", -4)
    note_effort("recall", "loads")  # type: ignore[arg-type]
    assert get_effort_ledger().peek() == {}


def test_the_subsystems_that_spend_it_report_it() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for path, kind in (
        ("core/phases/memory_retrieval.py", "recall"),
        ("core/consciousness/liquid_substrate.py", "substrate_steps"),
        ("core/world_model/learned_world_model.py", "train_steps"),
    ):
        assert kind in _reported_kinds(root / path), f"{path} stopped reporting {kind}"


def _reported_kinds(path) -> set[str]:
    """The first string argument of every `note_effort` call, read from the syntax tree.

    A text search for `note_effort("kind"` missed the substrate's report,
    which puts the kind on the line after the call opens.
    """
    import ast

    kinds: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", "")) == "note_effort"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            kinds.add(node.args[0].value)
    return kinds


def test_the_body_carries_it_and_the_battery_can_displace_it() -> None:
    from core.state.aura_state import AuraState
    from core.subject.state import feature_names, perturb, read_core_state

    columns = feature_names()
    assert "I.exertion" in columns
    index = columns.index("I.exertion")

    state = AuraState.default()
    before = read_core_state(state).vector()[index]
    assert perturb(state, "I", 0.15)
    after = read_core_state(state).vector()[index]
    assert after > before, "the one body channel an experiment leaves free did not move"


def test_working_harder_than_she_has_lately_is_noticed_when_it_happens_and_not_on_every_cycle() -> None:
    """Run through her phase. This looked for a line of the phase's source, and that line went on 13 December."""
    import asyncio
    from types import SimpleNamespace

    from core.phases.proprioceptive_loop import ProprioceptiveLoop
    from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope
    from core.soma.fatigue import reset_for_test
    from core.state.aura_state import AuraState

    reset_for_test()
    seen: list[list[float]] = []

    async def live() -> None:
        phase, state = ProprioceptiveLoop(SimpleNamespace(get=lambda name, default=None: default)), AuraState.default()
        with resource_observer_scope(SimulatedResourceObserver(cpu_percent=1.0, memory_percent=2.0, thermal_level=0)):
            for units in [1.0, 1.1, 0.9, 1.0, 1.05, 0.95] * 8 + [6.0, 6.0, 1.0, 8.0]:
                for kind, cost in UNIT_COST.items():
                    note_effort(kind, units * cost)
                state = await phase.execute(state)
                seen.append([item["intensity"] for item in state.world.recent_percepts if item.get("source") == "her_own_work"])

    try:
        asyncio.run(live())
    finally:
        reset_for_test()
    ordinary = len(seen[-5])
    hard, as_hard, rested, harder = (len(item) - ordinary for item in seen[-4:])
    assert (hard, as_hard, rested, harder) == (1, 1, 1, 2)
    assert ordinary <= 2, "a steady life is not a string of alarms"
    assert seen[-1][-1] == pytest.approx(EffortLedger.exertion({kind: 8.0 * cost for kind, cost in UNIT_COST.items()}))
