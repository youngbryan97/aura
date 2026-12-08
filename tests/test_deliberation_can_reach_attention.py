"""Deliberation produced nothing per turn, and what it produced went nowhere.

Three breaks between a depleted drive and an intention competing for attention.

The intention generator picks the most depleted drive and dispatches on its
name. Five drives exist and it had branches for three; the one it had no branch
for — growth — starts lowest and decays, so it is the most depleted on almost
every tick of an ordinary life. The assessment returned None every time it ran.

The urgency it would have carried was a constant per drive, so a drive one
point below the line asked as loudly as one empty for a week, and nothing about
her state could change how hard anything pressed.

And the initiative that survives governance is written to
`cognition.pending_initiatives`, while the workspace's bid for deliberation read
`cognition.active_goals`. The one thing deliberation produces within a turn
never reached attention.

Curiosity only asks while background work is allowed, and that policy reads the
host's live memory pressure. A test that leaves it unpinned is a reading of the
machine: it failed whenever something else on the host held more than four
fifths of memory, which looked like an order dependence. The tests pin it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.consciousness.workspace_feed import build_candidates
from core.phases.motivation_update import MotivationUpdatePhase
from core.state.aura_state import AuraState


def _phase() -> MotivationUpdatePhase:
    return MotivationUpdatePhase(SimpleNamespace(organs={}))


def test_the_drive_that_is_always_most_depleted_has_an_arm() -> None:
    state = AuraState.default()
    levels = {name: budget["level"] for name, budget in state.motivation.budgets.items()}
    assert min(levels, key=lambda k: levels[k]) == "growth", levels
    intention = _phase()._assess_needs(state)
    assert intention is not None, "the intention generator still cannot fire"
    assert intention["drive"] == "growth"


def _background_work(monkeypatch: pytest.MonkeyPatch, allowed: bool) -> None:
    import core.phases.motivation_update as motivation

    monkeypatch.setattr(motivation, "_background_curiosity_allowed", lambda: allowed)


def test_a_drive_produces_an_intention_where_something_of_hers_acts_on_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Curiosity asks to look into what she wants and growth to work on what is worst. Social and integrity asked for
    a sentence written in the phase until 8 December 2026 and now ask for nothing
    (tests/test_her_interests_and_goals_are_her_own.py)."""
    _background_work(monkeypatch, True)
    phase = _phase()
    for name in AuraState.default().motivation.budgets:
        state = AuraState.default()
        state.cognition.discourse_topic = "heat transfer"
        for other, budget in state.motivation.budgets.items():
            budget["level"] = 5.0 if other == name else 95.0
        intention = phase._assess_needs(state)
        if name in ("energy", "social", "integrity"):
            # Energy is the threshold's own input rather than a need with a goal of its own.
            assert intention is None, f"{name} asked for {intention}"
            continue
        assert intention is not None, f"{name} is depleted and asks for nothing"
        assert intention["drive"] == name


def test_curiosity_waits_while_background_work_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate is real: a host under pressure defers curiosity rather than dropping the drive."""
    _background_work(monkeypatch, False)
    state = AuraState.default()
    for other, budget in state.motivation.budgets.items():
        budget["level"] = 5.0 if other == "curiosity" else 95.0
    assert _phase()._assess_needs(state) is None


def test_a_blocked_reserve_leaves_the_next_measured_need_available(monkeypatch) -> None:
    _background_work(monkeypatch, False)
    state = AuraState.default()
    state.motivation.budgets["curiosity"]["level"] = 0.0
    state.motivation.budgets["social"] = {"level": 6.0, "capacity": 10.0}
    state.motivation.budgets["integrity"]["level"] = 40.0

    intention = _phase()._assess_needs(state)

    # Curiosity waits, social and integrity have no act, and growth (half full by default) is next.
    assert intention["drive"] == "growth"
    assert intention["reserve_threshold_percent"] == 65.0
    assert state.motivation.budgets["curiosity"]["level"] == 0.0


def test_curiosity_waits_for_a_subject_even_when_background_work_is_available(monkeypatch) -> None:
    import core.phases.motivation_update as motivation

    _background_work(monkeypatch, True)
    monkeypatch.setattr(motivation, "_what_she_wants_most", lambda: "")
    state = AuraState.default()
    for name, budget in state.motivation.budgets.items():
        budget["level"] = 5.0 if name == "curiosity" else 95.0

    assert state.motivation.latent_interests == []
    assert _phase()._assess_needs(state) is None
    state.cognition.discourse_topic = "how crystals grow"
    assert _phase()._assess_needs(state)["goal"].endswith("how crystals grow")


def test_urgency_rises_with_how_badly_the_moment_is_going() -> None:
    phase = _phase()
    calm = AuraState.default()
    calm.cognition.coherence_score = 1.0
    rough = AuraState.default()
    rough.cognition.coherence_score = 0.3
    assert phase._assess_needs(rough)["urgency"] > phase._assess_needs(calm)["urgency"]


def test_what_she_decides_to_work_on_is_read_off_what_is_worst() -> None:
    phase = _phase()
    incoherent = AuraState.default()
    incoherent.cognition.coherence_score = 0.2
    unstable = AuraState.default()
    unstable.identity.stability = 0.2
    assert phase._assess_needs(incoherent)["goal"] != phase._assess_needs(unstable)["goal"]


def test_an_initiative_can_compete_for_attention() -> None:
    state = AuraState.default()
    state.cognition.pending_initiatives = [
        {"goal": "work out why that answer was wrong", "urgency": 0.6}
    ]
    bids = [b for b in build_candidates(state) if getattr(b, "source", "") == "deliberation"]
    assert bids, "an initiative still cannot reach the workspace"
    assert bids[0].priority == pytest.approx(0.6)


def test_the_urgency_gate_can_be_passed_by_a_real_situation() -> None:
    """Below 0.3 the will defers an initiative, and it used to sit at 0.14."""
    phase = _phase()
    rough = AuraState.default()
    rough.cognition.coherence_score = 0.3
    assert phase._assess_needs(rough)["urgency"] >= 0.3


def test_the_world_and_the_feelings_reach_what_she_decides() -> None:
    """A moment goes badly when the world surprises her or something hurts.

    Deliberation could see the argument coming apart and could not see either
    of the other two, so neither the world model nor affect could reach it.
    """
    phase = _phase()
    calm = AuraState.default()
    afraid = AuraState.default()
    afraid.affect.emotions["fear"] = 0.8
    assert phase._assess_needs(afraid)["urgency"] > phase._assess_needs(calm)["urgency"]

    # And which of the five readings is worst is what she names.
    incoherent = AuraState.default()
    incoherent.cognition.coherence_score = 0.1
    assert "coherence" in phase._assess_needs(incoherent)["goal"]
    assert "bothering" in phase._assess_needs(afraid)["goal"]


def test_a_strong_recollection_is_worth_working_on() -> None:
    """Retrieval scores how well each recollection matched; nothing read it."""
    phase = _phase()
    state = AuraState.default()
    state.cognition.long_term_memory = ["a weak note", "the thing that answers it"]
    state.cognition.memory_scores = [0.1, 0.9]
    assert "the thing that answers it" in phase._assess_needs(state)["goal"]

    state.cognition.memory_scores = [0.01, 0.02]
    assert "the thing that answers it" not in phase._assess_needs(state)["goal"]


def test_the_world_model_is_shown_what_arrived_not_only_how_much() -> None:
    from core.state.percepts import emit_percept
    from core.world_model.observe_cycle import observation_of

    quiet = AuraState.default()
    loud = AuraState.default()
    emit_percept(loud.world, "interaction", content="a message", intensity=0.9)
    assert not (observation_of(quiet) == observation_of(loud)).all()

    recalled = AuraState.default()
    recalled.cognition.long_term_memory = ["the answer"]
    recalled.cognition.memory_scores = [0.8]
    assert not (observation_of(quiet) == observation_of(recalled)).all()


def test_the_body_the_substrate_and_novelty_reach_it_too() -> None:
    """The inputs an organism throttles its plans by.

    Deliberation could not see how unsettled the continuous process underneath
    was, what the work was costing her, or whether the moment was unlike
    anything she had met — three readings that already existed and that nothing
    consulted here.
    """
    phase = _phase()
    footing = phase._footing(AuraState.default())
    for name in (
        "how unsettled the thinking underneath is",
        "what this is costing me",
        "how unlike anything I know this is",
    ):
        assert name in footing, name

    tired = AuraState.default()
    tired.soma.exertion = 0.7
    assert "costing" in phase._assess_needs(tired)["goal"]
    assert phase._assess_needs(tired)["urgency"] > phase._assess_needs(AuraState.default())[
        "urgency"
    ]


def test_every_footing_is_a_reading_of_a_different_domain() -> None:
    """Eight readings, and no two of them the same channel twice."""
    phase = _phase()
    assert len(phase._footing(AuraState.default())) == 8


def test_the_deliberation_probe_reaches_the_drive_that_decides() -> None:
    """Two of its columns named budgets that have never existed.

    The schema listed `rest` and `creation`; the state carries curiosity,
    energy, growth, integrity and social. So two of deliberation's columns were
    a constant zero, and the probe that displaces this domain moved neither
    growth — the drive that is most depleted on almost every tick and therefore
    decides what she does — nor integrity or energy. A displacement that cannot
    reach the drive that decides is one deliberation cannot notice.
    """
    from core.subject.state import _DRIVES, feature_names, perturb, read_core_state

    budgets = set(AuraState.default().motivation.budgets)
    assert set(_DRIVES) == budgets, f"{set(_DRIVES) ^ budgets}"

    names = feature_names()
    state = AuraState.default()
    before = read_core_state(state).vector()
    assert perturb(state, "D", 0.15)
    after = read_core_state(state).vector()
    moved = {names[i] for i in range(len(names)) if abs(after[i] - before[i]) > 1e-9}
    assert "D.drive_growth" in moved
    assert state.motivation.budgets["growth"]["level"] > 50.0


def test_deliberation_has_a_column_for_how_hard_it_is_pressing() -> None:
    """The load is a count, and an intention every turn left it flat.

    Its urgency tracked the coherence, the surprise, the distress, the strain
    and the novelty of the moment, and none of that could reach deliberation's
    own state — so every edge into this domain measured zero while five domains
    were changing what it decided.
    """
    from core.subject.state import feature_names, read_core_state

    names = feature_names()
    assert "D.initiative_urgency" in names
    index = names.index("D.initiative_urgency")

    phase = _phase()
    calm = AuraState.default()
    rough = AuraState.default()
    rough.cognition.coherence_score = 0.2
    for state in (calm, rough):
        state.cognition.pending_initiatives = [dict(phase._assess_needs(state))]

    quiet = read_core_state(calm).vector()[index]
    pressed = read_core_state(rough).vector()[index]
    assert pressed > quiet > 0.0


def test_a_fruitless_recall_still_cost_the_search() -> None:
    """Reported after the early return, an empty recall cost nothing at all."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[1] / "core" / "phases" / "memory_retrieval.py"
    ).read_text()
    at_report = source.index('note_effort("recall"')
    at_return = source.index("if not memories:")
    assert at_report < at_return, "the recall effort is reported only on success again"
