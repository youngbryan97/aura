"""A memory that comes back brings the feeling it was stored with.

Recall tells the affect phase that something came back, and how good or bad the
memory was. The phase read the first and not the second, so a wedding and a
funeral raised her sadness and her joy by the same amount.
"""

from __future__ import annotations

import pytest

from core.phases.affect_update import AffectUpdatePhase
from core.state.aura_state import AuraState
from core.state.percepts import emit_percept


def _moved(feeling: float | None, kind: str = "memory_replay") -> dict[str, float]:
    """What one percept did to each of her feelings, through the phase that feels it for real."""
    state = AuraState.default()
    before = {name: float(value) for name, value in state.affect.emotions.items()}
    said = {} if feeling is None else {"feeling": feeling}
    percept = emit_percept(state.world, kind, content="that afternoon", intensity=0.9, source="memory_retrieval", **said)
    AffectUpdatePhase(None)._process_percepts(state.affect, [percept])
    return {name: float(value) - before.get(name, 0.0) for name, value in state.affect.emotions.items()}


def test_a_happy_memory_gladdens_her_and_a_sad_one_saddens_her() -> None:
    happy, sad = _moved(0.9), _moved(-0.9)
    assert happy["joy"] > 3 * happy["sadness"]
    assert sad["sadness"] > 3 * sad["joy"]
    assert happy["joy"] > sad["joy"] and sad["sadness"] > happy["sadness"]


def test_the_stronger_the_feeling_it_had_the_more_of_it_comes_back() -> None:
    joys = [_moved(feeling)["joy"] for feeling in (0.0, 0.3, 0.6, 1.0)]
    assert joys == sorted(joys) and joys[-1] > joys[0]


@pytest.mark.parametrize("feeling", [-0.9, 0.0, 0.9])
def test_any_memory_brings_most_of_its_nostalgia(feeling: float) -> None:
    assert _moved(feeling)["nostalgia"] > 0.7 * _moved(None)["nostalgia"] > 0.0


def test_a_percept_that_does_not_say_how_it_felt_is_felt_as_before() -> None:
    plain = _moved(None)
    assert plain["joy"] == pytest.approx(plain["trust"], rel=0.5) and plain["sadness"] > 0.0
    assert _moved(float("nan")) == plain


def test_recall_says_how_the_memory_felt_and_she_meets_it_the_same_way() -> None:
    """Recall feels what has arrived on a copy first, by the same rule."""
    from core.phases.memory_retrieval import as_she_meets_it

    met = {}
    for feeling in (-0.9, 0.9):
        state = AuraState.default()
        emit_percept(state.world, "memory_replay", content="that afternoon", intensity=0.9, source="memory_retrieval", feeling=feeling)
        met[feeling] = as_she_meets_it(state).emotions
    assert met[0.9]["joy"] > met[-0.9]["joy"] and met[-0.9]["sadness"] > met[0.9]["sadness"]
