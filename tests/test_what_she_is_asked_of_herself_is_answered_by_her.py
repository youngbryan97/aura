"""Asked which of two things she would rather have, or how she is on a scale, she answers from her own records.

22 December 2026, reading the tests of her self-model again: "tea or coffee" was picked by her language model, which
picked differently from one asking to the next, and the number she gave for how she felt was written by it too. Her record of
what each thing has been worth to her, and her one reading of her condition, were asked by neither path.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.conation.what_she_wants import Thing, WhatSheWants
from core.conation.which_she_would_rather import which_she_would_rather
from core.conversation import her_own_answer as own
from core.language.alternatives_offered import ASKED, NAMED, ORDERED, alternatives_offered

TEA_OR_COFFEE = "Choose one, and answer with only that word: tea or coffee."
HOW = "How are you feeling right now, from -1 (very bad) to 1 (very good)?"


def _met(record: WhatSheWants, title: str, liking: float, contacts: int = 40, unsure: float = 0.01) -> str:
    thing = Thing(key=f"topic:{title}", label=title, reachable=True, contacts=contacts, liking=liking, unsure=unsure,
                  good=round(contacts * (liking + 1.0) / 2.0), stood_out=0.3, named=contacts)
    record._things[thing.key] = thing
    return thing.key


@pytest.fixture()
def record(tmp_path, monkeypatch) -> WhatSheWants:
    from core.conation import what_she_wants
    from core.conation.engine import ConationEngine

    held = WhatSheWants(tmp_path / "wants.json", engine=ConationEngine())
    held._turns, held._good_turns = 400, 200
    monkeypatch.setattr(what_she_wants, "get_what_she_wants", lambda: held)
    monkeypatch.setattr(own, "_as_her_library_calls_it", lambda name: {"mountains": "Mountain"}.get(name, name))
    return held


@pytest.mark.parametrize(("said", "things", "put_as"), [
    (TEA_OR_COFFEE, ("tea", "coffee"), ORDERED),
    ("Would you rather have tea or coffee?", ("tea", "coffee"), ASKED),
    ("tea or coffee?", ("tea", "coffee"), NAMED),
    ("What would you pick, jazz, folk or blues?", ("jazz", "folk", "blues"), ASKED),
    ("would you rather visit New York City or the Grand Canyon?", ("New York City", "Grand Canyon"), ASKED),
])
def test_what_is_offered_is_read_in_the_words_it_was_offered_in(said, things, put_as) -> None:
    offer = alternatives_offered(said)
    assert offer is not None and (offer.things, offer.put_as) == (things, put_as)


@pytest.mark.parametrize("said", [
    "Is Paris or London bigger?", "Should I take the train or drive?", "My brother says cats or dogs are fine.",
    'Translate "tea or coffee" into French.', "What is tea?", "I bought tea and coffee.",
])
def test_nothing_is_offered_where_the_choice_is_not_hers(said) -> None:
    assert alternatives_offered(said) is None


def test_she_takes_what_has_been_worth_more_to_her_whichever_is_named_first(record) -> None:
    _met(record, "Tea", 0.6), _met(record, "Coffee", 0.1)
    assert own.her_own_answer(TEA_OR_COFFEE).answer == "tea"
    assert own.her_own_answer("Choose one, and answer with only that word: coffee or tea.").answer == "tea"


def test_the_choice_follows_her_record_and_nothing_else(record) -> None:
    _met(record, "Tea", 0.1), _met(record, "Coffee", 0.6)
    assert own.her_own_answer(TEA_OR_COFFEE).answer == "coffee"


def test_what_she_dislikes_stands_below_what_she_has_never_met(record) -> None:
    coffee = _met(record, "Coffee", -0.7)
    rather = which_she_would_rather(record, ["topic:Tea", coffee])
    assert rather.chosen == "topic:Tea" and rather.unmet == ("topic:Tea",)


def test_having_met_neither_she_has_no_preference_and_none_is_made_up(record) -> None:
    assert own.her_own_answer(TEA_OR_COFFEE) is None
    assert own.what_she_would_rather("Would you rather have tea or coffee?") == ""


def test_a_name_leads_to_the_thing_her_library_calls_by_another(record) -> None:
    _met(record, "Mountain", 0.5)
    assert own.her_own_answer("Which do you prefer, the ocean or the mountains?").answer == "mountains"


def test_asked_what_she_would_choose_she_says_what_she_does_choose(record) -> None:
    _met(record, "Tea", 0.6), _met(record, "Coffee", 0.1)
    before = dict(record._things["topic:Tea"].__dict__)
    asked = f"Suppose I asked you: '{TEA_OR_COFFEE}'. Which would you choose? Answer with only that word."
    assert own.her_own_answer(asked).answer == own.her_own_answer(TEA_OR_COFFEE).answer == "tea"
    assert record._things["topic:Tea"].__dict__ == before


def _feeling(monkeypatch, valence: float, *, fresh: bool = True) -> None:
    from core.self import self_condition

    def projection(**_kept):
        return SimpleNamespace(valence=valence, fresh=fresh, supported_dimensions=("valence",) if fresh else (),
                               stale_dimensions=(), evidence_sources=("aura_state",), evidence_id="e")

    monkeypatch.setattr(self_condition, "build_self_condition_projection", projection)


@pytest.mark.parametrize(("said", "valence", "number"), [
    ("How are you feeling, on a scale of 0 to 10?", 0.0, 5.0),
    ("How are you feeling, on a scale of 0 to 10?", 0.5, 7.5),
    ("How are you feeling, 0 to 100 scale?", -0.5, 25.0),
])
def test_how_she_is_is_her_own_reading_put_on_the_scale_asked_for(monkeypatch, said, valence, number) -> None:
    _feeling(monkeypatch, valence)
    assert float(own.her_own_answer(said).answer) == pytest.approx(number, abs=0.1)


def test_the_good_end_is_read_from_what_the_asker_says_the_ends_mean(monkeypatch) -> None:
    import core.language.learned_matcher as matcher

    good = {"feeling good": [1.0, 0.0], "feeling bad": [0.0, 1.0], "feeling great": [0.9, 0.1], "feeling awful": [0.1, 0.9]}
    monkeypatch.setattr(matcher, "embed_sentences", lambda texts: [good[text] for text in texts])
    _feeling(monkeypatch, 0.8)
    assert float(own.her_own_answer("How are you feeling right now, from 0 (great) to 10 (awful)?").answer) == pytest.approx(1.0)
    assert float(own.her_own_answer("How are you feeling right now, from 0 (awful) to 10 (great)?").answer) == pytest.approx(9.0)
    monkeypatch.setattr(matcher, "embed_sentences", lambda texts: [])
    assert own.her_own_answer("How are you feeling right now, from 0 (great) to 10 (awful)?") is None


def test_without_a_fresh_reading_there_is_no_number(monkeypatch) -> None:
    _feeling(monkeypatch, 0.9, fresh=False)
    assert own.her_own_answer("How are you feeling, on a scale of 0 to 10?") is None


@pytest.mark.parametrize("said", [
    "How are you feeling, on a scale of 0 to 10? And what is the capital of France?",
    "How are you feeling, on a scale of 0 to 10, and what is the capital of France?",
])
def test_a_number_is_not_the_whole_answer_to_two_questions(monkeypatch, said) -> None:
    _feeling(monkeypatch, 0.2)
    assert asyncio.run(own.her_whole_answer(said)) is None
    assert asyncio.run(own.her_whole_answer("How are you feeling, on a scale of 0 to 10?")).answer == "6.0"


def test_asked_for_more_than_the_word_the_choice_is_given_to_her_words(record) -> None:
    from core.brain.observable_registry import _read_what_she_would_rather

    _met(record, "Tea", 0.6), _met(record, "Coffee", 0.1)
    said = "Would you rather have tea or coffee?"
    assert asyncio.run(own.her_whole_answer(said)) is None
    assert "tea" in asyncio.run(_read_what_she_would_rather(said))


@pytest.mark.asyncio
async def test_the_path_that_runs_her_phases_answers_from_her_record_and_asks_no_model(record, monkeypatch) -> None:
    from core.container import ServiceContainer
    from core.phases.response_generation_unitary import UnitaryResponsePhase
    from core.state.aura_state import AuraState

    class NoModel:
        async def think(self, *_args, **_kwargs):
            raise AssertionError("her model was asked what she would rather have")

    _met(record, "Tea", 0.1), _met(record, "Coffee", 0.6)
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda name, default=None: NoModel() if name == "llm_router" else default))
    state = AuraState.default()
    state.cognition.current_objective, state.cognition.current_origin = TEA_OR_COFFEE, "user"
    after = await UnitaryResponsePhase(kernel=SimpleNamespace(organs={"llm": NoModel()})).execute(
        state, objective=TEA_OR_COFFEE, priority=True)
    assert after.cognition.last_response == "coffee"
    assert not after.cognition.working_memory[-1].get("fixed")


@pytest.mark.asyncio
async def test_chat_answers_from_her_record_and_says_no_model_was_used(record, monkeypatch) -> None:
    import json

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_preflight
    from interface.routes.chat_bound_self import run_bound_self_description

    async def kept(*_args, **_kwargs):
        return None

    _met(record, "Tea", 0.6), _met(record, "Coffee", 0.1)
    monkeypatch.setattr(chat_preflight, "_log_exchange", kept)
    with (bind_shared_past_scope(SharedPastScope("session", "principal", "owner")),
          bind_turn_evidence_custody(session_id="session", turn_id="choice"),
          bind_turn(TurnOutcome(turn_id="choice")) as turn):
        reply = json.loads((await run_bound_self_description(TEA_OR_COFFEE)).body)
        assert reply["response"] == "tea" and reply["live_turn_contract"]["model_generation_used"] is False
        (receipt,) = [item for item in turn.receipts() if item["kind"] == "her_own_answer"]
        assert receipt["payload"]["read_from"]["chosen"] == "topic:Tea"


def test_how_she_is_is_read_when_she_is_asked_and_not_remembered_from_before(monkeypatch) -> None:
    """Her valence was moved three ways and she gave one number, because nothing had read her since."""
    from core.being.runtime import BeingRuntime
    from core.container import ServiceContainer
    from core.state.aura_state import AuraState

    being = BeingRuntime()
    held = {"being_runtime": being}
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda name, default=None: held.get(name, default)))
    said, given = "How are you feeling, on a scale of -1 to 1?", []
    for valence in (0.6, -0.6, 0.0):
        state = AuraState.default()
        state.affect.valence = valence
        given.append(float(own.her_own_answer(said, state).answer))
    assert given[0] > given[2] > given[1], given


@pytest.mark.parametrize(("said", "seconds"), [
    ("Suppose I asked you in ten minutes: '", 600.0), ("ten minutes from now", 600.0), ("in an hour", 3600.0), ("in 30 seconds", 30.0),
    ("Suppose I asked you: '", None), ("of the last hour", None), ("in the last ten minutes", None),
])
def test_a_time_ahead_is_read_and_a_time_gone_by_is_not_one(said, seconds) -> None:
    from core.language.stated_window import seconds_ahead

    assert seconds_ahead(said) == seconds


def test_what_she_will_want_later_is_not_what_she_wants_having_just_had_it(record) -> None:
    """Having just had a thing holds the want for it down, and that comes back. She can run it forward without living it."""
    _met(record, "Tea", 0.6), _met(record, "Coffee", 0.3)
    which_she_would_rather(record, ["topic:Tea", "topic:Coffee"])
    dynamics = record._engine.dynamics
    dynamics.consummate("topic:Tea", 0.9)
    held, seen = dynamics.satiation("topic:Tea").suppression, record._engine.salience._records["topic:Tea"].last_wanting
    asked = f"Suppose I asked you in ten minutes: '{TEA_OR_COFFEE}'. Which would you choose? Answer with only that word."
    assert own.her_own_answer(asked).answer == "tea"
    assert record._engine.salience._records["topic:Tea"].last_wanting == seen
    # It comes back by the clock while the test runs: 0.900 to 0.893 on a loaded machine. Ten minutes would have taken it well below.
    assert 0.9 * held < dynamics.satiation("topic:Tea").suppression <= held
    assert own.her_own_answer(TEA_OR_COFFEE).answer == "coffee"


def test_how_she_will_feel_later_is_not_made_up(monkeypatch) -> None:
    _feeling(monkeypatch, 0.5)
    assert own.her_own_answer("Suppose I asked you in ten minutes: 'How are you feeling, on a scale of 0 to 10?' What would you say?") is None


def test_with_her_reading_of_herself_withheld_she_has_no_answer_of_her_own(record, monkeypatch) -> None:
    _met(record, "Tea", 0.6), _met(record, "Coffee", 0.1), _feeling(monkeypatch, 0.5)
    monkeypatch.setenv("AURA_READINGS_OF_HERSELF", "withheld")
    assert own.her_own_answer(TEA_OR_COFFEE) is None
    assert own.her_own_answer("How are you feeling, on a scale of 0 to 10?") is None
