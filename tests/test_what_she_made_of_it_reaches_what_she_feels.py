"""An appraisal that lands moves the feelings she has, once, and a person she knows has a stake in it.

On 22 December 2026 an insult was worked out as -0.06, a kind word as +0.10,
both were reported as landed, and her valence came out the same for every
message. The appraisal went to an engine her state does not read.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.affect import what_she_made_of_it
from core.affect.what_she_made_of_it import felt_into
from core.container import ServiceContainer
from core.interiority import service as service_module
from core.interiority import what_a_turn_did as turn
from core.interiority.ledger import RelationalLedger
from core.interiority.service import InteriorityService
from core.interiority.stakes import StakeFeed
from core.kernel import turn_door
from core.phases.affect_update import PERCEPT_GAIN, AffectUpdatePhase, bump_emotion
from core.phenomenal_substrate import attachment
from core.phenomenal_substrate.experience_engine import PhenomenalEngine
from core.state.aura_state import AuraState

THANKS = "You found the leak in my roof, and I am so grateful to you."
INSULT = "You are hopeless, and I cannot stand talking to you."
NEWS = "The bakery burned down last night."
FEELINGS = {
    THANKS: {"gratitude": 0.9, "admiration": 0.4},
    INSULT: {"anger": 0.7, "annoyance": 0.6},
    NEWS: {"sadness": 0.8, "grief": 0.5},
}


@pytest.fixture
def her(monkeypatch):
    """Her interior service, her affect engine and her record of people, with the readings of three messages given."""
    from core.affect.damasio_v2 import AffectEngineV2

    attachment.reset_for_test()
    service = InteriorityService(ledger=RelationalLedger())
    for about in (turn.HER_LAST_ANSWER, "ines:wellbeing"):  # what she could do about it is known, so nothing is guessed
        service.ledger.notes.note_action_model(about, total_actions=2, own_actions=1)
    services = {"affect_engine": AffectEngineV2(), "phenomenal_engine": PhenomenalEngine()}
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None, **_: services.get(name, default))
    monkeypatch.setattr(service_module, "_SERVICE", service)
    monkeypatch.setattr(turn, "her_turn_reader", lambda: object())

    def reading(message, **_):
        return turn.TurnReading(FEELINGS[message], addressed_to_her=message is not NEWS, confidence=0.9)

    monkeypatch.setattr(turn, "read_turn", reading)
    yield service
    attachment.reset_for_test()


def _felt(message: str, *, replied: bool = True) -> float:
    """How far her valence moves when her feelings take in what this message was appraised as."""
    state = AuraState.default()
    phase = AffectUpdatePhase(SimpleNamespace())
    phase._ensure_affect_schema(state.affect)
    phase._derive_metrics(state.affect)
    before = state.affect.valence
    history = [{"role": "user", "content": "Is it dry?"}, {"role": "assistant", "content": "It is."}] if replied else []
    asyncio.run(turn_door.appraise_the_turn("ines", message, observed_at=1000.0, history=history))
    assert felt_into(state.affect, fold=phase._fold_substrate_into_emotions, bump=bump_emotion, gain=PERCEPT_GAIN) == 1
    phase._derive_metrics(state.affect)
    return state.affect.valence - before


def test_thanks_and_an_insult_leave_her_feeling_differently(her) -> None:
    thanks, insult = _felt(THANKS), _felt(INSULT)
    assert thanks > 0.0 > insult


def test_what_landed_is_felt_once(her) -> None:
    _felt(THANKS)
    assert not what_she_made_of_it._LANDED


def test_with_no_answer_of_hers_there_is_nothing_of_hers_to_thank(her) -> None:
    assert _felt(THANKS, replied=False) < _felt(THANKS)


def test_news_of_somebody_she_knows_matters_more_than_news_of_a_stranger(her) -> None:
    of_a_stranger = _felt(NEWS)
    for _ in range(20):
        attachment.get_attachments().heard("ines", evidence_id="earlier", warmth=0.6, hostility=0.0)
    StakeFeed(her.ledger).refresh(force=True)
    assert _felt(NEWS) < of_a_stranger - 0.01


def test_every_engine_reads_the_one_record_of_people(her) -> None:
    attachment.get_attachments().heard("ines", evidence_id="m1", warmth=0.8, hostility=0.0)
    assert PhenomenalEngine().attachments.state_for("ines") is PhenomenalEngine().attachments.state_for("ines")
    assert PhenomenalEngine().attachments.state_for("ines").heard == 1


def test_a_bond_follows_what_they_showed_her() -> None:
    record = attachment.AttachmentSystem()
    for n in range(12):
        record.heard("kind", evidence_id=f"k{n}", warmth=0.8, hostility=0.0)
        record.heard("plain", evidence_id=f"p{n}", warmth=0.0, hostility=0.0)
        record.heard("rude", evidence_id=f"r{n}", warmth=0.0, hostility=0.8)
    kind, plain, rude = (record.state_for(who) for who in ("kind", "plain", "rude"))
    assert kind.attachment > plain.attachment > rude.attachment
    assert plain.trust == pytest.approx(0.5) and plain.familiarity == kind.familiarity
    open_before = rude.rupture
    record.heard("rude", evidence_id="sorry", warmth=0.9, hostility=0.0)
    assert rude.rupture < open_before and rude.repair_history > 0.0


def test_what_people_are_to_her_is_kept_across_her_restarts() -> None:
    from core.self import what_came_before

    assert what_came_before._KEPT[attachment.__name__] == "_LEDGER"
    record = attachment.AttachmentSystem()
    for n in range(5):
        record.heard("ines", evidence_id=f"m{n}", warmth=0.7, hostility=0.1)
    back = what_came_before._decode(what_came_before._encode(record))
    assert back.state_for("ines") == record.state_for("ines")
    assert back.events == record.events and back.events.maxlen == record.events.maxlen
