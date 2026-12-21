"""A message that only asks whether something is true is answered by her runtime, from what her sources said of it
(core/conversation/what_her_check_found.py). Until 21 December 2026 her model was handed the readings and worked the verdict
out again."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.conversation import what_her_check_found
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

pytestmark = pytest.mark.unit

ASKED = "Is it true that the Titanic sank in 1912?"
WIKIPEDIA = "https://en.wikipedia.org/wiki/Titanic"
BRITANNICA = "https://www.britannica.com/topic/Titanic"
NOAA = "https://www.noaa.gov/rms-titanic"
SAYS_SO = "On April 15, 1912, the Titanic sank after striking an iceberg."
ALSO = "The Titanic sank in the North Atlantic on 15 April 1912."
OTHERWISE = "The Titanic sank in the North Atlantic on 15 April 1911."


class _Page:
    def __init__(self, url: str, text: str) -> None:
        self.NAME, self.url, self.text, self.read = url, url, text, 0

    def is_permitted(self, _policy) -> bool:
        return True

    async def lookup_material(self, _gateway, _terms, *, claim):
        from core.epistemics.what_she_has_verified import SourceReading

        self.read += 1
        return SourceReading.from_material(self.text, self.url)


@pytest.fixture
def pages(monkeypatch):
    from core.epistemics import epistemic_reach

    held: list[_Page] = []
    gateway = SimpleNamespace(policy=SimpleNamespace(read_hosts=frozenset(), mutate_hosts=frozenset()))
    engine = epistemic_reach.EpistemicReachEngine(gateway=gateway, sources=held)
    engine._sources = held
    monkeypatch.setattr(epistemic_reach, "get_epistemic_reach", lambda: engine)
    return held


@pytest.mark.parametrize(("said", "begins"), [
    ([(WIKIPEDIA, SAYS_SO), (BRITANNICA, ALSO)], "Yes. Two independent sources say so:"),
    ([(WIKIPEDIA, OTHERWISE), (BRITANNICA, OTHERWISE + " It was cold.")], "No. Two independent sources say otherwise:"),
    ([(WIKIPEDIA, SAYS_SO), (BRITANNICA, OTHERWISE)], "My sources disagree on it:"),
    ([(WIKIPEDIA, SAYS_SO)], "One source I count says so, and I found no second one to confirm it:"),
    ([(NOAA, OTHERWISE)], "One source I count says otherwise, and I found no second one to confirm it:"),
])
def test_what_her_sources_say_is_her_answer_with_each_one_quoted(pages, said, begins):
    pages.extend(_Page(url, text) for url, text in said)
    told = asyncio.run(what_her_check_found.tell(ASKED))
    assert told.startswith(begins)
    for url, _text in said:
        assert url in told


@pytest.mark.parametrize("message", [
    ASKED + " And who built it?", "Tell me about the Titanic.", "Is it true that 12 * 12 = 144?", "Is it true that you love me?",
])
def test_a_message_that_asks_anything_else_is_her_turns(pages, message):
    pages.extend([_Page(WIKIPEDIA, SAYS_SO), _Page(BRITANNICA, ALSO)])
    assert asyncio.run(what_her_check_found.tell(message)) == ""


def test_a_check_that_settles_nothing_goes_on_to_her_turn_without_reading_again(pages):
    from core.conversation.what_the_world_says import her_check_reads

    pages.append(_Page(WIKIPEDIA, "The Titanic was a ship."))

    async def turn():
        with bind_turn_evidence_custody(session_id="s", turn_id="t"):
            return await what_her_check_found.tell(ASKED), await her_check_reads(ASKED)

    told, beside_the_turn = asyncio.run(turn())
    assert told == "" and [source.location for source in beside_the_turn] == [WIKIPEDIA]
    assert pages[0].read == 1


def test_the_answer_is_typed_as_a_serialization_of_what_was_read():
    from interface.routes.chat import _verified_state_projection_authority
    from interface.routes.chat_turn_contract import _RUNTIME_GROUNDING_RESPONSE_PATHS

    assert _verified_state_projection_authority("verified_claim_check") == ("claim_check_serialization", "attested_source_readings")
    assert "verified_claim_check" in _RUNTIME_GROUNDING_RESPONSE_PATHS
