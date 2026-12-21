"""L10: asked to check a claim, she checks it before she answers, and keeps what she read.

LIVE 2026-10-20, typed into her chat: "Is it true that the speed of light in a vacuum is exactly 299,792,458 metres per
second? Can you check that?" She answered from what she remembered. Her check (core/epistemics/epistemic_reach.py)
ran only on her own felt doubt, nothing read the request as asking for one, and her store of what she has verified had
never been written in her app.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

CLAIM = "the Eiffel Tower opened in 1889 in Paris"


@pytest.mark.parametrize(("typed", "claim", "points_back"), [
    ("Is it true that the speed of light in a vacuum is exactly 299,792,458 metres per second? Can you check that?",
     "the speed of light in a vacuum is exactly 299,792,458 metres per second", False),
    ("Check whether Canberra is the capital of Australia.", "Canberra is the capital of Australia", False),
    ("The Eiffel Tower is 330 metres tall. Can you verify that for me?", "The Eiffel Tower is 330 metres tall", False),
    ("Is it right? I read that Sydney is the capital of Australia.", "Sydney is the capital of Australia", False),
    ("Can you check that?", "", True),
    ("is that true?", "", True),
])
def test_a_request_to_check_and_what_it_asks_about(typed, claim, points_back):
    from core.language.search_request import asks_to_check

    asked = asks_to_check(typed)
    assert asked.asked and asked.claim == claim and asked.points_back is points_back


@pytest.mark.parametrize("typed", ["check my email", "Can you check the oven timer on my screen?", "how are you?",
                                   "What is the capital of Australia?"])
def test_not_a_request_to_check(typed):
    from core.language.search_request import asks_to_check

    assert not asks_to_check(typed).asked


class _Source:
    def __init__(self, url: str, evidence: str) -> None:
        self.NAME, self.url, self.evidence, self.asked = url, url, evidence, 0

    def is_permitted(self, _policy) -> bool:
        return True

    async def lookup_material(self, _gateway, _terms, *, claim):
        from core.epistemics.what_she_has_verified import SourceReading

        self.asked += 1
        return SourceReading.from_material(self.evidence, self.url)


def _engine(sources, monkeypatch):
    from core.epistemics import epistemic_reach

    gateway = SimpleNamespace(policy=SimpleNamespace(read_hosts=frozenset(), mutate_hosts=frozenset()))
    return epistemic_reach.EpistemicReachEngine(gateway=gateway, sources=sources)


def test_a_claim_she_is_asked_to_check_is_read_kept_and_not_fetched_again(monkeypatch):
    from core.conversation.what_the_world_says import her_check_reads
    from core.epistemics import epistemic_reach
    from core.epistemics.what_she_has_verified import VERIFIED, her_verified_facts

    sources = [_Source("https://en.wikipedia.org/wiki/Eiffel_Tower", "The Eiffel Tower in Paris opened in 1889."),
               _Source("https://www.culture.gouv.fr/eiffel", "In Paris the Eiffel Tower opened to the public in 1889.")]
    engine = _engine(sources, monkeypatch)
    read = epistemic_reach.check_asked(CLAIM, timeout_s=30.0, reach=engine)
    assert [v.source_url for v in read] == [s.url for s in sources]
    assert her_verified_facts().get(CLAIM).status == VERIFIED
    again = epistemic_reach.check_asked(CLAIM, timeout_s=30.0, reach=engine)
    assert len(again) == 1 and "verified before" in again[0].reason and [s.asked for s in sources] == [1, 1]
    monkeypatch.setattr(epistemic_reach, "get_epistemic_reach", lambda: engine)
    held = asyncio.run(her_check_reads(f"Is it true that {CLAIM}?"))
    assert [source.location for source in held] == [s.url for s in sources]
    assert all(source.origin.startswith("retained from ") for source in held)
    assert [s.asked for s in sources] == [1, 1]


def test_explicit_numeric_claim_check_reaches_chat_as_a_local_computation(monkeypatch):
    from core.conversation.what_the_world_says import her_check_reads
    from core.epistemics import epistemic_reach

    engine = _engine([], monkeypatch)
    monkeypatch.setattr(epistemic_reach, "get_epistemic_reach", lambda: engine)
    monkeypatch.setattr(engine, "_resolve_gateway", lambda: pytest.fail("exact arithmetic should resolve before web"))

    (proof,) = asyncio.run(her_check_reads("Is it true that 9007199254740993 + 1 = 9007199254740992?"))

    assert proof.location == "program:arithmetic"
    assert proof.origin == "computed by exact arithmetic. Claim standing: refuted"
    assert proof.text == "The two sides evaluate exactly to 9007199254740994 and 9007199254740992."


@pytest.mark.asyncio
@pytest.mark.parametrize("advisory", [False, True])
async def test_desktop_arithmetic_check_records_the_answer_before_any_external_read(monkeypatch, advisory):
    from core.conversation import what_the_world_says as world
    from core.conversation.session_scope import solved_answers
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_world_sources
    from core.runtime.what_this_turn_asks import Asked, hold, in_request_reading
    from interface.routes import chat_desktop_evidence as route

    async def web(*args, **kwargs):
        pytest.fail("arithmetic preflight reached external retrieval")

    monkeypatch.setattr(world, "gather_world_evidence", web)
    monkeypatch.setattr(route, "_collect_desktop_required_search_evidence", web)

    question = "Is it true that (0.1 + 0.2) / 0.3 = 1?"
    with bind_turn_evidence_custody(session_id="exact", turn_id="check") as custody, in_request_reading():
        if advisory:
            hold(Asked(question, "program", "act"))
        assert await route._what_the_world_says_for_the_turn(question, question, session_id="exact") == (None, question)
        assert turn_world_sources()[0]["location"] == "program:arithmetic"
        assert solved_answers()["exact arithmetic"] == "The equality holds. The two sides evaluate exactly to 1 and 1."
        answer = custody.complete_answer(question)
        assert answer is not None and answer.text == solved_answers()["exact arithmetic"]
        assert answer.status == "verified_arithmetic_claim" and answer.confidence == "computed"
        assert custody.complete_answer(question + " Look up the Eiffel Tower too.") is None

    assert world.explicit_arithmetic_read(question + " Look up the Eiffel Tower too.") is None
    assert world.explicit_arithmetic_read(question + " https://example.org/other") is None


def test_copied_material_is_one_source_and_stays_one_after_reopening(monkeypatch, tmp_path):
    from core.epistemics.epistemic_reach import check_asked
    from core.epistemics import what_she_has_verified as verified
    from core.runtime.atomic_writer import flush_writes_behind

    path = tmp_path / "facts.json"
    store = verified.VerifiedFacts(path)
    monkeypatch.setattr(verified, "her_verified_facts", lambda: store)
    text = "The Eiffel Tower in Paris opened in 1889."
    readings = [_Source("https://en.wikipedia.org/wiki/Eiffel_Tower", text),
                _Source("https://www.culture.gouv.fr/eiffel", text.replace(" in ", "\n in ", 1))]
    engine = _engine(readings, monkeypatch)
    assert len(check_asked(CLAIM, timeout_s=5, reach=engine)) == 2
    fact = store.get(CLAIM)
    assert fact.status == verified.SINGLE_SOURCE
    assert len({read.source_digest for read in fact.attestations}) == 1
    assert fact.attestations[0].source_digest
    flush_writes_behind()
    assert verified.VerifiedFacts(path).get(CLAIM).status == verified.SINGLE_SOURCE


def test_different_excerpts_from_one_document_cannot_corroborate_each_other(monkeypatch, tmp_path):
    from core.epistemics.epistemic_reach import check_asked
    from core.epistemics import what_she_has_verified as verified

    store = verified.VerifiedFacts(tmp_path / "facts.json")
    monkeypatch.setattr(verified, "her_verified_facts", lambda: store)
    passages = ("The Eiffel Tower in Paris opened in 1889.",
                "In Paris the Eiffel Tower opened to the public in 1889.")
    material = " ".join(passages)

    class MaterialSource(_Source):
        async def lookup_material(self, _gateway, _terms, *, claim):
            return verified.SourceReading.from_material(material, self.url, excerpt=self.evidence)

    adapters = [MaterialSource("https://en.wikipedia.org/wiki/Eiffel_Tower", passages[0]),
                MaterialSource("https://www.culture.gouv.fr/eiffel", passages[1])]
    reads = check_asked(CLAIM, timeout_s=5, reach=_engine(adapters, monkeypatch))
    # The one document they both hold settles it for each, by the first of its sentences that does.
    assert [item.evidence_excerpt for item in reads] == [passages[0]] * 2
    stored = store.get(CLAIM)
    assert stored.status == verified.SINGLE_SOURCE
    assert {item.source_digest for item in stored.attestations} == {verified.source_text_digest(material)}


def test_a_later_independent_contradiction_reaches_the_reply_after_agreement(monkeypatch):
    from core.conversation import what_the_world_says
    from core.epistemics import epistemic_reach
    from core.epistemics.what_she_has_verified import DISPUTED, her_verified_facts

    readings = [
        _Source("https://en.wikipedia.org/wiki/Eiffel_Tower", "The Eiffel Tower in Paris opened in 1889."),
        _Source("https://www.culture.gouv.fr/eiffel", "In Paris the Eiffel Tower opened to the public in 1889."),
        _Source("https://www.britannica.com/topic/Eiffel-Tower", "The Eiffel Tower opened in 1890 in Paris."),
    ]
    engine = _engine(readings, monkeypatch)
    monkeypatch.setattr(epistemic_reach, "get_epistemic_reach", lambda: engine)
    found = asyncio.run(what_the_world_says.her_check_reads(f"Is it true that {CLAIM}? Can you check that?"))
    assert [source.location for source in found] == [source.url for source in readings]
    assert her_verified_facts().get(CLAIM).status == DISPUTED
    assert all("Claim standing: disputed" in source.origin for source in found)


def test_what_contradicts_a_claim_somebody_else_made_is_no_correction_of_hers(monkeypatch):
    from core.epistemics.epistemic_reach import check_asked

    engine = _engine([_Source("https://en.wikipedia.org/wiki/Australia", "The capital of Australia is Canberra, not Sydney.")],
                     monkeypatch)
    check_asked("Sydney is the capital of Australia", timeout_s=30.0, reach=engine)
    assert engine.pending_corrections() == 0


def test_her_answer_is_given_what_her_check_read(monkeypatch):
    from core.conversation import what_the_world_says
    from core.epistemics import epistemic_reach

    engine = _engine([_Source("https://en.wikipedia.org/wiki/Eiffel_Tower", "The Eiffel Tower in Paris opened in 1889.")],
                     monkeypatch)
    monkeypatch.setattr(epistemic_reach, "get_epistemic_reach", lambda: engine)
    found = asyncio.run(what_the_world_says.her_check_reads(f"Is it true that {CLAIM}? Can you check that?"))
    assert len(found) == 1 and found[0].location.endswith("Eiffel_Tower") and "1889" in found[0].text
    # Said as what it was: a page fetched from the web, and when (LIVE 2026-11-10 she answered that she had no live web
    # search, of a page her check had just read live).
    assert "fetched from the web at " in found[0].origin and "for her check" in found[0].origin
    assert __import__("time").strftime("%d %B %Y") in found[0].origin
    assert asyncio.run(what_the_world_says.her_check_reads("How are you today?")) == []


def test_her_desktop_turn_is_given_what_was_read_for_it():
    """LIVE 2026-10-20: her check read Wikipedia's page before she answered, and her desktop turn, which builds its own
    messages, was never given it; her answer said "I can verify from what I know"."""
    from core.brain.what_she_brings_to_a_turn import grounding_she_brings
    from core.conversation.turn_evidence_custody import (
        bind_turn_evidence_custody,
        record_turn_world_evidence,
    )

    read = "source 1: read for her check, \"Speed of light\" ... exactly 299,792,458 metres per second"
    with bind_turn_evidence_custody(session_id="s", turn_id="t-check"):
        assert record_turn_world_evidence(read)
        assert read in grounding_she_brings({}, "Is it true that c is exactly 299,792,458 m/s?")
    assert read not in grounding_she_brings({}, "Is it true that c is exactly 299,792,458 m/s?")  # that turn's only
