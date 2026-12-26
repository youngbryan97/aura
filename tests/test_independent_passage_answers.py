from __future__ import annotations

import time

import pytest

from core.epistemics import what_she_has_verified as verified
from core.epistemics.checked_answer import checked_passage_answer

CLAIM = "Copper conducts electricity"
TODAY = time.strftime("%Y-%m-%d")
PRIMARY = "https://nist.gov/measured-properties"
REFERENCE = "https://britannica.com/science/conductivity"


@pytest.fixture(autouse=True)
def separate_verified_record(monkeypatch, tmp_path):
    monkeypatch.setattr(verified, "her_verified_facts", lambda: verified.VerifiedFacts(tmp_path / "facts.json"))


def reading(material: str, url: str, *, excerpt: str | None = None, **custody):
    return verified.SourceReading.from_material(material, url, excerpt=excerpt, read_at=TODAY, **custody)


def independent_readings():
    return (
        reading(f"{CLAIM}. These measurements cover common metals.", PRIMARY),
        reading(f"The following section covers metals. {CLAIM}. Reported mobility varies.", REFERENCE),
    )


def test_exact_assertion_reaches_a_question_bound_answer_from_independent_passages():
    original = independent_readings()
    answer = checked_passage_answer(CLAIM, original)

    assert answer is not None and answer.matches(CLAIM)
    assert not answer.matches(CLAIM + " well")
    assert tuple(row.digest for row in answer.readings) == tuple(row.material_digest for row in original)
    assert all(row.excerpt == CLAIM + "." and row.read_on == TODAY for row in answer.readings)


def test_reopened_passage_verdict_requires_its_original_deciding_observations(monkeypatch):
    from dataclasses import asdict, replace
    import json
    from types import SimpleNamespace

    from core.epistemics.checked_answer import AnswerEvidence

    primary, reference = independent_readings()
    reference = replace(reference, related_urls=("https://britannica.com/old-address",))
    answer = checked_passage_answer(CLAIM, (primary, reference))
    assert answer is not None
    restored = AnswerEvidence.of(json.loads(json.dumps(asdict(answer))))
    assert restored.matches(CLAIM)
    first, second = restored.readings
    for edited in (
        replace(restored, answer="The investigation is complete."),
        replace(restored, valid_on=""),
        replace(restored, claim_value="refuted"),
        replace(restored, candidate="aluminium"),
        replace(restored, readings=(first,)),
        replace(restored, readings=(first, first)),
        replace(restored, readings=(replace(first, digest="e" * 64), second)),
        replace(restored, readings=(first, replace(second, address="https://www.loc.gov/copper"))),
        replace(restored, readings=(replace(first, excerpt="Copper melted."), second)),
        replace(restored, readings=(replace(first, artifact=None), second)),
        replace(restored, readings=(replace(first, artifact=None), replace(second, artifact=None))),
        replace(restored, readings=(replace(first, artifact={**first.artifact, "identity": "bad"}), second)),
        replace(restored, readings=(replace(first, address=None), second)),
    ):
        assert not edited.matches(CLAIM)

    # A later observation links the two old addresses to a single publication.
    bridge = verified.Attestation(
        "https://example.org/archive", verified.INCONCLUSIVE, "", TODAY,
        verified.source_text_digest("Earlier editions"), canonical_url=PRIMARY,
        related_urls=("https://britannica.com/old-address",),
    )
    fact = verified.Fact(CLAIM, [bridge])
    monkeypatch.setattr(verified, "her_verified_facts", lambda: SimpleNamespace(get=lambda _: fact))
    assert checked_passage_answer(CLAIM, (primary, reference)) is None
    assert not restored.matches(CLAIM)


@pytest.mark.parametrize("label", [
    "Whether copper conducts electricity", "Does copper conduct electricity?", "Copper conductivity",
    "If copper conducts electricity", "Copper might conduct electricity", "It conducts electricity",
    "Explain why copper conducts electricity",
])
def test_an_inquiry_label_is_not_an_admitted_proposition(label):
    assert checked_passage_answer(label, (
        reading(label + ". The material differs.", PRIMARY),
        reading(label + ". This publication is independent.", REFERENCE),
    )) is None


@pytest.mark.parametrize("other", [
    "Copper does not conduct electricity. The report states that copper is common.",
    f'The historian wrote, "{CLAIM}." There was no measurement.',
    f"The publisher quotes an unfinished excerpt. “Here is the rumor. {CLAIM}.",
    "The technician doubted that Dr. Copper conducts electricity. The report was withdrawn.",
    CLAIM,
])
def test_embedded_or_incomplete_text_cannot_second_the_assertion(other):
    primary, _ = independent_readings()
    assert checked_passage_answer(CLAIM, (primary, reading(other, REFERENCE))) is None


def test_exact_and_canonical_copies_cannot_supply_independence():
    first, second = independent_readings()
    same_material = reading(first.excerpt, second.url)
    assert checked_passage_answer(CLAIM, (first, same_material)) is None
    copied = reading(second.excerpt, second.url, canonical_url=first.url)
    assert checked_passage_answer(CLAIM, (first, copied)) is None
    bridge = reading("Only links the two materials.", "https://example.org/mirror",
                     canonical_url=first.url, related_urls=(second.url,))
    assert checked_passage_answer(CLAIM, (first, bridge, second)) is None


def test_stale_day_and_missing_original_digest_never_supply_independence():
    first, second = independent_readings()
    old = verified.SourceReading(second.excerpt, second.url, second.material_digest, read_at="2000-01-01")
    missing = verified.SourceReading(second.excerpt, second.url, "", read_at=TODAY)
    assert checked_passage_answer(CLAIM, (first, old, missing)) is None


def test_long_shared_assertion_cannot_be_its_own_independent_witness():
    from core.epistemics.checked_answer import publication_claim

    claim = ("The observatory opened the new northern entrance to visitors on the first Monday "
             "of the summer season in the city park")
    first = reading(claim + ". The schedule follows.", PRIMARY)
    second = reading(claim + ". The opening was quiet.", REFERENCE)
    assert publication_claim(claim, first.material) == ("holds", claim + ".")
    assert publication_claim(claim, second.material) == ("holds", claim + ".")
    assert checked_passage_answer(claim, (first, second)) is None


def test_retained_publication_links_can_remove_apparent_fresh_independence(monkeypatch):
    from types import SimpleNamespace

    first, second = independent_readings()
    bridge_url = "https://example.org/mirror"
    historical = verified.Fact(CLAIM, [verified.Attestation(
        bridge_url, verified.SUPPORTED, CLAIM + ".", "2000-01-01",
        verified.source_text_digest("A historical copy links the two materials."),
        canonical_url=first.url, related_urls=(second.url,),
    )])
    monkeypatch.setattr(verified, "her_verified_facts", lambda: SimpleNamespace(get=lambda _: historical))

    assert checked_passage_answer(CLAIM, (first, second)) is None


def test_a_retained_independent_contradiction_keeps_the_inquiry_open(monkeypatch):
    from types import SimpleNamespace

    opposition = "Copper is not electrically conductive."
    historical = verified.Fact(CLAIM, [verified.Attestation(
        "https://example.edu/properties", verified.CONTRADICTED, opposition, TODAY,
        verified.source_text_digest(opposition),
    )])
    monkeypatch.setattr(verified, "her_verified_facts", lambda: SimpleNamespace(get=lambda _: historical))

    assert checked_passage_answer(CLAIM, independent_readings()) is None


@pytest.mark.asyncio
async def test_own_time_keeps_a_timeless_basis_after_midnight_and_reload(monkeypatch):
    from dataclasses import replace

    from core.agency.her_inquiries import Inquiry, Page, Question
    from interface.routes.her_own_time import _looks

    day = ["2026-12-06"]
    monkeypatch.setattr(time, "strftime", lambda *args: day[0])
    first, second = independent_readings()
    inquiry = Inquiry(CLAIM, [Question(CLAIM, CLAIM, material=[
        Page(first.url, "First", first.excerpt, first.material_digest,
             read_at="2026-12-05", scope="timeless"),
        Page(second.url, "Second", second.excerpt, second.material_digest,
             read_at=day[0], scope="timeless"),
    ])])

    result = await _looks(inquiry, lambda _: None)
    assert result.got == 1.0 and inquiry.is_done
    evidence = inquiry.questions[0].evidence
    assert evidence.valid_on == ""
    assert {row.read_on for row in evidence.readings} == {"2026-12-05", "2026-12-06"}

    day[0] = "2026-12-07"
    restored = Inquiry.of(inquiry.kept())
    assert restored.questions[0].credit == 1.0
    assert restored.is_done
    assert not restored.next()

    first, second = (replace(row, scope="timeless", read_at=day[0]) for row in (first, second))
    assert checked_passage_answer(CLAIM, (first, replace(second, read_at="2026-12-08"))) is None
    assert checked_passage_answer(CLAIM, (first, replace(second, read_at="2026-12-XX"))) is None


@pytest.mark.asyncio
async def test_a_read_day_basis_keeps_its_archive_without_current_credit(monkeypatch):
    from dataclasses import replace

    from core.agency.her_inquiries import Inquiry, Question, investigate_one

    day = ["2026-12-06"]
    monkeypatch.setattr(time, "strftime", lambda *args: day[0])
    first, second = independent_readings()
    stable = replace(first, scope="timeless", read_at="2026-12-05")
    snapshot = replace(second, read_at=day[0])
    answer = checked_passage_answer(CLAIM, (stable, snapshot))
    assert answer.valid_on == "2026-12-06"

    inquiry = Inquiry(CLAIM, [Question(CLAIM, CLAIM, "answered", evidence=answer)])
    assert inquiry.is_done
    day[0] = "2026-12-07"
    assert not inquiry.is_done
    assert checked_passage_answer(CLAIM, (stable, snapshot)) is None

    async def unresolved(_question):
        return None

    await investigate_one(inquiry, resolve=unresolved, resources=(), seen=lambda _: None)
    restored = Inquiry.of(inquiry.kept())
    assert restored.questions[0].credit == 0.0
    assert restored.questions[0].last_checked == answer


def test_independent_explicit_denials_refute_with_original_receipts():
    claim = "The Eiffel Tower is in London."
    denial = "The Eiffel Tower is not in London."
    original = (reading(denial, REFERENCE), reading(denial + " The tower is in Paris.", PRIMARY))
    result = checked_passage_answer(claim, original)
    assert result is not None and result.claim_value == "refuted" and result.matches(claim)
    assert {row.digest for row in result.readings} == {row.material_digest for row in original}
    assert all(row.excerpt == denial for row in result.readings)
    assert checked_passage_answer(claim, (*original, reading(claim, "https://www.loc.gov/tower"))) is None


def test_a_passage_with_both_polarities_cannot_vote():
    claim = "The Eiffel Tower is in Paris."
    conflict = claim + " The Eiffel Tower is not in Paris."
    assert checked_passage_answer(claim, (reading(claim, REFERENCE), reading(conflict, PRIMARY))) is None


@pytest.mark.parametrize(("claim", "reordered"), [
    ("The Eiffel Tower opened in 1889 in Paris.", "In Paris, the Eiffel Tower opened in 1889."),
    ("The Perseverance rover landed on Mars in 2021.", "In 2021, the Perseverance rover landed on Mars."),
])
def test_moving_a_complete_clause_adjunct_preserves_the_assertion(claim, reordered):
    result = checked_passage_answer(claim, (reading(claim, REFERENCE), reading(reordered, PRIMARY)))
    assert result is not None and result.claim_value == "holds"
    assert {row.excerpt for row in result.readings} == {claim, reordered}


@pytest.mark.parametrize("different", [
    "In 1889, Paris opened in the Eiffel Tower.",
    "In Paris, the Eiffel Tower opened near 1889.",
    "Perhaps in Paris, the Eiffel Tower opened in 1889.",
    "An old report claimed, ‘In Paris, the Eiffel Tower opened in 1889.’",
    "The Eiffel Tower in Paris opened in 1889.",
])
def test_reordering_cannot_change_argument_binding_or_attribution(different):
    claim = "The Eiffel Tower opened in 1889 in Paris."
    assert checked_passage_answer(claim, (reading(claim, REFERENCE), reading(different, PRIMARY))) is None
