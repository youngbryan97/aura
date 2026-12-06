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
