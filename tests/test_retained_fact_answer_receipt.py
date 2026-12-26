"""A retained factual result can be replayed from the observations that established it."""
from dataclasses import asdict, replace

from core.epistemics import what_she_has_verified as facts
from core.epistemics.checked_answer import AnswerEvidence, checked_answer


def test_saved_answer_rechecks_the_original_claim_and_current_support(tmp_path, monkeypatch):
    store = facts.VerifiedFacts(tmp_path / "facts.json")
    monkeypatch.setattr(facts, "_STORE", store)
    claim = "The South Gate opened in 1986."
    for source, quotation in (
        ("https://archives.gov/gates", "The South Gate opened in 1986."),
        ("https://britannica.com/topic/South-Gate", "In 1986 the opening of the South Gate took place."),
    ):
        store.attest(claim, source, facts.SUPPORTED, quotation,
                     source_digest=facts.source_text_digest(source + quotation))

    evidence = checked_answer(claim)
    assert evidence is not None and evidence.matches(claim)
    reopened = AnswerEvidence.of(asdict(evidence))
    assert reopened.matches(claim)
    for changed in (
        replace(reopened, claim_value="refuted"),
        replace(reopened, answer="The gate actually opened in 2027."),
        replace(reopened, candidate="2027"),
        replace(reopened, readings=(reopened.readings[0], reopened.readings[0])),
        replace(reopened, readings=(replace(reopened.readings[0], excerpt="The South Gate closed in 1986."),
                                    reopened.readings[1])),
    ):
        assert not changed.matches(claim)

    cause = "The South Gate opened in 1988."
    store.attest(claim, "https://www.si.edu/exhibits/south-gate", facts.CONTRADICTED, cause,
                 source_digest=facts.source_text_digest(cause))
    monkeypatch.setattr(facts, "_STORE", facts.VerifiedFacts(store.path))
    assert facts.her_verified_facts().get(claim).status == facts.DISPUTED
    assert not reopened.matches(claim)
    assert checked_answer(claim) is None
