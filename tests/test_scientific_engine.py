"""Scientific engine: hypothesis → experiment (ledger receipt) → belief update."""
from __future__ import annotations

import pytest

from core.cognition.scientific_engine import ScientificEngine


@pytest.fixture
def engine(tmp_path):
    return ScientificEngine(db_path=str(tmp_path / "sci.db"), learning_rate=0.5)


def test_form_hypothesis_starts_open(engine):
    hid = engine.form_hypothesis(
        "retry fixes flaky tool", predicted_observable="success_rate",
        expected=0.8, prior_confidence=0.5,
    )
    h = engine.get(hid)
    assert h.status == "open"
    assert h.confidence == pytest.approx(0.5)


def test_confirming_evidence_raises_confidence(engine):
    hid = engine.form_hypothesis("X works", predicted_observable="rate", expected=0.9, prior_confidence=0.5)
    before = engine.belief(hid)
    engine.observe(hid, observed=0.9)  # matches expectation
    assert engine.belief(hid) > before


def test_refuting_evidence_lowers_confidence(engine):
    hid = engine.form_hypothesis("X works", predicted_observable="rate", expected=0.9, prior_confidence=0.7)
    before = engine.belief(hid)
    engine.observe(hid, observed=0.1)  # opposite of expectation
    assert engine.belief(hid) < before


def test_repeated_support_settles_to_supported(engine):
    hid = engine.form_hypothesis("Y holds", predicted_observable="rate", expected=0.8, prior_confidence=0.55)
    for _ in range(4):
        engine.observe(hid, observed=0.8)
    h = engine.get(hid)
    assert h.status == "supported"
    assert h.supports == h.trials


def test_repeated_refutation_settles_to_refuted(engine):
    hid = engine.form_hypothesis("Z holds", predicted_observable="rate", expected=0.9, prior_confidence=0.4)
    for _ in range(4):
        engine.observe(hid, observed=0.1)
    h = engine.get(hid)
    assert h.status == "refuted"


def test_experiment_opens_a_real_ledger_receipt(engine, tmp_path, monkeypatch):
    # Point the ledger singleton at a temp db so the experiment receipt is real but isolated.
    import core.cognition.outcome_ledger as ol
    monkeypatch.setattr(ol, "_ledger", ol.OutcomeLedger(db_path=str(tmp_path / "ledger.db")))

    hid = engine.form_hypothesis("ledger-backed", predicted_observable="rate", expected=0.7)
    receipt_id = engine.run_experiment(hid)
    assert receipt_id is not None
    assert any(p["receipt_id"] == receipt_id for p in ol.get_outcome_ledger().pending())

    # Observing resolves that receipt (expected-vs-observed lands in the ledger).
    engine.observe(hid, observed=0.95)
    assert all(p["receipt_id"] != receipt_id for p in ol.get_outcome_ledger().pending())
    assert ol.get_outcome_ledger().expectation_calibration() >= 0.0


def test_hypotheses_persist_across_instances(tmp_path):
    path = str(tmp_path / "persist_sci.db")
    e1 = ScientificEngine(db_path=path)
    hid = e1.form_hypothesis("durable claim", predicted_observable="rate", expected=0.6)

    e2 = ScientificEngine(db_path=path)
    assert e2.get(hid) is not None
    assert e2.get(hid).claim == "durable claim"


def test_experiments_stay_distinct_and_project_once_across_restarts(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from core.cognition import outcome_ledger

    ledger_path = str(tmp_path / "ledger.db")
    ledger = outcome_ledger.OutcomeLedger(db_path=ledger_path)
    monkeypatch.setattr(outcome_ledger, "_ledger", ledger)
    monkeypatch.setattr(ledger, "_distribute_credit", lambda _receipt: None)
    path = str(tmp_path / "scientific.db")
    first = ScientificEngine(path)
    h1 = first.form_hypothesis("shared claim", predicted_observable="same observable", expected=0.8)
    h2 = first.form_hypothesis("shared claim", predicted_observable="same observable", expected=0.8)
    a, b = first.run_experiment(h1), first.run_experiment(h2)
    assert a and b and a != b
    assert first.observe(h2, 0.8, experiment_id=a) is None

    # The ledger can commit just before shutdown. Two independent readers of
    # the recovered measurement still make one durable change to the belief.
    assert ledger.resolve(a, 0.8, expected_source=("hypothesis", h1)) is not None
    assert first.get(h1).trials == 0
    reopened = outcome_ledger.OutcomeLedger(db_path=ledger_path)
    monkeypatch.setattr(outcome_ledger, "_ledger", reopened)
    monkeypatch.setattr(reopened, "_distribute_credit", lambda _receipt: None)
    left, right = ScientificEngine(path), ScientificEngine(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        observations = [
            pool.submit(observer.observe, h1, 0.8, experiment_id=a) for observer in (left, right)
        ]
        assert [call.result().trials for call in observations] == [1, 1]
    assert right.observe(h1, 0.9, experiment_id=a) is None

    c = right.run_experiment(h1)
    assert c and c not in {a, b}
    assert left.observe(h1, 0.8, experiment_id=c).trials == 2
    assert first.observe(h2, 0.8, experiment_id=b).trials == 1
    restored = ScientificEngine(path)
    assert restored.observe(h1, 0.8, experiment_id=a).trials == 2
    assert [row["receipt_id"] for row in restored.get(h1).evidence] == [a, c]


@pytest.mark.parametrize("observed", [True, "1", float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_measurements_do_not_become_learning(engine, observed):
    hid = engine.form_hypothesis("Held", predicted_observable="rate", expected=0.8)
    with pytest.raises(ValueError):
        engine.observe(hid, observed)
    assert engine.get(hid).trials == 0
    assert not engine.observe(hid, 1.0, require_experiment=True)


def test_expired_experiment_is_not_a_measurement(engine, tmp_path, monkeypatch):
    import time

    from core.cognition import outcome_ledger

    ledger = outcome_ledger.OutcomeLedger(db_path=str(tmp_path / "ledger.db"))
    monkeypatch.setattr(outcome_ledger, "_ledger", ledger)
    hid = engine.form_hypothesis("Eventually", predicted_observable="rate", expected=0.8)
    expired = engine.run_experiment(hid, horizon_s=1)
    assert [record.receipt_id for record in ledger.sweep(now=time.time() + 2)] == [expired]
    assert engine.observe(hid, 0.8, experiment_id=expired) is None
    assert engine.get(hid).trials == 0
