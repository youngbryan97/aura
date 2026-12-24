"""Replay shared-role procedure connections in a clean runtime."""
from copy import deepcopy

from core.learning.observed_procedure import _digest, verifies_observed_procedure_source, work_observed_procedure


def learn(source, *prior):
    status, details, artifact = work_observed_procedure(source, "workbench", apply=False, prior_artifacts=prior)
    assert status == "checked", details
    assert verifies_observed_procedure_source(
        source, "workbench", artifact, apply=False, retained_artifact=None, prior_artifacts=prior,
    )
    return artifact


PAN = "pan=3 -> tare=6. pan=-4 -> tare=-8. pan=1 -> tare=2. pan=7 -> tare=14."
METER = "meter=-5 -> excursion=5. meter=2 -> excursion=2. meter=-3 -> excursion=3. meter=0 -> excursion=0."
LOAD = (
    "tare=1, excursion=3 -> load=4. tare=-3, excursion=7 -> load=4. "
    "tare=9, excursion=4 -> load=13. tare=-7, excursion=2 -> load=-5."
)
INSTALLATION = (
    "pan=-3, meter=-2 -> load=-4. pan=4, meter=7 -> load=15. "
    "pan=-1, meter=-6 -> load=4. pan=7, meter=0 -> load=14."
)


def test_two_independent_branches_feed_a_third_checked_procedure():
    from core.learning.composed_procedure import candidate_records

    pan, meter, merge = learn(PAN), learn(METER), learn(LOAD)
    unrelated = learn(PAN.replace("tare", "clearance"))
    archive = (unrelated,) * 12 + (pan, meter, merge)
    assert candidate_records(INSTALLATION, archive) == (pan, meter, merge)
    artifact = learn(INSTALLATION, *candidate_records(INSTALLATION, archive))
    expected = [
        {"result": "excursion", "receipt_sha256": meter["receipt_sha256"]},
        {"result": "tare", "receipt_sha256": pan["receipt_sha256"]},
        {"result": "load", "receipt_sha256": merge["receipt_sha256"]},
    ]
    assert artifact["composition"] == {"steps": expected}
    assert verifies_observed_procedure_source(
        INSTALLATION, "workbench", artifact, apply=False, retained_artifact=None, prior_artifacts=(merge, pan, meter),
    )
    assert not verifies_observed_procedure_source(
        INSTALLATION, "workbench", artifact, apply=False, retained_artifact=None, prior_artifacts=(meter, merge),
    )
    opened = INSTALLATION.replace("meter=-6 -> load=4", "meter=-6 -> load=5")
    assert "refutes" in work_observed_procedure(opened, "workbench", apply=False, prior_artifacts=(pan, meter, merge))[1]
    changed = deepcopy(artifact)
    changed["composition"]["steps"][0]["receipt_sha256"] = "1" * 64
    changed["receipt_sha256"] = _digest({k: v for k, v in changed.items() if k != "receipt_sha256"})
    assert not verifies_observed_procedure_source(
        INSTALLATION, "workbench", changed, apply=False, retained_artifact=None, prior_artifacts=(pan, meter, merge),
    )
    status, _, result = work_observed_procedure(
        "pan=-12, meter=-5", "fresh", apply=True, retained_artifact=artifact,
    )
    assert status == "checked" and result["result"] == -19

    amplified = learn("load=3 -> displayed weight=6. load=5 -> displayed weight=10. "
                      "load=-1 -> displayed weight=-2. load=0 -> displayed weight=0.")
    displayed = (
        "pan=-3, meter=-2 -> displayed weight=-8. pan=4, meter=7 -> displayed weight=30. "
        "pan=-1, meter=-6 -> displayed weight=8. pan=7, meter=0 -> displayed weight=28."
    )
    combined = learn(displayed, artifact, amplified)
    assert combined["composition"]["upstream"] == artifact["receipt_sha256"]
    assert combined["composition"]["downstream"] == amplified["receipt_sha256"]
    expanded = learn(displayed, pan, meter, merge, amplified)
    assert len(expanded["composition"]["steps"]) == 4
    assert combined["program"] == expanded["program"]


def test_a_cycle_or_an_unused_input_cannot_establish_a_connection():
    from core.learning.composed_procedure import _Roles, _connections

    target = _Roles(("mass",), {"mass": int}, "reading", int)
    parts = {
        0: _Roles(("mass", "offset"), {"mass": int, "offset": int}, "reading", int),
        1: _Roles(("reading",), {"reading": int}, "offset", int),
    }
    assert _connections(parts, target) == ()
    parts[1] = _Roles(("unconfirmed",), {"unconfirmed": int}, "offset", int)
    assert _connections(parts, target) == ()
    target = _Roles(("mass", "temperature"), {"mass": int, "temperature": int}, "reading", int)
    parts[1] = _Roles(("mass",), {"mass": int}, "offset", int)
    assert _connections(parts, target) == ()


def test_a_search_cut_short_cannot_retain_a_partial_set_of_candidates(monkeypatch):
    from core.learning import composed_procedure

    pan, meter, merge = learn(PAN), learn(METER), learn(LOAD)
    unrelated = learn(PAN.replace("tare", "clearance"))
    archive = (unrelated,) * 12 + (pan, meter, merge)
    monkeypatch.setattr(composed_procedure, "_MAX_BINDING_VISITS", 1)
    assert composed_procedure.candidate_records(INSTALLATION, archive) == ()
