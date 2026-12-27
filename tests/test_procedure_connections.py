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


def test_one_reusable_program_among_many_same_signature_records(monkeypatch):
    from core.learning import observed_procedure
    from core.learning.composed_procedure import candidate_records, replay_parents

    joined = learn(INSTALLATION, learn(PAN), learn(METER), learn(LOAD))
    renamed = INSTALLATION.replace("pan", "wing").replace("meter", "engine").replace("load", "thrust")
    others = tuple(learn(LOAD.replace("load", label)) for label in ("total", "weight", "sum", "amount", "combined"))
    refuted = renamed.replace("thrust=4.", "thrust=5.")
    for archive in ((joined, *others), (*others, joined)):
        assert candidate_records(renamed, archive) == (joined,)
        assert candidate_records(refuted, archive) == (joined,)
    transferred = learn(renamed, *candidate_records(renamed, archive))
    assert transferred["transfer"] == {
        "parent": joined["receipt_sha256"], "mapping": {"pan": "wing", "meter": "engine"},
    }
    status, detail, _ = work_observed_procedure(
        refuted, "workbench", apply=False, prior_artifacts=candidate_records(refuted, archive),
    )
    assert status == "open" and "refutes" in detail
    # An intact digest is insufficient. The retained receipts still have to replay.
    forged = deepcopy(joined)
    forged["check_receipts"] = []
    forged["receipt_sha256"] = _digest({k: v for k, v in forged.items() if k != "receipt_sha256"})
    assert not replay_parents(candidate_records(renamed, (*others, forged)))
    monkeypatch.setattr(observed_procedure, "_MAX_ALIGNMENT_WORK", 21)
    assert not candidate_records(renamed, (joined, *others))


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


def test_a_kept_chain_and_the_parts_it_was_joined_from_are_no_rivals():
    from core.learning.composed_procedure import candidate_records

    def shown(given, made, act):
        rows = ([4, 9, 2, 7, 5], [8, 1, 6, 3], [5, 5, 2, 9, 1, 7], [3, 8, 4, 6, 2], [7, 2, 9, 9, 4])
        return " ".join(f"{given}={row} -> {made}={act(row)}." for row in rows)

    names = ("crate labels", "bench labels", "shelf labels", "depot labels", "truck labels")
    acts = (lambda row: row[1:], lambda row: row[::-1], lambda row: row[1:], lambda row: row[::-1])
    kept, chain = [], lambda row: row
    for at, act in enumerate(acts):
        kept.append(learn(shown(names[at], names[at + 1], act)))
        chain = (lambda before, step: lambda row: step(before(row)))(chain, act)
        if at:
            source = shown(names[0], names[at + 1], chain)
            found = candidate_records(source, tuple(kept))
            kept.append(learn(source, *found))
            assert "composition" in kept[-1], f"the chain of {at + 1} was not joined from what was kept"
    assert found == (kept[4], kept[5])
    # A second way learned apart is a rival at every height, and too many of those are still turned down.
    unturned = shown(names[0], names[3], lambda row: row[1:-1])
    apart = [learn(unturned.replace("4, 9, 2", f"4, {n}, 2").replace("[9, 2", f"[{n}, 2")) for n in (10, 11, 12, 13)]
    assert candidate_records(source, (*kept[:-1], *apart)) == ()


def test_a_chain_whose_parts_are_not_all_kept_stands_for_itself():
    from core.learning.composed_procedure import _roles, _shortest_way_to_each

    pan, meter, merge = learn(PAN), learn(METER), learn(LOAD)
    joined = learn(INSTALLATION, pan, meter, merge)
    from core.learning.observed_procedure import _partitions

    target = _roles(joined["examples"], _partitions(joined["examples"])[0][0])
    ways = ((3,), (0, 1, 2))
    assert _shortest_way_to_each(ways, (pan, meter, merge, joined), target) == ((3,),)
    other = learn(METER.replace("7", "8").replace("-5", "-9").replace("=5", "=9"))
    assert other["receipt_sha256"] != meter["receipt_sha256"]
    assert _shortest_way_to_each(ways, (pan, other, merge, joined), target) == ways
