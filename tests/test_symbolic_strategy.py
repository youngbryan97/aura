from __future__ import annotations

import json
from copy import deepcopy

import pytest

from core.cognition.symbolic_strategy import (
    SymbolicStrategy,
    prove_symbolic_strategy,
    recheck_symbolic_strategy,
)
from core.runtime.chat_delivery_journal import canonical_request_hash


def _scenario(size: int) -> dict:
    more = {"terms": {"pending": -1}, "constant": 1}
    two = {"terms": {"pending": -1}, "constant": 2}
    none = {"terms": {"pending": 1}}
    ttl = {"terms": {"delay": -1}, "constant": 1}
    return {
        "bounds": {"pending": [0, size], "delay": [0, size]},
        "initial": {"pending": [0, size], "delay": [0, size]},
        "start": "submit",
        "locations": {
            "submit": {"actions": {"request": {"target": "review"}, "stall": {"target": "submit"}}},
            "review": {"owner": "against", "actions": {
                "approve_one": {"target": "submit", "guards": [more],
                                "updates": {"pending": {"terms": {"pending": 1}, "constant": -1},
                                            "delay": {"constant": size}}},
                "approve_two": {"target": "submit", "guards": [two],
                                "updates": {"pending": {"terms": {"pending": 1}, "constant": -2}}},
                "defer": {"target": "review", "guards": [ttl],
                          "updates": {"delay": {"terms": {"delay": 1}, "constant": -1}}},
                "close": {"target": "done", "guards": [none]},
            }},
            "done": {"terminal": 1},
        },
        "rank": {
            "submit": [{"terms": {"pending": 1}}, {"constant": 2}, {"terms": {"delay": 1}}],
            "review": [{"terms": {"pending": 1}}, {"constant": 1}, {"terms": {"delay": 1}}],
            "done": [{}, {}, {}],
        },
    }


@pytest.mark.asyncio
async def test_symbolic_strategy_via_native_ingress_proves_every_start_without_enumeration():
    from core.cognition.native_problem import work_out_native_problem

    size = 10**45 - 1
    inputs = _scenario(size)
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "symbolic strategy", "inputs": inputs})
    native = await work_out_native_problem(request, within_s=8)
    assert native is not None and native.complete
    proof = native.receipt["worker_evidence"]
    spec = SymbolicStrategy.model_validate(inputs)
    assert proof["initial_configurations"] == str(10**90)
    assert proof["obligations"] <= 50 and proof["explicit_states_visited"] == 0
    assert proof["policy"] == {"submit": ["request"]}
    assert recheck_symbolic_strategy(spec, proof)

    changed = deepcopy(proof)
    changed["policy"]["submit"].append("stall")
    del changed["receipt_sha256"]
    changed["receipt_sha256"] = canonical_request_hash(changed)
    assert not recheck_symbolic_strategy(spec, changed)


@pytest.mark.parametrize(
    ("change", "gap"),
    [
        ("opponent stalls", "rank unchanged"),
        ("guard skips one", "coverage"),
        ("overshoots boundary", "closure"),
        ("terminal loss", "unacceptable terminal"),
        ("start outside region", "initial"),
        ("negative rank", "negative rank"),
    ],
)
def test_symbolic_strategy_withholds_conclusion_when_an_obligation_fails(change, gap):
    inputs = _scenario(6)
    locations = inputs["locations"]
    review = locations["review"]["actions"]
    if change == "opponent stalls":
        review["stay"] = {"target": "review"}
    elif change == "guard skips one":
        del review["approve_one"]
    elif change == "overshoots boundary":
        review["approve_one"]["updates"]["pending"]["constant"] = -2
    elif change == "terminal loss":
        locations["done"]["terminal"] = -1
    elif change == "start outside region":
        locations["submit"]["invariant"] = [{"terms": {"pending": 1}}]
    else:
        inputs["rank"]["done"][-1] = {"constant": -1}
    proof = prove_symbolic_strategy(SymbolicStrategy.model_validate(inputs))
    assert proof["status"] == "unresolved"
    assert gap in proof["first_unproved_obligation"]


def test_symbolic_nonloss_checks_guard_coverage_and_opposing_moves():
    bounds = {"reserve": [0, 10**44]}
    inputs = {
        "bounds": bounds, "initial": bounds, "start": "first", "objective": "nonloss",
        "locations": {
            "first": {"actions": {
                "zero": {"target": "second", "guards": [{"terms": {"reserve": 1}}]},
                "positive": {"target": "second", "guards": [{"terms": {"reserve": -1}, "constant": 1}]},
                "fail": {"target": "loss"},
            }},
            "second": {"owner": "against", "actions": {"loop": {"target": "first"}}},
            "loss": {"invariant": [{"constant": 1}], "terminal": -1},
        },
    }
    for side in ("hers", "against"):
        trial = deepcopy(inputs)
        trial["side"] = side
        if side == "against":
            trial["locations"]["first"]["actions"].pop("fail")
        spec = SymbolicStrategy.model_validate(trial)
        proof = prove_symbolic_strategy(spec)
        assert proof["status"] == "proved" and recheck_symbolic_strategy(spec, proof)
        assert proof["policy"] == ({"first": ["positive", "zero"]} if side == "hers" else {"second": ["loop"]})


def test_symbolic_strategy_derives_coordinate_order_and_control_phase():
    inputs = _scenario(10**40)
    del inputs["rank"]
    spec = SymbolicStrategy.model_validate(inputs)
    proof = prove_symbolic_strategy(spec)
    assert proof["status"] == "proved" and recheck_symbolic_strategy(spec, proof)
    assert proof["policy"] == {"submit": ["request"]}
    assert proof["rank"]["review"] == [
        {"terms": {"pending": 1}, "constant": 0},
        {"terms": {"delay": 1}, "constant": 0},
        {"terms": {}, "constant": 1},
    ]
    rebuilt = deepcopy(proof)
    rebuilt["rank"]["review"][0]["terms"]["pending"] = -1
    del rebuilt["receipt_sha256"]
    rebuilt["receipt_sha256"] = canonical_request_hash(rebuilt)
    assert not recheck_symbolic_strategy(spec, rebuilt)


def test_symbolic_strategy_discovers_decreasing_rank_on_reflected_coordinates():
    bounds = {"charge": [-(10**42), 0]}
    inputs = {
        "bounds": bounds, "initial": bounds, "start": "charge",
        "locations": {
            "charge": {"owner": "against", "actions": {
                "pulse": {"target": "charge", "guards": [{"terms": {"charge": 1}, "constant": 1}],
                          "updates": {"charge": {"terms": {"charge": 1}, "constant": 1}}},
                "end": {"target": "full", "guards": [{"terms": {"charge": -1}}]},
            }},
            "full": {"terminal": 1},
        },
    }
    spec = SymbolicStrategy.model_validate(inputs)
    proof = prove_symbolic_strategy(spec)
    assert proof["status"] == "proved" and recheck_symbolic_strategy(spec, proof)
    assert proof["rank"]["charge"] == [{"terms": {"charge": -1}, "constant": 0}, {"terms": {}, "constant": 1}]
    inputs["locations"]["charge"]["actions"]["stuck"] = {"target": "charge"}
    refusal = prove_symbolic_strategy(SymbolicStrategy.model_validate(inputs))
    assert refusal["status"] == "unresolved"


def test_symbolic_strategy_transfers_existing_witnesses_without_search(monkeypatch):
    from core.cognition.native_problem import read_native_problem
    from core.cognition.symbolic_strategy import SymbolicStrategyTransfer, transfer_symbolic_strategy

    end = 10**45
    source = SymbolicStrategy.model_validate({
        "bounds": {"pending": [0, end]}, "initial": {"pending": [1, end]}, "start": "operate",
        "locations": {
            "operate": {"owner": "against", "actions": {
                "step": {"target": "operate", "guards": [{"terms": {"pending": -1}, "constant": 1}],
                         "updates": {"pending": {"terms": {"pending": 1}, "constant": -1}}},
                "finish": {"target": "done", "guards": [{"terms": {"pending": 1}}]},
            }},
            "done": {"terminal": 1},
        },
    })
    target = SymbolicStrategy.model_validate({
        "bounds": {"produced": [0, end]}, "initial": {"produced": [0, end - 1]}, "start": "operate",
        "locations": {
            "operate": {"owner": "against", "actions": {
                "step": {"target": "operate", "guards": [{"terms": {"produced": 1}, "constant": 1 - end}],
                         "updates": {"produced": {"terms": {"produced": 1}, "constant": 1}}},
                "finish": {"target": "done", "guards": [{"terms": {"produced": -1}, "constant": end}]},
            }},
            "done": {"terminal": 1},
        },
    })
    certificate = prove_symbolic_strategy(source)
    assert certificate["status"] == "proved"
    monkeypatch.setattr("core.cognition.symbolic_strategy.find_farkas",
                        lambda _: pytest.fail("the target tried to rediscover a witness"))
    spec = SymbolicStrategyTransfer(source=source, source_certificate=certificate, target=target,
                                    axes={"pending": {"target": "produced", "sign": -1, "offset": end}})
    transfer = transfer_symbolic_strategy(spec)
    assert transfer["status"] == "proved" and recheck_symbolic_strategy(target, transfer)
    assert transfer["reused_from"] == certificate["receipt_sha256"]
    assert transfer["explicit_states_visited"] == 0
    assert transfer["obligations"] == certificate["obligations"]
    inputs = spec.model_dump(mode="json")
    packet = json.dumps({"schema": "aura.native_problem.v1", "backend": "symbolic strategy transfer", "inputs": inputs})
    assert read_native_problem(packet, max_chars=60_000)[0] == "symbolic strategy transfer"
    inputs["target"]["locations"]["operate"]["actions"]["wait"] = {"target": "operate"}
    assert transfer_symbolic_strategy(SymbolicStrategyTransfer.model_validate(inputs))["status"] == "unresolved"


@pytest.mark.asyncio
async def test_symbolic_regions_multiply_after_the_interaction_is_checked(monkeypatch):
    from core.cognition import symbolic_strategy
    from core.cognition.native_problem import work_out_native_problem

    limit = 10**12 - 1

    def phase(name, axis, destination):
        return {"owner": "against", "actions": {
            "advance": {"target": name, "guards": [{"terms": {axis: -1}, "constant": 1}],
                        "updates": {axis: {"terms": {axis: 1}, "constant": -1}}},
            "finish": {"target": destination, "guards": [{"terms": {axis: 1}}]},
        }}

    sources = []
    for name, axis, stage in (("allocate", "queued", 2), ("confirm", "checks", 1)):
        region = SymbolicStrategy.model_validate({
            "bounds": {axis: [0, limit]}, "initial": {axis: [0, limit]}, "start": name,
            "locations": {name: phase(name, axis, "done"), "done": {"terminal": 1}},
            "rank": {name: [{"constant": stage}, {"terms": {axis: 1}}], "done": [{}, {}]},
        })
        certificate = prove_symbolic_strategy(region)
        assert certificate["status"] == "proved"
        sources.append(symbolic_strategy.SymbolicStrategySource(problem=region, certificate=certificate))

    bounds = {"queued": [0, limit], "checks": [0, limit]}
    inputs = {"bounds": bounds, "initial": bounds, "start": "allocate",
              "locations": {"allocate": phase("allocate", "queued", "confirm"),
                            "confirm": phase("confirm", "checks", "done"), "done": {"terminal": 1}},
              "rank": {"allocate": [{"constant": 2}, {"terms": {"queued": 1}}],
                       "confirm": [{"constant": 1}, {"terms": {"checks": 1}}], "done": [{}, {}]}}
    inputs["locations"]["allocate"]["actions"]["finish"]["updates"] = {
        "checks": {"terms": {"checks": 1, "queued": 1}},
    }
    combined = SymbolicStrategy.model_validate(inputs)
    actual_find = symbolic_strategy.find_farkas
    searched = []

    def count(rows):
        searched.append(rows)
        return actual_find(rows)

    monkeypatch.setattr(symbolic_strategy, "find_farkas", count)
    baseline = prove_symbolic_strategy(combined)
    baseline_searches = len(searched)
    searched.clear()
    proof = prove_symbolic_strategy(combined, sources=sources)
    assert proof["status"] == "proved" and recheck_symbolic_strategy(combined, proof)
    assert proof["policy"] == baseline["policy"]
    assert proof["initial_configurations"] == str(10**24) and proof["explicit_states_visited"] == 0
    assert set(proof["reused_obligations"].values()) == {source.certificate["receipt_sha256"] for source in sources}
    assert 0 < len(searched) == proof["witness_searches"] < baseline_searches
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "symbolic strategy",
                          "inputs": {**inputs, "sources": [source.model_dump(mode="json") for source in sources]}})
    native = await work_out_native_problem(request, within_s=8, max_chars=60_000)
    assert native is not None and native.complete and native.receipt["worker_evidence"] == proof

    accumulated = symbolic_strategy.SymbolicStrategySource(problem=combined, certificate=proof)
    for height in range(3, 7):
        name, axis = f"stage-{height}", f"count-{height}"
        component = SymbolicStrategy.model_validate({
            "bounds": {axis: [0, limit]}, "initial": {axis: [0, limit]}, "start": name,
            "locations": {name: phase(name, axis, "done"), "done": {"terminal": 1}},
            "rank": {name: [{"constant": height}, {"terms": {axis: 1}}], "done": [{}, {}]},
        })
        state = accumulated.problem.model_dump()
        old_start = state["start"]
        old_axis = "queued" if height == 3 else f"count-{height - 1}"
        stage = phase(name, axis, old_start)
        stage["actions"]["finish"]["updates"] = {old_axis: {"terms": {old_axis: 1, axis: 1}}}
        state["bounds"][axis] = state["initial"][axis] = [0, limit]
        state["locations"][name] = stage
        state["rank"][name] = component.model_dump()["rank"][name]
        state["start"] = name
        extended = SymbolicStrategy.model_validate(state)
        independent = symbolic_strategy.SymbolicStrategySource(
            problem=component, certificate=prove_symbolic_strategy(component),
        )
        novel = prove_symbolic_strategy(extended, sources=[accumulated, independent])
        assert novel["status"] == "proved" and recheck_symbolic_strategy(extended, novel)
        assert novel["initial_configurations"] == str(10 ** (height * 12))
        assert novel["explicit_states_visited"] == 0
        assert novel["witness_searches"] < novel["obligations"] // 4
        accumulated = symbolic_strategy.SymbolicStrategySource(problem=extended, certificate=novel)

    inputs["locations"]["allocate"]["actions"]["blocked"] = {"target": "allocate"}
    changed = prove_symbolic_strategy(SymbolicStrategy.model_validate(inputs), sources=sources)
    assert changed["status"] == "unresolved"
    assert "rank unchanged" in changed["first_unproved_obligation"]


def test_symbolic_proof_reuses_witnesses_under_positive_inequality_scaling():
    from core.cognition.symbolic_strategy import SymbolicStrategySource

    size = 10**30
    original = _scenario(size)
    source = SymbolicStrategy.model_validate(original)
    certificate = prove_symbolic_strategy(source)
    assert certificate["status"] == "proved"
    target = deepcopy(original)
    for location in target["locations"].values():
        for action in location.get("actions", {}).values():
            for guard in action.get("guards", []):
                guard["terms"] = {name: coefficient * 37 for name, coefficient in guard["terms"].items()}
                guard["constant"] = guard.get("constant", 0) * 37
    scaled = SymbolicStrategy.model_validate(target)
    proof = prove_symbolic_strategy(scaled, sources=[SymbolicStrategySource(problem=source, certificate=certificate)])
    assert proof["status"] == "proved" and recheck_symbolic_strategy(scaled, proof)
    assert proof["policy"] == certificate["policy"]
    assert proof["initial_configurations"] == certificate["initial_configurations"]
    assert proof["witness_searches"] < proof["obligations"] // 4

    # Changing the threshold instead of its units leaves an actual uncovered integer.
    target["locations"]["review"]["actions"]["approve_one"]["guards"][0]["constant"] = 38
    target["locations"]["review"]["actions"]["defer"]["guards"][0]["constant"] = 38
    assert prove_symbolic_strategy(SymbolicStrategy.model_validate(target), sources=[
        SymbolicStrategySource(problem=source, certificate=certificate),
    ])["status"] == "unresolved"
