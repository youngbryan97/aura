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
