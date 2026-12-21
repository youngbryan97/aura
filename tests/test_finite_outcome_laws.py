from __future__ import annotations

import json

import pytest

from core.cognition.finite_outcome_laws import (
    FiniteImpossibility,
    FiniteOutcomeBounds,
    FiniteOutcomeLaw,
    FiniteOutcomeTransfer,
    prove_finite_impossibility,
    prove_finite_outcome_bounds,
    prove_finite_outcome_law,
    recheck_finite_outcome_law,
    transfer_finite_outcome_law,
)
from core.cognition.native_problem import work_out_native_problem
from core.runtime.chat_delivery_journal import canonical_request_hash

WORLD = {"start": "decision", "states": {
    "decision": {"observation": "decision", "transitions": {"go": "response", "stay": "decision"}},
    "response": {"observation": "response", "owner": "against", "transitions": {"left": "goal", "right": "detour"}},
    "detour": {"observation": "detour", "transitions": {"finish": "goal"}},
    "goal": {"observation": "goal", "terminal": 1},
    "elsewhere": {"observation": "elsewhere", "transitions": {"continue": "elsewhere"}},
}}


@pytest.mark.asyncio
async def test_outcome_laws_distinguish_inevitability_from_force_and_inherit_proved_coverage():
    spec = FiniteOutcomeLaw.model_validate({
        "world": WORLD, "targets": ["goal"], "question": "force",
        "families": {
            "all": {"members": list(WORLD["states"])},
            "active": {"members": ["decision", "response", "detour"], "parents": ["all"]},
            "branches": {"members": ["response", "detour", "goal"]},
            "active branches": {"parents": ["active", "branches"]},
        },
    })
    force = prove_finite_outcome_law(spec)
    assert force["status"] == "proved"
    assert force["attractor_choices"]["decision"] == "go"
    assert force["families"]["all"]["counterexample"] == "elsewhere"
    assert force["families"]["active branches"] == {
        "size": 2, "covered": 2, "status": "proved", "counterexample": None, "inherited_from": ["active", "branches"],
    }
    assert recheck_finite_outcome_law(spec, force)
    assert prove_finite_outcome_law(spec.model_copy(update={"question": "possible"}))["status"] == "proved"
    inevitable = prove_finite_outcome_law(spec.model_copy(update={"question": "inevitable"}))
    assert inevitable["status"] == "refuted" and "response" in inevitable["passing_states"]
    avoid = prove_finite_outcome_law(spec.model_copy(update={"question": "avoid"}))
    assert avoid["status"] == "proved" and avoid["defense"]["decision"] == "stay"

    forged = {key: value for key, value in force.items() if key != "receipt_sha256"}
    forged["attractor_choices"] = {**force["attractor_choices"], "decision": "stay"}
    assert not recheck_finite_outcome_law(spec, {**forged, "receipt_sha256": canonical_request_hash(forged)})
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome law", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == force


@pytest.mark.asyncio
async def test_impossibility_survives_irrelevant_relaxations_and_returns_a_path_for_each_blocker():
    spec = FiniteImpossibility.model_validate({
        "world": {"start": "closed", "states": {
            "closed": {"observation": "closed"},
            "workshop": {"observation": "workshop"},
            "other": {"observation": "other"},
            "target": {"observation": "target", "terminal": 1},
        }},
        "targets": ["target"],
        "relaxations": {
            "allow work": [{"source": "closed", "action": "enter", "successor": "workshop"}],
            "allow exit": [{"source": "workshop", "action": "leave", "successor": "target"}],
            "open side room": [{"source": "closed", "action": "visit", "successor": "other"}],
        },
    })
    proof = prove_finite_impossibility(spec)
    assert proof["status"] == "proved"
    assert proof["waived_assumptions"] == ["allow exit", "open side room"]
    assert proof["required_assumptions"] == ["allow work"]
    assert [row["action"] for row in proof["paths_if_waived"]["allow work"]] == ["enter", "leave"]
    claim = FiniteOutcomeLaw.model_validate({"world": proof["relaxed_world"], "targets": spec.targets, "question": "possible"})
    assert proof["impossibility"]["status"] == "refuted" and recheck_finite_outcome_law(claim, proof["impossibility"])
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite impossibility", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == proof


def test_two_non_loss_guarantees_can_close_the_value_without_a_distance():
    spec = FiniteOutcomeBounds.model_validate({"world": {"start": "hold", "states": {
        "hold": {"observation": "hold", "transitions": {"wait": "hold", "concede": "loss"}},
        "loss": {"observation": "loss", "terminal": -1},
    }}})
    lower = prove_finite_outcome_bounds(spec.model_copy(update={"check": "lower"}))
    both = prove_finite_outcome_bounds(spec)
    assert lower["value_bounds"] == [0, 1] and set(lower["proofs"]) == {"lower"}
    assert both["value_bounds"] == [0, 0] and set(both["proofs"]) == {"lower", "upper"}
    assert both["proofs"]["lower"]["defense"] == {"hold": "wait"}
    win = prove_finite_outcome_bounds(FiniteOutcomeBounds.model_validate({"world": WORLD}))
    assert win["value_bounds"] == [1, 1]


@pytest.mark.asyncio
async def test_outcome_transfer_lifts_the_policy_across_a_many_to_one_mapping():
    input_data = {
        "concrete": {"start": "intake", "states": {
            "intake": {"observation": "intake", "transitions": {"submit packet": "transfer"}},
            "transfer": {"observation": "switch", "owner": "against", "transitions": {"first branch": "queue", "second branch": "spare"}},
            "queue": {"observation": "queue", "transitions": {"deliver": "received"}},
            "spare": {"observation": "spare", "transitions": {"deliver separately": "received"}},
            "received": {"observation": "received", "terminal": 1},
            "other": {"observation": "other", "transitions": {"idle": "other"}},
        }},
        "target_states": ["received"],
        "abstraction": {"world": WORLD, "targets": ["goal"], "question": "force"},
        "state_map": {"intake": "decision", "transfer": "response", "queue": "detour", "spare": "detour",
                      "received": "goal", "other": "elsewhere"},
    }
    eq = FiniteOutcomeTransfer.model_validate(input_data)
    source = prove_finite_outcome_law(eq.abstraction)
    proof = transfer_finite_outcome_law(eq.model_copy(update={"certificate": source}))
    assert proof["status"] == "proved" and proof["checked_states"] == 5
    assert proof["policy"] == {"intake": "submit packet", "queue": "deliver", "spare": "deliver separately"}
    bad = eq.concrete.states["transfer"].model_copy(update={"transitions": {"stall": "other"}})
    changed = eq.concrete.model_copy(update={"states": {**eq.concrete.states, "transfer": bad}})
    open_result = transfer_finite_outcome_law(eq.model_copy(update={"concrete": changed}))
    assert open_result["status"] == "unresolved" and open_result["witness"]["state"] == "transfer"

    enclosing = eq.abstraction.model_copy(update={"question": "possible", "world": eq.abstraction.world.model_copy(
        update={"start": "elsewhere"},
    )})
    original = eq.concrete.model_copy(update={"start": "other"})
    excluded = transfer_finite_outcome_law(eq.model_copy(update={"abstraction": enclosing, "concrete": original}))
    assert excluded["status"] == "refuted" and excluded["checked_region"] == ["other"]
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome transfer", "inputs": eq.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == proof


def test_outcome_transfer_checks_only_the_reachable_region_of_a_lifted_policy():
    spec = FiniteOutcomeTransfer.model_validate({
        "concrete": {"start": "request", "states": {
            "request": {"observation": "request", "transitions": {"send": "review", "wait": "stalled"}},
            "review": {"observation": "review", "owner": "against", "transitions": {"accept": "success"}},
            "stalled": {"observation": "secondary queue", "transitions": {"hold": "stalled"}},
            "success": {"observation": "succeeded", "terminal": 1},
        }},
        "target_states": ["success"], "abstraction": {"world": WORLD, "targets": ["goal"], "question": "force"},
        "state_map": {"request": "decision", "review": "response", "stalled": "detour", "success": "goal"},
    })

    checked = transfer_finite_outcome_law(spec)
    assert checked["status"] == "proved"
    assert checked["checked_region"] == ["request", "review", "success"]
    assert checked["policy"] == {"request": "send"}

    states = spec.concrete.states
    review = states["review"].model_copy(update={"transitions": {"accept": "success", "send to queue": "stalled"}})
    changed = spec.concrete.model_copy(update={"states": {**states, "review": review}})
    withheld = transfer_finite_outcome_law(spec.model_copy(update={"concrete": changed}))
    assert withheld["status"] == "unresolved"
    assert withheld["witness"]["state"] == "stalled"


@pytest.mark.asyncio
async def test_a_possible_outcome_transfers_through_a_concrete_witness():
    study = FiniteOutcomeTransfer.model_validate({
        "concrete": {"start": "draft", "states": {
            "draft": {"observation": "draft", "transitions": {"start": "review", "unsupported shortcut": "filed"}},
            "review": {"observation": "review", "owner": "against", "transitions": {"send onward": "waiting"}},
            "waiting": {"observation": "waiting", "transitions": {"deliver": "filed"}},
            "filed": {"observation": "filed", "terminal": 1},
        }},
        "target_states": ["filed"],
        "abstraction": {"world": WORLD, "targets": ["goal"], "question": "possible"},
        "state_map": {"draft": "decision", "review": "response", "waiting": "detour", "filed": "goal"},
    })
    checked = transfer_finite_outcome_law(study)
    assert checked["status"] == "proved" and checked["checked_states"] == 4
    assert [step["action"] for step in checked["path"]] == ["start", "send onward", "deliver"]

    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome transfer",
                      "inputs": study.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and "the target is reachable" in answer.text

    waiting = study.concrete.states["waiting"].model_copy(update={"transitions": {}})
    changed = study.concrete.model_copy(update={"states": {**study.concrete.states, "waiting": waiting}})
    unknown = transfer_finite_outcome_law(study.model_copy(update={"concrete": changed}))
    assert unknown["status"] == "unresolved" and "path" not in unknown


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["force", "inevitable"])
async def test_outcome_transfer_checks_a_reachable_concrete_counterstrategy(question):
    abstract = {"start": "unfiled", "states": {
        "unfiled": {"observation": "unfiled", "transitions": {"offer": "under review"}},
        "under review": {"observation": "review", "owner": "against",
                         "transitions": {"reject": "unfiled", "accept": "filed"}},
        "filed": {"observation": "filed", "terminal": 1},
    }}
    spec = FiniteOutcomeTransfer.model_validate({
        "concrete": {"start": "entry", "states": {
            "entry": {"observation": "entry", "transitions": {"submit": "review"}},
            "review": {"observation": "review", "owner": "against",
                       "transitions": {"return": "entry", "approve": "done"}},
            "done": {"observation": "done", "terminal": 1},
        }},
        "target_states": ["done"],
        "abstraction": {"world": abstract, "targets": ["filed"], "question": question},
        "state_map": {"entry": "unfiled", "review": "under review", "done": "filed"},
    })
    proof = transfer_finite_outcome_law(spec)
    assert proof["status"] == "refuted"
    assert proof["checked_region"] == ["entry", "review"]
    assert proof["counterpolicy"] == (
        {"entry": "submit", "review": "return"} if question == "inevitable" else {"review": "return"}
    )
    direct = FiniteOutcomeLaw.model_validate({
        "world": spec.concrete, "targets": spec.target_states, "question": "possible",
    })
    assert prove_finite_outcome_law(direct)["status"] == "proved"
    request = {"schema": "aura.native_problem.v1", "backend": "finite outcome transfer",
               "inputs": spec.model_dump(mode="json")}
    answer = await work_out_native_problem(json.dumps(request), within_s=5)
    assert answer is not None and answer.complete
    expected = "the target cannot be forced" if question == "force" else "there is a way the target can be avoided"
    assert expected in answer.text

    review = spec.concrete.states["review"].model_copy(update={"transitions": {"approve": "done"}})
    changed = spec.concrete.model_copy(update={"states": {**spec.concrete.states, "review": review}})
    rejected = transfer_finite_outcome_law(spec.model_copy(update={"concrete": changed}))
    assert rejected["status"] == "unresolved" and rejected["witness"]["state"] == "review"
    assert prove_finite_outcome_law(direct.model_copy(update={"world": changed, "question": question}))["status"] == "proved"


def test_refuted_avoidance_transfers_the_opposing_side_policy():
    scenario = FiniteOutcomeTransfer.model_validate({
        "concrete": {"start": "intake", "states": {
            "intake": {"observation": "intake", "owner": "against",
                       "transitions": {"pursue": "junction", "pass": "parked"}},
            "junction": {"observation": "junction", "transitions": {"left": "arrival", "right": "arrival"}},
            "arrival": {"observation": "arrival", "terminal": 1},
            "parked": {"observation": "parked", "terminal": 0},
        }},
        "target_states": ["arrival"],
        "abstraction": {"world": {"start": "entry", "states": {
            "entry": {"observation": "entry", "owner": "against", "transitions": {"go": "fork", "wait": "rest"}},
            "fork": {"observation": "fork", "transitions": {"continue": "end"}},
            "end": {"observation": "end", "terminal": 1},
            "rest": {"observation": "rest", "terminal": 0},
        }}, "targets": ["end"], "question": "avoid", "side": "hers"},
        "state_map": {"intake": "entry", "junction": "fork", "arrival": "end", "parked": "rest"},
    })
    proof = transfer_finite_outcome_law(scenario)
    assert proof["status"] == "refuted" and proof["policy"] == {"intake": "pursue"}
    direct = prove_finite_outcome_law(scenario.abstraction.model_copy(
        update={"world": scenario.concrete, "targets": scenario.target_states},
    ))
    assert direct["status"] == proof["status"]

    changed = scenario.concrete.states["junction"].model_copy(update={"transitions": {"return": "parked"}})
    world = scenario.concrete.model_copy(update={"states": {**scenario.concrete.states, "junction": changed}})
    withheld = transfer_finite_outcome_law(scenario.model_copy(update={"concrete": world}))
    assert withheld["status"] == "unresolved" and withheld["witness"]["state"] == "junction"


@pytest.mark.parametrize("question", ["force", "avoid"])
def test_outcome_lifts_an_available_choice_checked_by_the_same_certificate(question):
    defending = question == "avoid"
    source = {
        "start": "decision",
        "states": {
            "decision": {"observation": "entry", "transitions": {
                "a preferred": "first", "b alternate": "second", "c bad": "stall",
            }},
            "first": {"observation": "first", "terminal": 0},
            "second": {"observation": "second", "terminal": 0},
            "stall": {"observation": "stall", "transitions": {"stay": "stall"}},
        },
    }
    destinations = ["stall"] if defending else ["first", "second"]
    spec = FiniteOutcomeTransfer.model_validate({
        "concrete": {"start": "start", "states": {
            "start": {"observation": "entry", "transitions": {"alternate": "allowed", "wrong": "stalled"}},
            "allowed": {"observation": "arrival", "terminal": 0},
            "stalled": {"observation": "stall", "transitions": {"stay": "stalled"}},
        }},
        "target_states": ["stalled"] if defending else ["allowed"],
        "abstraction": {"world": source, "targets": destinations, "question": question},
        "state_map": {"start": "decision", "allowed": "second", "stalled": "stall"},
    })
    retained = prove_finite_outcome_law(spec.abstraction)
    assert retained["defense" if defending else "attractor_choices"]["decision"] == "a preferred"
    reread = transfer_finite_outcome_law(spec.model_copy(update={"certificate": retained}))
    assert reread["status"] == "proved"
    assert reread["policy"] == {"start": "alternate"}
    assert reread["checked_region"] == ["allowed", "start"]

    changed = spec.concrete.model_copy(update={"states": {
        **spec.concrete.states, "start": spec.concrete.states["start"].model_copy(
            update={"transitions": {"wrong": "stalled"}},
        ),
    }})
    assert transfer_finite_outcome_law(spec.model_copy(update={"concrete": changed}))["status"] == "unresolved"
