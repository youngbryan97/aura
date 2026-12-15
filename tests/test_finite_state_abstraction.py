from __future__ import annotations

import json
import random

import pytest

from core.cognition.finite_state_abstraction import (
    FiniteObservationWorld,
    abstract_finite_world,
    recheck_finite_abstraction,
)
from core.runtime.chat_delivery_journal import canonical_request_hash


def _model():
    return {
        "start": "north",
        "states": {
            "north": {"observation": "at checkpoint", "transitions": {"advance": "left"}},
            "south": {"observation": "at checkpoint", "transitions": {"advance": "right"}},
            "east": {"observation": "at checkpoint", "transitions": {"advance": "blocked"}},
            "left": {"observation": "at approach", "transitions": {"land": "success"}},
            "right": {"observation": "at approach", "transitions": {"land": "success"}},
            "blocked": {"observation": "at approach", "transitions": {"land": "failure"}},
            "success": {"observation": "settled", "terminal": 1},
            "failure": {"observation": "settled", "terminal": -1},
        },
    }


def test_a_transition_difference_separates_identical_local_observations():
    raw = _model()
    model = FiniteObservationWorld.model_validate(raw)
    proof = abstract_finite_world(model)
    partition = proof["class_by_state"]
    assert proof["states"] == 8 and proof["classes"] == 6
    assert partition["north"] == partition["south"] != partition["east"]
    assert proof["outcomes"][partition["south"]] == (1, 2)
    assert proof["outcomes"][partition["east"]] == (-1, 2)
    assert proof["optimal_actions"][partition["north"]] == ["advance"]
    assert recheck_finite_abstraction(model, json.loads(json.dumps(proof)))

    raw["states"]["right"]["transitions"]["land"] = "failure"
    changed = FiniteObservationWorld.model_validate(raw)
    assert not recheck_finite_abstraction(changed, proof)
    fresh = abstract_finite_world(changed)
    assert fresh["class_by_state"]["east"] == fresh["class_by_state"]["south"]

    modified = {**proof, "outcomes": [None] * proof["classes"]}
    modified["receipt_sha256"] = canonical_request_hash({k: v for k, v in modified.items() if k != "receipt_sha256"})
    assert not recheck_finite_abstraction(model, modified)


def test_the_quotient_preserves_outcomes_of_uncompressed_controlled_worlds():
    rng = random.Random(25)
    for _ in range(30):
        base = []
        for index in range(10):
            if index < 2:
                base.append({"observation": "terminal", "terminal": 2 * index - 1})
                continue
            choices = {name: rng.randrange(index) for name in ("a", "b", "c")}
            base.append({"observation": f"seen-{index % 3}", "owner": rng.choice(("hers", "against")),
                         "transitions": choices})
        # Independent recursive reference on the uncompressed graph.
        expected = []
        for state in base:
            if "terminal" in state:
                expected.append((state["terminal"], 0))
                continue
            sign = 1 if state["owner"] == "hers" else -1
            successors = [expected[index] for index in state["transitions"].values()]
            value = max((score for score, _ in successors), key=lambda candidate: sign * candidate)
            times = [turns for score, turns in successors if score == value]
            expected.append((value, 1 + (min(times) if value == sign else max(times))))
        raw = {
            f"{index}:{copy}": {
                **state, "transitions": {
                    action: f"{target}:{(copy + index) % 4}" for action, target in state.get("transitions", {}).items()
                },
            }
            for index, state in enumerate(base) for copy in range(4)
        }
        model = FiniteObservationWorld.model_validate({"start": "9:0", "states": raw})
        proof = abstract_finite_world(model)
        assert proof["classes"] <= len(base)
        for index, result in enumerate(expected):
            for copy in range(4):
                group = proof["class_by_state"][f"{index}:{copy}"]
                assert proof["outcomes"][group] == result
                score, duration = result
                assert proof["optimal_actions"][group] == [
                    action for action, target in base[index].get("transitions", {}).items()
                    if expected[target] == (score, duration - 1)
                ]


@pytest.mark.asyncio
async def test_the_registered_abstraction_worker_proves_the_same_classes():
    from core.cognition.native_problem import work_out_native_problem

    result = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "finite state abstraction", "inputs": _model()}),
        within_s=5,
    )
    assert result is not None and result.complete
    assert "6 exact classes covering 8 states" in result.text
    assert "outcome 1 in 2 moves" in result.text
    assert '["advance"]' in result.text


def test_unobserved_successors_are_open_and_cycles_are_retained():
    raw = _model()
    raw["states"]["left"]["transitions"]["land"] = "unseen"
    with pytest.raises(ValueError, match="observed successor"):
        abstract_finite_world(FiniteObservationWorld.model_validate(raw))
    raw["states"]["left"]["transitions"]["land"] = "north"
    proof = abstract_finite_world(FiniteObservationWorld.model_validate(raw))
    assert proof["outcomes"][proof["start_class"]] == (0, -1)
    raw["states"]["success"]["terminal"] = True
    with pytest.raises(ValueError, match="valid integer"):
        FiniteObservationWorld.model_validate(raw)
