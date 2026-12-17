from __future__ import annotations

import json

import pytest

from core.cognition.finite_nonloss import (
    FiniteNonLoss,
    prove_finite_nonloss,
    recheck_finite_nonloss,
)
from core.runtime.chat_delivery_journal import canonical_request_hash


def _contest() -> dict:
    return {"start": "choice", "states": {
        "choice": {"observation": "open", "transitions": {"hold": "reply", "concede": "fall"}},
        "reply": {"observation": "guarded", "owner": "against", "transitions": {"return": "choice", "wait": "draw"}},
        "draw": {"observation": "settled", "terminal": 0},
        "fall": {"observation": "settled", "terminal": -1},
    }}


def test_dual_defensive_strategies_establish_a_draw_without_mate_search():
    contest = _contest()
    for side in ("hers", "against"):
        spec = FiniteNonLoss.model_validate({"world": contest, "side": side})
        proof = prove_finite_nonloss(spec)
        assert proof["status"] == "proved" and recheck_finite_nonloss(spec, proof)
    assert proof["policy"] == {"reply": "return"}

    spec = FiniteNonLoss.model_validate({"world": contest, "side": "hers"})
    proof = prove_finite_nonloss(spec)
    assert proof["policy"] == {"choice": "hold"}
    assert proof["invariant"] == ["choice", "draw", "reply"]
    for edits in ({"invariant": ["choice", "reply"]}, {"policy": {"choice": "concede"}},
                  {"policy": {"choice": "invented"}}):
        changed = {key: value for key, value in (proof | edits).items() if key != "receipt_sha256"}
        changed["receipt_sha256"] = canonical_request_hash(changed)
        assert not recheck_finite_nonloss(spec, changed)


@pytest.mark.asyncio
async def test_nonloss_uses_every_adversarial_response_in_the_native_worker():
    from core.cognition.native_problem import work_out_native_problem

    contest = _contest()
    spec = FiniteNonLoss.model_validate({"world": contest, "side": "hers"})
    proof = prove_finite_nonloss(spec)
    assert proof["status"] == "proved"
    contest["states"]["reply"]["transitions"]["escape"] = "fall"
    changed = FiniteNonLoss.model_validate({"world": contest, "side": "hers"})
    # Even substituting the updated input hash cannot make the earlier
    # invariant cover a new, fatal adversarial response.
    invalid = {key: value for key, value in proof.items() if key != "receipt_sha256"}
    invalid["world_sha256"] = canonical_request_hash(changed.world.model_dump(mode="json"))
    invalid["receipt_sha256"] = canonical_request_hash(invalid)
    assert not recheck_finite_nonloss(changed, invalid)

    async def use(problem):
        return await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite non-loss",
            "inputs": problem.model_dump(mode="json"),
        }), within_s=8)

    check = await use(spec)
    assert check is not None and check.complete and "at least zero" in check.text
    assert recheck_finite_nonloss(spec, check.receipt["worker_evidence"])
    gap = await use(changed)
    assert gap is not None and not gap.complete and "outside the defensive invariant" in gap.text
