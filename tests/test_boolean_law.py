"""Learn an exact typed rule on independently constructed observations."""

from itertools import product
import json

import pytest

from core.cognition.boolean_law import derive_boolean_law
from core.cognition.native_problem import work_out_native_directive


def _examples(names):
    def rule(v):
        a, b, c, d = v
        return a ^ (b and c) ^ d

    support, checks = [], []
    for values in product((False, True), repeat=4):
        row = {"inputs": list(values), "output": rule(values)}
        (support if sum(values) <= 2 else checks).append(row)
    return {"variables": names, "support": support, "checks": checks, "queries": [[True]*4]}


@pytest.mark.parametrize("names", [
    ["sensor", "switch", "feedback", "bypass"],
    ["prior consent", "resource available", "verified request", "override"],
])
def test_induces_a_rule_and_cross_checks_unseen_assignments(names):
    request = _examples(names)
    evidence = derive_boolean_law(request)[3]
    assert evidence["status"] == "proved"
    assert evidence["degree"] == 2 and evidence["support_rank"] == evidence["coefficient_count"] == 11
    assert evidence["checked_correct"] == 5
    assert evidence["terms"] == [[names[0]], [names[3]], [names[1], names[2]]]
    assert evidence["predictions"] == [{"inputs": [True]*4, "output": True}]

    # A changed external measurement refutes the exactly same candidate.
    request["checks"][0]["output"] = not request["checks"][0]["output"]
    refuted = derive_boolean_law(request)[3]
    assert refuted["status"] == "refuted"
    assert refuted["terms"] == evidence["terms"]
    assert refuted["counterexample"]["expected"] != refuted["counterexample"]["predicted"]


def test_one_more_independent_observation_resolves_an_ambiguous_candidate():
    spec = {"variables": ["temperature high", "pressure high"], "support": [
        {"inputs": [False, False], "output": False},
        {"inputs": [True, False], "output": True},
    ], "checks": [{"inputs": [True, True], "output": False}]}
    report = derive_boolean_law(spec)[3]
    assert report["status"] == "unresolved"
    assert report["coefficient_count"] == 3 and report["support_rank"] == 2
    assert report["next_observation"] == {"inputs": [False, True], "possible_outputs": [False, True]}
    assert "terms" not in report
    # The observation is obtained in a new experiment. The evaluator
    # remains separate from the fitting rows.
    spec["support"].append({"inputs": report["next_observation"]["inputs"], "output": True})
    updated = derive_boolean_law(spec)[3]
    assert updated["status"] == "proved"
    assert updated["terms"] == [["temperature high"], ["pressure high"]]
    assert updated["checked_correct"] == 1


def test_an_observed_counterexample_refutes_every_allowed_degree():
    spec = {"variables": ["a", "b", "c"],
            "support": [{"inputs": [a, b, False], "output": a and b} for a, b in product((False, True), repeat=2)],
            "checks": [{"inputs": [True, True, True], "output": True}], "max_degree": 1}
    evidence = derive_boolean_law(spec)[3]
    assert evidence["status"] == "refuted"
    assert [conflict["degree"] for conflict in evidence["conflicts"]] == [0, 1]
    assert evidence["conflicts"][-1]["inconsistent_observations"] == [1, 2, 3, 4]


@pytest.mark.asyncio
async def test_typed_learning_runs_through_the_native_worker_and_desktop(monkeypatch):
    from core.epistemics.checked_answer import answer_from_specialist
    from tests.test_a_typed_order_question_is_proved_by_her import _asked

    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "boolean law",
                          "inputs": _examples(["observed-a", "observed-b", "observed-c", "observed-d"])})
    answer = await work_out_native_directive(request, within_s=8)
    assert answer and answer.complete and answer.receipt["worker_evidence"]["checked_correct"] == 5
    assert answer_from_specialist(request, answer.receipt) is not None
    payload = await _asked(monkeypatch, request)
    assert payload["status"] == "native_problem_checked"
    assert "All 5 independent checks hold" in payload["response"]
    assert not payload["live_turn_contract"]["model_generation_used"]


def test_overlap_cannot_qualify_as_an_independent_check():
    request = _examples(["a", "b", "c", "d"])
    request["checks"].append(request["support"][0])
    with pytest.raises(ValueError, match="distinct"):
        derive_boolean_law(request)


@pytest.mark.asyncio
async def test_a_retained_law_is_rechecked_before_application():
    from core.cognition.boolean_law import apply_boolean_law
    from core.runtime.chat_delivery_journal import canonical_request_hash

    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "boolean law",
                          "inputs": _examples(["a", "b", "c", "d"])})
    result = await work_out_native_directive(request, within_s=8)
    assert result and result.complete
    artifact = json.loads(json.dumps(result.receipt))
    given = {"law_receipt": artifact, "queries": [[False, True, True, False], [True]*4]}
    evidence = apply_boolean_law(given)[3]
    assert evidence["status"] == "proved"
    assert all(row["output"] is True for row in evidence["predictions"])
    artifact["worker_evidence"]["terms"] = [[]]
    artifact["receipt_sha256"] = canonical_request_hash({k: v for k, v in artifact.items() if k != "receipt_sha256"})
    assert apply_boolean_law(given)[3]["status"] == "unresolved"
