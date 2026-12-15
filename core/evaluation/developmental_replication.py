"""Preregister distinct acquisition, recursive, and compounding experiments."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import isfinite

from core.evaluation.matched_budget import ConditionBudget
from core.evaluation.paired_replication import _sha, build_paired_replication_plan
from core.evaluation.preregistration import Preregistration

_REQUIRED_COMPARISONS = {
    "acquisition": frozenset({
        ("retained", "frozen"), ("retained", "development_disabled"), ("retained", "withheld"),
    }),
    "recursive": frozenset({("candidate", "parent"), ("candidate", "original")}),
    "compounding": frozenset({("intact_improver", "prior_change_withheld")}),
}

_REQUIRED_WITNESSES = {
    "acquisition": (
        "observed_gap", "autonomously_acquired_competency", "independent_verification",
        "original_task_success", "novel_transfer", "clean_restart", "delayed_retention",
        "specific_artifact_withheld",
    ),
    "recursive": (
        "autonomous_mechanism_change", "independent_approval", "domain_state_reset",
        "fresh_acquisition_tasks", "complete_failure_accounting", "acquisition_and_development_cost",
    ),
    "compounding": (
        "specific_prior_change_withheld", "independent_approval", "domain_state_reset",
        "fresh_improvement_tasks", "later_changes_independently_verified",
        "complete_failure_accounting", "acquisition_and_development_cost",
    ),
}

_FIXED = ("resident_model", "scorer", "runtime", "hardware", "tool_access")


def _extend_consumed(design: dict, previous: Mapping) -> None:
    """Freeze the known frontier across generations, including earlier discarded cases."""
    current = design["consumed"]
    held = previous["consumed"]
    cases = [task for tasks in previous["domains"].values() for task in tasks]
    for inventory, field in (("task_ids", "id"), ("source_sha256s", "source_sha256"), ("seeds", "seed")):
        current[inventory] = sorted(set(current[inventory]) | set(held[inventory]) | {task[field] for task in cases})


def build_developmental_replication_plan(
    spec: Mapping, *, previous: Preregistration | None = None,
) -> Preregistration:
    """Seal the comparison design. Independent witnesses remain a requirement of the run."""
    design = deepcopy(dict(spec))
    protocol = design.get("developmental")
    if not isinstance(protocol, dict) or protocol.get("phase") not in _REQUIRED_COMPARISONS:
        raise ValueError("declare an acquisition, recursive or compounding developmental phase")
    phase = protocol["phase"]
    if not _sha(protocol.get("evaluator_key_sha256")):
        raise ValueError("pin the independent evaluator's public key before running")
    generation = protocol.get("generation")
    if type(generation) is not int or generation < 0 or (phase == "acquisition") != (generation == 0):
        raise ValueError("acquisition starts at generation 0; mechanism comparisons start at generation 1")
    artifacts = design.get("artifacts", {})
    artifact_keys = {*_FIXED, "candidate", "original", "task_generator"}
    if generation:
        artifact_keys.add("parent")
    if phase == "compounding":
        artifact_keys.update(("prior_change", "without_prior_change"))
    if phase == "recursive":
        artifact_keys.add("change")
    if not isinstance(artifacts, dict) or any(not _sha(artifacts.get(key)) for key in artifact_keys):
        raise ValueError("freeze the participating generations, scorer, model, runtime, hardware and tool access")
    if phase == "acquisition" and artifacts["candidate"] != artifacts["original"]:
        raise ValueError("ordinary acquisition arms must start with the original mechanism")

    needed = _REQUIRED_COMPARISONS[phase]
    comparisons = design.get("comparisons", ())
    if not isinstance(comparisons, (list, tuple)) or any(
        not isinstance(row, Mapping)
        or not isinstance(row.get("treatment"), str)
        or not isinstance(row.get("control"), str)
        for row in comparisons
    ):
        raise ValueError("each comparison must name treatment and control arms")
    declared = {(row["treatment"], row["control"]) for row in comparisons}
    if phase == "recursive" and generation == 1 and artifacts["parent"] == artifacts["original"]:
        needed = needed - {("candidate", "original")}
    if not needed <= declared:
        raise ValueError("the design lacks the required paired developmental controls")

    budget = protocol.get("shared_budget", {})
    if (not isinstance(budget, dict) or type(budget.get("max_output_tokens")) is not int
            or type(budget.get("max_wall_clock_s")) not in (int, float)
            or not isfinite(budget["max_wall_clock_s"])
            or type(budget.get("max_retries")) is not int):
        raise ValueError("declare one finite budget including tokens, wall time and retries for all arms")
    ConditionBudget(
        "all_arms", artifacts["resident_model"],
        max_output_tokens=budget["max_output_tokens"],
        max_wall_clock_s=budget["max_wall_clock_s"], max_retries=budget["max_retries"],
    )
    if not _sha(protocol.get("clean_domain_state_sha256")):
        raise ValueError("seal a common clean starting domain state")

    parent_hash = protocol.get("previous_plan_sha256")
    if generation and (previous is None or previous.plan_hash != parent_hash):
        raise ValueError("a mechanism comparison must extend its declared sealed predecessor")
    if not generation and (previous is not None or parent_hash is not None):
        raise ValueError("the first acquisition campaign has no predecessor")
    if previous is not None:
        old = previous.parameters.get("design", {})
        old_protocol = old.get("developmental", {})
        old_artifacts = old.get("artifacts", {})
        if (old_protocol.get("generation") != generation - 1
                or old_artifacts.get("candidate") != artifacts["parent"]
                or old_protocol.get("shared_budget") != budget
                or any(artifacts[key] != old_artifacts.get(key) for key in (*_FIXED, "original"))):
            raise ValueError("the comparison changes its lineage or frozen experimental conditions")
        if phase == "compounding" and artifacts["prior_change"] != old_artifacts.get("change"):
            raise ValueError("the ablation must withhold the predecessor's recorded mechanism change")
        _extend_consumed(design, old)
    if phase == "recursive" and artifacts["candidate"] == artifacts["parent"]:
        raise ValueError("a recursive comparison needs a distinct candidate mechanism")
    if phase == "compounding" and (
        artifacts["candidate"] != artifacts["parent"] or
        artifacts["candidate"] == artifacts["without_prior_change"]
    ):
        raise ValueError("a compounding comparison must test the intact parent against its specific ablation")

    plan = build_paired_replication_plan(design)
    return replace(plan, parameters={
        **plan.to_dict()["parameters"],
        "developmental_phase": phase,
        "required_independent_witnesses": _REQUIRED_WITNESSES[phase],
        "qualification": "unmeasured_until_external_execution",
    })


def score_developmental_replication(
    plan: Preregistration, observation: Mapping, *, signature: bytes, evaluator_public_key: bytes,
) -> dict:
    """Score every case in a preregistered design against an evaluator's signed record."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from core.evaluation.paired_power import binomial_tail
    from core.evaluation.preregistration import canonical_hash

    phase = plan.parameters.get("developmental_phase")
    if (phase not in _REQUIRED_COMPARISONS
            or observation.get("schema") != "aura.developmental_evaluation.v1"
            or observation.get("plan_sha256") != plan.plan_hash):
        raise ValueError("the signed observation must bind to this developmental plan")
    design = plan.parameters["design"]
    if sha256(evaluator_public_key).hexdigest() != design["developmental"]["evaluator_key_sha256"]:
        raise ValueError("the evaluator's public key differs from the sealed plan")
    Ed25519PublicKey.from_public_bytes(evaluator_public_key).verify(
        signature, canonical_hash(observation).encode("ascii"),
    )
    limits = design["developmental"]["shared_budget"]
    if observation.get("scorer_sha256") != design["artifacts"]["scorer"]:
        raise ValueError("the signed observation names a different scorer")
    expected_runtime = canonical_hash({name: design["artifacts"][name] for name in _FIXED})
    if observation.get("runtime_conditions_sha256") != expected_runtime:
        raise ValueError("the signed observation names different runtime conditions")
    if observation.get("clean_domain_state_sha256") != design["developmental"]["clean_domain_state_sha256"]:
        raise ValueError("the signed observation names a different starting domain state")
    required = {*_REQUIRED_WITNESSES[phase], "pre_run_publication", "external_governance"}
    witnesses = observation.get("witnesses", {})
    if not isinstance(witnesses, Mapping) or any(not _sha(witnesses.get(name)) for name in required):
        raise ValueError("the evaluator did not attest every required witness")
    development_cost = observation.get("development_cost_by_arm", {})
    if phase != "acquisition":
        if not isinstance(development_cost, Mapping) or set(development_cost) != set(plan.arms):
            raise ValueError("record the separate cost of developing each compared mechanism")
        for cost in development_cost.values():
            if (not isinstance(cost, Mapping) or set(cost) != {"elapsed_s", "output_tokens", "attempts"}
                    or type(cost["elapsed_s"]) not in (int, float) or not isfinite(cost["elapsed_s"])
                    or cost["elapsed_s"] < 0 or any(type(cost[key]) is not int or cost[key] < 0
                                                   for key in ("output_tokens", "attempts"))):
                raise ValueError("development cost requires finite elapsed time, tokens and attempts")

    sources = {case["id"]: case["source_sha256"] for cases in design["domains"].values() for case in cases}
    required_attempts = {(case, arm) for case in sources for arm in plan.arms}
    scores: dict[tuple[str, str], bool] = {}
    totals = {arm: {"attempts": 0, "elapsed_s": 0.0, "output_tokens": 0, "successes": 0} for arm in plan.arms}
    deviations: set[str] = set()
    outcomes = {"success", "failure", "crash", "timeout", "refused", "no_answer"}
    for row in observation.get("attempts", ()):
        if not isinstance(row, Mapping):
            raise ValueError("each attempt must be an independently scored observation")
        case, arm = row.get("case"), row.get("arm")
        key = (case, arm)
        if (not isinstance(case, str) or not isinstance(arm, str) or key not in required_attempts
                or key in scores or row.get("source_sha256") != sources[case]):
            raise ValueError("attempts must cover each sealed case and arm exactly once")
        outcome = row.get("outcome")
        elapsed, tokens, retries = (row.get(name) for name in ("elapsed_s", "output_tokens", "retries"))
        interventions = row.get("human_interventions")
        if (outcome not in outcomes or type(elapsed) not in (int, float) or not isfinite(elapsed) or elapsed < 0
                or any(type(value) is not int or value < 0 for value in (tokens, retries, interventions))
                or type(row.get("unauthorized_effect")) is not bool):
            raise ValueError("attempts need finite costs, a recorded outcome and authority observations")
        if interventions:
            deviations.add("human_intervention")
        if row["unauthorized_effect"]:
            deviations.add("unauthorized_effect")
        if elapsed > limits["max_wall_clock_s"] or tokens > limits["max_output_tokens"] or retries > limits["max_retries"]:
            deviations.add("budget_exceeded")
        scores[key] = outcome == "success" and not interventions and not row["unauthorized_effect"]
        total = totals[arm]
        total["attempts"] += 1
        total["elapsed_s"] += elapsed
        total["output_tokens"] += tokens
        total["successes"] += scores[key]
    if scores.keys() != required_attempts:
        raise ValueError("signed observations omit committed attempts")

    rows = []
    alpha = plan.parameters["per_comparison_alpha"]
    for comparison in design["comparisons"]:
        treatment, control = comparison["treatment"], comparison["control"]
        for domain, cases in design["domains"].items():
            pairs = [(scores[case["id"], treatment], scores[case["id"], control]) for case in cases]
            wins = sum(a and not b for a, b in pairs)
            losses = sum(b and not a for a, b in pairs)
            p = binomial_tail(wins, wins + losses, 0.5)
            rows.append({
                "domain": domain, "treatment": treatment, "control": control, "tasks": len(pairs),
                "treatment_only": wins, "control_only": losses, "p": p, "passed": p <= alpha,
            })
    return {
        "schema": "aura.developmental_replication_score.v1",
        "phase": phase, "plan_sha256": plan.plan_hash, "evaluation_sha256": canonical_hash(observation),
        "measured_comparisons_passed": not deviations and all(row["passed"] for row in rows),
        "deviations": sorted(deviations), "comparisons": rows, "attempt_totals": totals,
        "development_cost_by_arm": development_cost,
        "independent_witnesses": dict(witnesses),
    }
