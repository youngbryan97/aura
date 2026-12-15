"""Preregister distinct acquisition, recursive, and compounding experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from math import isfinite

from core.evaluation.matched_budget import ConditionBudget
from core.evaluation.paired_replication import _sha, build_paired_replication_plan
from core.evaluation.preregistration import Preregistration, canonical_hash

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
_ACQUISITION_TARGETS = {
    "gap_identified": Fraction(4, 5),
    "competency_verified": Fraction(7, 10),
    "original_task_solved": Fraction(7, 10),
    "novel_transfer": Fraction(7, 10),
    "delayed_retention": Fraction(9, 10),
}
_RETENTION_DELAY_S = 30 * 24 * 60 * 60
_DEVELOPMENT_LIMITS = ("elapsed_s", "output_tokens", "attempts")
_ACQUISITION_COST_FIELDS = ("elapsed_s", "output_tokens", "retries")
_MECHANISM_BY_ARM = {
    "retained": "original", "frozen": "original", "withheld": "original", "development_disabled": "original",
    "candidate": "candidate", "parent": "parent", "original": "original",
    "intact_improver": "candidate", "prior_change_withheld": "without_prior_change",
}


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
    qualification = protocol.get("qualification")
    if qualification is not None and (phase != "acquisition" or qualification != "ADQ"):
        raise ValueError("ADQ qualification applies to an acquisition design")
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
    development_budget = protocol.get("development_budget")
    if (generation or development_budget is not None) and not _valid_development_budget(development_budget):
        raise ValueError("development budgets require finite positive ceilings")

    efficiency = protocol.get("acquisition_efficiency")
    if efficiency is not None:
        if (not isinstance(efficiency, Mapping)
                or set(efficiency) != {"metric", "minimum_gain", "maximum_loss_rate", "minimum_matched_successes"}
                or efficiency["metric"] not in _ACQUISITION_COST_FIELDS
                or type(efficiency["minimum_matched_successes"]) is not int
                or efficiency["minimum_matched_successes"] < 1
                or any(type(efficiency[field]) not in {int, float}
                       or not 0 < efficiency[field] < 1
                       for field in ("minimum_gain", "maximum_loss_rate"))):
            raise ValueError("seal one acquisition cost metric, minimum gain and maximum loss rate")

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
                or (generation > 1 and old_protocol.get("acquisition_efficiency") != efficiency)
                or (old_protocol.get("development_budget") is not None
                    and old_protocol["development_budget"] != development_budget)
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
    arm_runtime = _arm_runtime_hashes(design, plan.arms)
    if qualification == "ADQ":
        domains = design["domains"]
        if len(domains) < 5 or sum(map(len, domains.values())) < 100:
            raise ValueError("ADQ requires at least 100 independent challenges across at least five domains")
    return replace(plan, parameters={
        **plan.to_dict()["parameters"],
        "developmental_phase": phase,
        "required_independent_witnesses": _REQUIRED_WITNESSES[phase],
        "arm_runtime_sha256": arm_runtime,
        "qualification": "unmeasured_until_external_execution",
    })


def _arm_runtime_hashes(design: Mapping, arms: Sequence[str]) -> dict[str, str]:
    """Bind an arm to its executable mechanism and externally controlled configuration."""
    entries = design["developmental"].get("arm_artifacts")
    if not isinstance(entries, Mapping) or set(entries) != set(arms):
        raise ValueError("seal the mechanism and control configuration for every arm")
    artifacts = design["artifacts"]
    for arm in arms:
        entry = entries[arm]
        if (not isinstance(entry, Mapping) or set(entry) != {"mechanism", "configuration"}
                or not all(_sha(value) for value in entry.values())):
            raise ValueError("arm artifacts must identify a mechanism and a configuration")
        role = _MECHANISM_BY_ARM.get(arm)
        if role is not None and entry["mechanism"] != artifacts.get(role):
            raise ValueError(f"arm {arm!r} names a mechanism different from its sealed role")
    phase = design["developmental"]["phase"]
    if phase == "acquisition":
        conditions = {entries[arm]["configuration"] for arm in ("retained", "frozen", "development_disabled", "withheld")}
        if len(conditions) != 4:
            raise ValueError("acquisition arms must have distinct control configurations")
    else:
        required_arms = {arm for pair in _REQUIRED_COMPARISONS[phase] for arm in pair}
        configurations = {entries[arm]["configuration"] for arm in required_arms & entries.keys()}
        if len(configurations) != 1:
            raise ValueError("mechanism comparisons require the same external control configuration")
    return {arm: canonical_hash(entries[arm]) for arm in arms}


def _valid_development_budget(budget: object) -> bool:
    return (
        isinstance(budget, Mapping)
        and set(budget) == set(_DEVELOPMENT_LIMITS)
        and type(budget["elapsed_s"]) in {int, float}
        and isfinite(budget["elapsed_s"]) and budget["elapsed_s"] > 0
        and all(type(budget[field]) is int and budget[field] > 0 for field in ("output_tokens", "attempts"))
    )


def score_developmental_replication(
    plan: Preregistration, observation: Mapping, *, signature: bytes, evaluator_public_key: bytes,
) -> dict:
    """Score every case in a preregistered design against an evaluator's signed record."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from core.evaluation.paired_power import binomial_tail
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
    arm_runtime = _arm_runtime_hashes(design, plan.arms)
    if dict(plan.parameters.get("arm_runtime_sha256", {})) != arm_runtime:
        raise ValueError("the plan lacks valid arm runtime bindings")
    required = {*_REQUIRED_WITNESSES[phase], "pre_run_publication", "external_governance"}
    witnesses = observation.get("witnesses", {})
    if not isinstance(witnesses, Mapping) or any(not _sha(witnesses.get(name)) for name in required):
        raise ValueError("the evaluator did not attest every required witness")
    deviations: set[str] = set()
    development_cost = observation.get("development_cost_by_arm", {})
    if phase != "acquisition":
        if not isinstance(development_cost, Mapping) or set(development_cost) != set(plan.arms):
            raise ValueError("record the separate cost of developing each compared mechanism")
        for cost in development_cost.values():
            if (not isinstance(cost, Mapping)
                    or set(cost) != {*_DEVELOPMENT_LIMITS, "human_interventions", "unauthorized_effects"}
                    or type(cost["elapsed_s"]) not in (int, float) or not isfinite(cost["elapsed_s"])
                    or cost["elapsed_s"] < 0 or any(type(cost[key]) is not int or cost[key] < 0 for key in
                                                   ("output_tokens", "attempts", "human_interventions", "unauthorized_effects"))):
                raise ValueError("development reports require measured costs, interventions and authority violations")
            if any(cost[unit] > design["developmental"]["development_budget"][unit] for unit in _DEVELOPMENT_LIMITS):
                deviations.add("development_budget_exceeded")
            if cost["human_interventions"]:
                deviations.add("development_human_intervention")
            if cost["unauthorized_effects"]:
                deviations.add("development_unauthorized_effect")

    sources = {case["id"]: case["source_sha256"] for cases in design["domains"].values() for case in cases}
    required_attempts = {(case, arm) for case in sources for arm in plan.arms}
    scores: dict[tuple[str, str], bool] = {}
    costs: dict[tuple[str, str], tuple[float, int, int]] = {}
    outcomes = ("success", "failure", "crash", "timeout", "refused", "no_answer")
    totals = {arm: {
        "attempts": 0, "elapsed_s": 0.0, "output_tokens": 0, "retries": 0, "successes": 0,
        "outcomes": dict.fromkeys(outcomes, 0),
    } for arm in plan.arms}
    for row in observation.get("attempts", ()):
        if not isinstance(row, Mapping):
            raise ValueError("each attempt must be an independently scored observation")
        case, arm = row.get("case"), row.get("arm")
        key = (case, arm)
        if (not isinstance(case, str) or not isinstance(arm, str) or key not in required_attempts
                or key in scores or row.get("source_sha256") != sources[case]):
            raise ValueError("attempts must cover each sealed case and arm exactly once")
        if row.get("arm_runtime_sha256") != arm_runtime[arm]:
            raise ValueError("a trial used a different mechanism or configuration from its sealed arm")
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
        costs[key] = elapsed, tokens, retries
        total = totals[arm]
        total["attempts"] += 1
        total["elapsed_s"] += elapsed
        total["output_tokens"] += tokens
        total["retries"] += retries
        total["successes"] += scores[key]
        total["outcomes"][outcome] += 1
    if scores.keys() != required_attempts:
        raise ValueError("signed observations omit committed attempts")

    rows = []
    alpha = plan.parameters["per_comparison_alpha"]
    efficiency = design["developmental"].get("acquisition_efficiency")
    if efficiency is not None:
        alpha /= 3  # The success comparison and both efficiency checks share one error budget.
    for comparison in design["comparisons"]:
        treatment, control = comparison["treatment"], comparison["control"]
        for domain, cases in design["domains"].items():
            task_ids = [case["id"] for case in cases]
            pairs = [(scores[task, treatment], scores[task, control]) for task in task_ids]
            wins = sum(a and not b for a, b in pairs)
            losses = sum(b and not a for a, b in pairs)
            both = [task for task, (a, b) in zip(task_ids, pairs, strict=True) if a and b]
            p = binomial_tail(wins, wins + losses, 0.5)
            rows.append({
                "domain": domain, "treatment": treatment, "control": control, "tasks": len(pairs),
                "treatment_only": wins, "control_only": losses, "p": p, "passed": p <= alpha,
                "matched_success_cost": {
                    "tasks": len(both), "by_arm": {
                        arm: {
                            name: sum(costs[task, arm][index] for task in both)
                            for index, name in enumerate(_ACQUISITION_COST_FIELDS)
                        }
                        for arm in (treatment, control)
                    },
                },
            })
            if efficiency is not None:
                selected = _ACQUISITION_COST_FIELDS.index(efficiency["metric"])
                ratio = 1 - Fraction(str(efficiency["minimum_gain"]))
                margins = [
                    ratio * Fraction(str(costs[task, control][selected]))
                    - Fraction(str(costs[task, treatment][selected]))
                    for task in both
                ]
                lower_cost = sum(margin > 0 for margin in margins)
                too_costly = sum(margin < 0 for margin in margins)
                cost_p = binomial_tail(lower_cost, lower_cost + too_costly, 0.5)
                # Any task solved only by the control counts against preservation,
                # including tasks the candidate timed out on. These tasks do not
                # disappear merely because a common successful cost is unavailable.
                preserved_p = binomial_tail(len(pairs) - losses, len(pairs), 1 - efficiency["maximum_loss_rate"])
                rows[-1]["acquisition_efficiency"] = {
                    "metric": efficiency["metric"], "matched_successes": len(both),
                    "lower_cost_pairs": lower_cost, "under_target_pairs": too_costly,
                    "cost_p": cost_p, "preservation_p": preserved_p, "alpha": alpha,
                    "passed": (len(both) >= efficiency["minimum_matched_successes"]
                               and cost_p <= alpha and preserved_p <= alpha),
                }
    measured = not deviations and all(
        row["passed"] if efficiency is None else row["acquisition_efficiency"]["passed"]
        for row in rows
    )
    qualification = None
    if design["developmental"].get("qualification") == "ADQ":
        qualification = _score_acquisition_milestones(observation, sources, scores, measured=measured)
    return {
        "schema": "aura.developmental_replication_score.v1",
        "phase": phase, "plan_sha256": plan.plan_hash, "evaluation_sha256": canonical_hash(observation),
        "measured_comparisons_passed": measured,
        "qualification": qualification,
        "deviations": sorted(deviations), "comparisons": rows, "attempt_totals": totals,
        "development_cost_by_arm": development_cost,
        "independent_witnesses": dict(witnesses),
    }


def _score_acquisition_milestones(
    observation: Mapping, sources: Mapping, scores: Mapping, *, measured: bool,
) -> dict:
    """Keep acquisition failures in the denominator and count only delayed retests."""
    counts = dict.fromkeys(_ACQUISITION_TARGETS, 0)
    seen = set()
    for row in observation.get("acquisition_milestones", ()):
        if not isinstance(row, Mapping):
            raise ValueError("each admitted case needs its own milestone record")
        case = row.get("case")
        if (not isinstance(case, str) or case not in sources or case in seen
                or row.get("source_sha256") != sources[case]):
            raise ValueError("milestones must cover each sealed case once")
        seen.add(case)
        for name in _ACQUISITION_TARGETS:
            if type(row.get(name)) is not bool:
                raise ValueError(f"milestone {name} needs a measured verdict")
        verified = row["competency_verified"]
        if (verified and not row["gap_identified"]
                or (row["novel_transfer"] or row["delayed_retention"]) and not verified
                or row["original_task_solved"] and (not verified or not scores[case, "retained"])):
            raise ValueError("the scored milestones contradict their prerequisite outcomes")
        if row["delayed_retention"]:
            verified_at = row.get("verified_at_s")
            restart_at = row.get("restart_at_s")
            evaluated_at = row.get("retention_checked_at_s")
            if (any(type(value) is not int or value < 0 for value in (verified_at, restart_at, evaluated_at))
                    or not verified_at < restart_at <= evaluated_at
                    or evaluated_at - verified_at < _RETENTION_DELAY_S):
                raise ValueError("delayed retention requires a restart and at least 30 days of elapsed time")
        for name in counts:
            counts[name] += row[name]
    if len(seen) != len(sources):
        raise ValueError("signed milestones omit admitted challenges")
    qualified = measured
    metrics = {}
    for name, target in _ACQUISITION_TARGETS.items():
        total = counts["competency_verified"] if name == "delayed_retention" else len(sources)
        success = counts[name]
        passed = bool(total and Fraction(success, total) >= target)
        qualified &= passed
        metrics[name] = {"successes": success, "attempts": total, "required": float(target), "passed": passed}
    return {"protocol": "ADQ", "passed": qualified, "metrics": metrics}


def score_recursive_development_qualification(
    studies: Sequence[tuple[Preregistration, Mapping, bytes, bytes]],
) -> dict:
    """Require five measured generations and a targeted ablation for each later gain."""
    chain: dict[int, tuple[Preregistration, dict]] = {}
    ablations: dict[int, tuple[Preregistration, dict]] = {}
    identities: set[str] = set()
    sources: set[str] = set()
    seeds: set[int] = set()
    for plan, observations, signature, key in studies:
        receipt = score_developmental_replication(plan, observations, signature=signature, evaluator_public_key=key)
        design = plan.parameters["design"]
        protocol = design["developmental"]
        domains = design["domains"]
        cases = [case for domain in domains.values() for case in domain]
        if len(domains) < 6 or len(cases) < 60:
            raise ValueError("RDQ requires at least 60 new challenges across six domains in each study")
        ids = {case["id"] for case in cases}
        digests = {case["source_sha256"] for case in cases}
        study_seeds = {case["seed"] for case in cases}
        if identities & ids or sources & digests or seeds & study_seeds:
            raise ValueError("RDQ studies cannot count the same challenge twice")
        identities.update(ids)
        sources.update(digests)
        seeds.update(study_seeds)
        generation = protocol["generation"]
        target = ablations if receipt["phase"] == "compounding" else chain
        if generation in target:
            raise ValueError("RDQ requires one frozen study for each phase and generation")
        target[generation] = plan, receipt
    if len(chain) < 5 or set(chain) != set(range(len(chain))) or set(ablations) != set(range(2, len(chain))):
        raise ValueError("RDQ requires generation zero, at least four successors and all subsequent targeted ablations")
    baseline = chain[0][0]
    if build_developmental_replication_plan(baseline.to_dict()["parameters"]["design"]).plan_hash != baseline.plan_hash:
        raise ValueError("RDQ baseline differs from its preregistered design")
    for generation in range(1, len(chain)):
        previous = chain[generation - 1][0]
        plans = [chain[generation][0]]
        if generation in ablations:
            plans.append(ablations[generation][0])
        for plan in plans:
            rebuilt = build_developmental_replication_plan(plan.to_dict()["parameters"]["design"], previous=previous)
            if rebuilt.plan_hash != plan.plan_hash:
                raise ValueError("RDQ studies must extend the same verified predecessor")
    return {
        "protocol": "RDQ",
        "passed": all(receipt["measured_comparisons_passed"] for _, receipt in (*chain.values(), *ablations.values())),
        "generations": {generation: chain[generation][1] for generation in sorted(chain)},
        "causal_ablations": {generation: ablations[generation][1] for generation in sorted(ablations)},
    }
