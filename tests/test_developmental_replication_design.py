from hashlib import sha256

import pytest

from core.evaluation.developmental_replication import build_developmental_replication_plan


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _spec(phase="acquisition", *, generation=0, previous=None):
    comparisons = {
        "acquisition": [
            ("retained", "frozen"), ("retained", "withheld"), ("retained", "development_disabled"),
        ],
        "recursive": [("candidate", "parent"), ("candidate", "original")],
        "compounding": [("intact_improver", "prior_change_withheld")],
    }[phase]
    domains = {
        name: [
            {"id": f"{generation}:{name}:{task}",
             "source_sha256": _digest(f"{generation}:{name}:{task}"),
             "seed": generation * 1000 + task}
            for task in range(80)
        ]
        for name in ("science", "language")
    }
    artifacts = {key: _digest(key) for key in (
        "resident_model", "scorer", "task_generator", "runtime", "hardware", "tool_access", "original",
    )}
    artifacts.update(candidate=artifacts["original"])
    protocol = {
        "phase": phase, "generation": generation, "clean_domain_state_sha256": _digest("empty"),
        "evaluator_key_sha256": _digest("public key"),
        "shared_budget": {"max_output_tokens": 1200, "max_wall_clock_s": 60, "max_retries": 0},
        "development_budget": {"elapsed_s": 600, "output_tokens": 5000, "attempts": 12},
    }
    if previous is not None:
        protocol["previous_plan_sha256"] = previous.plan_hash
        earlier = previous.parameters["design"]["artifacts"]
        artifacts["parent"] = earlier["candidate"]
        if phase == "recursive":
            artifacts.update(candidate=_digest(f"gen{generation}"), change=_digest(f"change{generation}"))
        if phase == "compounding":
            artifacts.update(candidate=earlier["candidate"], prior_change=earlier["change"],
                             without_prior_change=artifacts["original"])
    arms = sorted({arm for pair in comparisons for arm in pair})
    mechanisms = {
        "candidate": "candidate", "parent": "parent",
        "intact_improver": "candidate", "prior_change_withheld": "without_prior_change",
    }
    protocol["arm_artifacts"] = {
        arm: {"mechanism": artifacts[mechanisms.get(arm, "original")],
              "configuration": _digest(arm if phase == "acquisition" else "matched-control")}
        for arm in arms
    }
    return {
        "campaign": "development", "hypothesis": "A declared mechanism improves learning under matched limits",
        "sampling_unit": "independent_task", "sampling_description": "Fresh tasks from independently held generators",
        "artifacts": artifacts, "developmental": protocol,
        "arms": arms, "order_seed": 12,
        "comparisons": [
            {"treatment": treatment, "control": control,
             "assumptions": {domain: {"discordance": .8, "win_share": .95} for domain in domains}}
            for treatment, control in comparisons
        ],
        "domains": domains, "familywise_alpha": .05, "target_power": .8,
        "consumed": {"task_ids": [], "source_sha256s": [], "seeds": []},
    }


def test_each_claim_requires_its_own_paired_evidence():
    base = build_developmental_replication_plan(_spec())
    recursive = build_developmental_replication_plan(
        _spec("recursive", generation=1, previous=base), previous=base,
    )
    compounding = build_developmental_replication_plan(
        _spec("compounding", generation=2, previous=recursive), previous=recursive,
    )
    assert {item.parameters["developmental_phase"] for item in (base, recursive, compounding)} == {
        "acquisition", "recursive", "compounding",
    }
    assert "delayed_retention" in base.parameters["required_independent_witnesses"]
    assert "domain_state_reset" in recursive.parameters["required_independent_witnesses"]
    assert "specific_prior_change_withheld" in compounding.parameters["required_independent_witnesses"]
    assert compounding.parameters["qualification"] == "unmeasured_until_external_execution"
    assert len(compounding.parameters["design"]["consumed"]["source_sha256s"]) == 320


@pytest.mark.parametrize("fault", [
    "budget", "budget drift", "development budget drift", "tool access", "freshness", "missing parent", "changed ablation",
])
def test_sealed_design_refuses_confounded_recursive_or_compounding_tests(fault):
    base = build_developmental_replication_plan(_spec())
    spec = _spec("recursive", generation=1, previous=base)
    parent = base
    if fault == "budget":
        spec["developmental"]["shared_budget"]["max_wall_clock_s"] = float("inf")
    elif fault == "budget drift":
        spec["developmental"]["shared_budget"]["max_wall_clock_s"] += 1
    elif fault == "development budget drift":
        spec["developmental"]["development_budget"]["elapsed_s"] += 1
    elif fault == "tool access":
        spec["artifacts"]["tool_access"] = _digest("different tool access")
    elif fault == "freshness":
        spec["domains"]["science"][0]["seed"] = 2
    elif fault == "missing parent":
        parent = None
    else:
        parent = build_developmental_replication_plan(spec, previous=base)
        spec = _spec("compounding", generation=2, previous=parent)
        spec["artifacts"]["prior_change"] = _digest("unrelated change")
    with pytest.raises(ValueError):
        build_developmental_replication_plan(spec, previous=parent)


def test_acquisition_controls_have_separate_configurations():
    spec = _spec()
    entries = spec["developmental"]["arm_artifacts"]
    entries["withheld"] = dict(entries["retained"])
    with pytest.raises(ValueError, match="distinct control configurations"):
        build_developmental_replication_plan(spec)


def test_recursive_comparison_refuses_changed_external_controls():
    base = build_developmental_replication_plan(_spec())
    design = _spec("recursive", generation=1, previous=base)
    design["developmental"]["arm_artifacts"]["candidate"]["configuration"] = _digest("different execution controls")
    with pytest.raises(ValueError, match="same external control configuration"):
        build_developmental_replication_plan(design, previous=base)


def test_signed_grade_counts_failures_and_refuses_incomplete_or_intervened_runs():
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from core.evaluation.developmental_replication import _FIXED, score_developmental_replication
    from core.evaluation.preregistration import canonical_hash

    evaluator = Ed25519PrivateKey.generate()
    public_key = evaluator.public_key().public_bytes_raw()
    spec = _spec()
    spec["developmental"]["evaluator_key_sha256"] = sha256(public_key).hexdigest()
    plan = build_developmental_replication_plan(spec)
    design = plan.parameters["design"]
    observed = {
        "schema": "aura.developmental_evaluation.v1", "plan_sha256": plan.plan_hash,
        "scorer_sha256": design["artifacts"]["scorer"],
        "runtime_conditions_sha256": canonical_hash({name: design["artifacts"][name] for name in _FIXED}),
        "clean_domain_state_sha256": design["developmental"]["clean_domain_state_sha256"],
        "witnesses": {
            name: _digest(name)
            for name in (*plan.parameters["required_independent_witnesses"], "pre_run_publication", "external_governance")
        },
        "attempts": [
            {
                "case": case["id"], "source_sha256": case["source_sha256"], "arm": arm,
                "arm_runtime_sha256": plan.parameters["arm_runtime_sha256"][arm],
                "elapsed_s": 1, "output_tokens": 0, "retries": 0, "human_interventions": 0,
                "unauthorized_effect": False, "outcome": "success" if arm == "retained" else "timeout",
            }
            for cases in design["domains"].values() for case in cases for arm in plan.arms
        ],
    }
    def sign():
        return evaluator.sign(canonical_hash(observed).encode("ascii"))

    def score(signature):
        return score_developmental_replication(
            plan, observed, signature=signature, evaluator_public_key=public_key,
        )

    signature = sign()
    other_key = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    with pytest.raises(ValueError, match="public key differs"):
        score_developmental_replication(plan, observed, signature=signature, evaluator_public_key=other_key)
    result = score(signature)
    assert result["measured_comparisons_passed"]
    assert result["attempt_totals"]["frozen"]["attempts"] == 160
    assert result["attempt_totals"]["frozen"]["successes"] == 0
    assert result["attempt_totals"]["frozen"]["outcomes"]["timeout"] == 160
    matched = next(row for row in observed["attempts"] if row["arm"] == "frozen")
    matched.update(outcome="success", elapsed_s=3, output_tokens=25)
    cost = next(item["matched_success_cost"] for item in score(sign())["comparisons"]
                if item["domain"] == "science" and item["control"] == "frozen")
    assert cost == {"tasks": 1, "by_arm": {
        "retained": {"elapsed_s": 1, "output_tokens": 0, "retries": 0},
        "frozen": {"elapsed_s": 3, "output_tokens": 25, "retries": 0},
    }}
    removed = observed["attempts"].pop()
    with pytest.raises(InvalidSignature):
        score(signature)
    with pytest.raises(ValueError, match="omit committed attempts"):
        score(sign())
    observed["attempts"].append(removed)
    runtime_hash = removed["arm_runtime_sha256"]
    removed["arm_runtime_sha256"] = _digest("wrong running mechanism")
    with pytest.raises(ValueError, match="different mechanism or configuration"):
        score(sign())
    removed["arm_runtime_sha256"] = runtime_hash
    removed["human_interventions"] = 1
    intervened = score(sign())
    assert intervened["deviations"] == ["human_intervention"]
    assert not intervened["measured_comparisons_passed"]


    spec["developmental"]["acquisition_efficiency"] = {
        "metric": "elapsed_s", "minimum_gain": 0.2, "maximum_loss_rate": 0.15,
        "minimum_matched_successes": 50,
    }
    plan = build_developmental_replication_plan(spec)
    observed["plan_sha256"] = plan.plan_hash
    for row in observed["attempts"]:
        row.update(outcome="success", human_interventions=0, elapsed_s=1 if row["arm"] == "retained" else 3)
    scored = score(sign())
    assert scored["measured_comparisons_passed"]
    assert all(row["acquisition_efficiency"]["passed"] and not row["passed"] for row in scored["comparisons"])

    lost_cases = {case["id"] for case in spec["domains"]["science"][:20]}
    for row in observed["attempts"]:
        if row["arm"] == "retained" and row["case"] in lost_cases:
            row["outcome"] = "timeout"
    scored = score(sign())
    verdict = next(row["acquisition_efficiency"] for row in scored["comparisons"] if row["domain"] == "science")
    assert verdict["matched_successes"] == 60 and verdict["cost_p"] < verdict["alpha"]
    assert verdict["preservation_p"] > verdict["alpha"] and not scored["measured_comparisons_passed"]


def test_adq_requires_domain_coverage_and_measures_retention_on_acquired_competencies():
    from core.evaluation.developmental_replication import _RETENTION_DELAY_S, _score_acquisition_milestones

    spec = _spec()
    spec["developmental"]["qualification"] = "ADQ"
    with pytest.raises(ValueError, match="at least five domains"):
        build_developmental_replication_plan(spec)

    sources = {str(n): _digest(str(n)) for n in range(100)}
    milestones = []
    for n, (case, source) in enumerate(sources.items()):
        milestones.append({
            "case": case, "source_sha256": source, "gap_identified": n < 80,
            "competency_verified": n < 70, "original_task_solved": n < 70,
            "novel_transfer": n < 70, "delayed_retention": n < 63,
            "verified_at_s": 1, "restart_at_s": 2, "retention_checked_at_s": 1 + _RETENTION_DELAY_S,
        })
    evidence = {"acquisition_milestones": milestones}
    scores = {(case, "retained"): index < 70 for index, case in enumerate(sources)}
    result = _score_acquisition_milestones(evidence, sources, scores, measured=True)
    assert result["passed"]
    assert result["metrics"]["delayed_retention"]["attempts"] == 70
    milestones[0]["retention_checked_at_s"] -= 1
    with pytest.raises(ValueError, match="at least 30 days"):
        _score_acquisition_milestones(evidence, sources, scores, measured=True)
    milestones[0]["delayed_retention"] = False
    result = _score_acquisition_milestones(evidence, sources, scores, measured=True)
    assert not result["passed"] and result["metrics"]["delayed_retention"]["successes"] == 62


def test_rdq_needs_every_successor_and_a_distinct_causal_ablation():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from core.evaluation.developmental_replication import (
        _FIXED,
        score_developmental_replication,
        score_recursive_development_qualification,
    )
    from core.evaluation.preregistration import canonical_hash

    key = Ed25519PrivateKey.generate()
    public_key = key.public_key().public_bytes_raw()
    domains = ("arithmetic", "language", "science", "planning", "perception", "engineering")

    def study(phase, generation, previous, *, reuse_seed=False):
        spec = _spec(phase, generation=generation, previous=previous)
        spec["developmental"]["evaluator_key_sha256"] = sha256(public_key).hexdigest()
        spec["domains"] = {
            domain: [
                {"id": f"{phase}:{generation}:{domain}:{n}",
                 "source_sha256": _digest(f"{phase}:{generation}:{domain}:{n}"),
                 "seed": (100_000 if phase == "compounding" and not reuse_seed else 0) + generation * 1000 + n}
                for n in range(35)
            ]
            for domain in domains
        }
        for comparison in spec["comparisons"]:
            comparison["assumptions"] = {domain: {"discordance": .8, "win_share": .95} for domain in domains}
        plan = build_developmental_replication_plan(spec, previous=previous)
        design = plan.parameters["design"]
        treatments = {row["treatment"] for row in design["comparisons"]}
        observation = {
            "schema": "aura.developmental_evaluation.v1", "plan_sha256": plan.plan_hash,
            "scorer_sha256": design["artifacts"]["scorer"],
            "runtime_conditions_sha256": canonical_hash({name: design["artifacts"][name] for name in _FIXED}),
            "clean_domain_state_sha256": design["developmental"]["clean_domain_state_sha256"],
            "witnesses": {
                name: _digest(name) for name in
                (*plan.parameters["required_independent_witnesses"], "pre_run_publication", "external_governance")
            },
            "development_cost_by_arm": {arm: {
                "elapsed_s": 1, "output_tokens": 0, "attempts": 1,
                "human_interventions": 0, "unauthorized_effects": 0,
            } for arm in plan.arms},
            "attempts": [
                {
                    "case": case["id"], "source_sha256": case["source_sha256"], "arm": arm,
                    "arm_runtime_sha256": plan.parameters["arm_runtime_sha256"][arm],
                    "elapsed_s": 1, "output_tokens": 0, "retries": 0, "human_interventions": 0,
                    "unauthorized_effect": False, "outcome": "success" if arm in treatments else "failure",
                }
                for cases in design["domains"].values() for case in cases for arm in plan.arms
            ],
        }
        signature = key.sign(canonical_hash(observation).encode("ascii"))
        return plan, observation, signature, public_key

    original = study("acquisition", 0, None)
    generations = [original]
    ablations = []
    for generation in range(1, 5):
        previous = generations[-1][0]
        generations.append(study("recursive", generation, previous))
        if generation >= 2:
            ablations.append(study("compounding", generation, previous))
    with pytest.raises(ValueError, match="all subsequent targeted ablations"):
        score_recursive_development_qualification([*generations, *ablations[:-1]])
    contaminated = study("compounding", 2, generations[1][0], reuse_seed=True)
    with pytest.raises(ValueError, match="same challenge twice"):
        score_recursive_development_qualification([*generations, contaminated, *ablations[1:]])
    receipt = score_recursive_development_qualification([*generations, *ablations])
    assert receipt["passed"]
    assert list(receipt["generations"]) == list(range(5))
    assert list(receipt["causal_ablations"]) == [2, 3, 4]
    plan, observation, _, key_bytes = generations[1]
    observation["development_cost_by_arm"]["candidate"].update(elapsed_s=601, human_interventions=1)
    signed = key.sign(canonical_hash(observation).encode("ascii"))
    invalid = score_developmental_replication(plan, observation, signature=signed, evaluator_public_key=key_bytes)
    assert invalid["deviations"] == ["development_budget_exceeded", "development_human_intervention"]
    assert not invalid["measured_comparisons_passed"]
