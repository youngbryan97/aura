from __future__ import annotations

import json
import random

import pytest

from core.cognition.finite_state_abstraction import (
    AmbiguousActionCorrespondence,
    FiniteCompositionCheck,
    FiniteObservationWorld,
    abstract_finite_outcomes,
    abstract_finite_world,
    discover_finite_action_correspondence,
    recheck_finite_abstraction,
    recheck_finite_outcomes,
    transfer_finite_abstraction,
    transfer_finite_outcomes,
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


@pytest.mark.asyncio
async def test_native_outcome_transfer_reconstructs_local_actions_without_solving_again(monkeypatch):
    from core.cognition import what_a_small_world_comes_to
    from core.cognition.native_problem import work_out_native_problem

    source = FiniteObservationWorld.model_validate({
        "start": "intake",
        "states": {
            "intake": {"observation": "waiting", "transitions": {"process": "audit", "reject": "lost"}},
            "audit": {"observation": "in review", "owner": "against", "transitions": {"ack": "sent"}},
            "sent": {"observation": "accepted", "terminal": 1},
            "lost": {"observation": "discarded", "terminal": -1},
        },
    })
    target = FiniteObservationWorld.model_validate({
        "start": "landing",
        "states": {
            "landing": {"observation": "sand", "transitions": {"climb": "ridge", "jump": "ridge", "dive": "cave"}},
            "ridge": {"observation": "wind", "owner": "against", "transitions": {"push": "shelter"}},
            "shelter": {"observation": "roof", "terminal": 1},
            "cave": {"observation": "flooded", "terminal": -1},
        },
    })
    prior = abstract_finite_outcomes(source)

    def fail_on_search(*args, **kwargs):
        pytest.fail("a verified outcome must transfer without a second game search")

    monkeypatch.setattr(what_a_small_world_comes_to, "worked_out_by_number", fail_on_search)
    direct = transfer_finite_outcomes(source, prior, target)
    assert recheck_finite_outcomes(target, direct)
    assert direct["reused_from"] == prior["receipt_sha256"]
    assert direct["outcomes"][direct["start_class"]] == [1, 2]
    assert direct["optimal_actions_by_state"]["landing"] == ["climb", "jump"]

    async def answer(world, **options):
        return await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
            "inputs": {"source": source.model_dump(), "receipt": prior, "target": world,
                       "outcome_only": True, **options},
        }), within_s=5)

    result = await answer(target.model_dump())
    assert result is not None and result.complete
    assert result.receipt["worker_evidence"] == direct
    assert 'The optimal first actions are ["climb", "jump"].' in result.text

    changed = target.model_dump()
    changed["states"]["ridge"]["transitions"]["idle"] = "ridge"
    reply = await answer(changed)
    assert reply is not None and not reply.complete
    assert "no equivalent source outcome class" in reply.text
    assert not recheck_finite_outcomes(FiniteObservationWorld.model_validate(changed), direct)

    invalid = await answer(target.model_dump(), actions={"jump": "process"})
    assert invalid is not None and not invalid.complete
    assert "without matching individual operations" in invalid.text

    forged = {**prior, "optimal_actions_by_state": {**prior["optimal_actions_by_state"], "intake": ["reject"]}}
    with pytest.raises(ValueError, match="does not verify"):
        transfer_finite_outcomes(source, forged, target)


@pytest.mark.asyncio
async def test_native_transfer_compares_composed_effects_after_renaming():
    from core.cognition.native_problem import work_out_native_problem

    source = {"start": "0", "states": {
        str(i): {"observation": str(i), "transitions": {
            "advance": str((i + 1) % 4), "reverse": str((i - 1) % 4), "reflect": str(-i % 4),
        }} for i in range(4)
    }}
    actions = {"turn": "advance", "back": "reverse", "flip": "reflect"}
    target = {"start": "p0", "states": {
        f"p{i}": {"observation": str(i), "transitions": {
            label: f"p{source['states'][str(i)]['transitions'][original]}"
            for label, original in actions.items()
        }} for i in range(4)
    }}

    async def solve(left, right, repeat=1, *, target_repeat=1, comparison="final"):
        answer = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
            "inputs": {"source": source, "receipt": abstract_finite_world(FiniteObservationWorld.model_validate(source)),
                       "target": target, "discover_actions": True,
                       "composition": {"source": {"steps": left, "repeat": repeat},
                                       "target": {"steps": right, "repeat": target_repeat},
                                       "comparison": comparison}},
        }), within_s=5)
        assert answer is not None and answer.complete
        evidence = answer.receipt["worker_evidence"]
        effect = evidence["composition"]
        assert effect["transfer_sha256"] == evidence["certificate"]["receipt_sha256"]
        assert effect["receipt_sha256"] == canonical_request_hash(
            {key: value for key, value in effect.items() if key != "receipt_sha256"},
        )
        return effect

    # Unequal words can have identical effects, including over enormous powers.
    proved = await solve(["advance"], ["back"], 10**60 + 3)
    assert proved["status"] == "proved" and proved["applicable_states"] == 4

    refuted = await solve(["advance", "reflect"], ["flip", "turn"])
    assert refuted["status"] == "refuted"
    witness = refuted["counterexample"]
    assert witness["target_state"] == "p0"
    assert witness["source_after_class"] != witness["target_after_class_in_source"]


    # The two directions both return to the start after an even number of
    # moves, yet disagree at intermediate checkpoints.
    repeat = 10**60
    endpoint = await solve(["advance"], ["back"], repeat, target_repeat=repeat)
    assert endpoint["status"] == "proved"
    trace = await solve(["advance"], ["back"], repeat, target_repeat=repeat, comparison="checkpoints")
    assert trace["status"] == "refuted" and trace["counterexample"]["checkpoint"] == 1
    matched = await solve(["advance"], ["turn"], repeat, target_repeat=repeat, comparison="checkpoints")
    assert matched["status"] == "proved" and matched["applicable_states"] == 4


def test_checkpoint_comparison_counts_a_common_stop_at_its_actual_depth():
    world = FiniteObservationWorld.model_validate({"start": "one", "states": {
        "one": {"observation": "one", "transitions": {"go": "two"}},
        "two": {"observation": "two", "transitions": {"go": "end"}},
        "end": {"observation": "end", "terminal": 0},
    }})
    receipt = abstract_finite_world(world)

    def compare(repeat, right_repeat=None):
        check = FiniteCompositionCheck(
            source={"steps": ["go"], "repeat": repeat},
            target={"steps": ["go"], "repeat": repeat if right_repeat is None else right_repeat},
            comparison="checkpoints",
        )
        return transfer_finite_abstraction(world, receipt, world, None, {}, composition=check)["composition"]

    first = compare(1)
    assert (first["applicable_states"], first["blocked_states"]) == (2, 1)
    second = compare(2)
    assert (second["applicable_states"], second["blocked_states"]) == (1, 2)
    assert compare(10**60)["status"] == "unresolved"
    with pytest.raises(ValueError, match="same number of blocks"):
        compare(2, 3)


def test_composition_preserves_applicability_and_rejects_vacuous_proofs():
    world = FiniteObservationWorld.model_validate(_model())
    receipt = abstract_finite_world(world)

    def compare(left, right, repeat=1):
        check = FiniteCompositionCheck.model_validate(
            {"source": {"steps": left, "repeat": repeat}, "target": {"steps": right}},
        )
        return transfer_finite_abstraction(world, receipt, world, None, {}, composition=check)["composition"]

    result = compare(["advance", "land"], ["advance", "land"])
    assert result["status"] == "proved"
    assert result["applicable_states"] == 3 and result["blocked_states"] == 5

    result = compare(["advance", "land"], ["land", "advance"])
    assert result["status"] == "refuted"
    assert result["counterexample"]["target_after_class_in_source"] is None
    assert result["counterexample"]["source_after_class"] is not None

    result = compare(["land", "advance"], ["land", "advance"])
    assert result["status"] == "unresolved" and result["blocked_states"] == 8

    result = compare(["advance"], [], repeat=0)
    assert result["status"] == "proved" and result["applicable_states"] == 8
    with pytest.raises(ValueError, match="undeclared operations"):
        compare(["unobserved"], [])


@pytest.mark.asyncio
async def test_trace_discovers_a_successor_identity_before_its_state_is_described():
    from core.cognition.native_problem import work_out_native_problem

    spec = {
        "start": "gate", "coverage": "reachable",
        "states": {"gate": {"observation": "waiting", "legal_actions": ["survey"]}},
        "observations": [{"before": "gate", "action": "survey", "after": "alcove"}],
    }

    async def run():
        answer = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite trace model", "inputs": spec,
        }), within_s=5)
        assert answer is not None
        return answer, answer.receipt["worker_evidence"]

    outcome, gap = await run()
    assert not outcome.complete and "Observe the state 'alcove'" in outcome.text
    assert gap["missing_state_observations"] == ["alcove"]
    assert gap["next_observation"] == {
        "kind": "observe_state", "state": "alcove", "path": spec["observations"],
    }
    assert "world" not in gap

    spec["states"]["alcove"] = {"observation": "there is a stable platform", "terminal": 1}
    outcome, proved = await run()
    assert outcome.complete and proved["states_in_scope"] == 2
    assert "terminal value 1 in 1 action." in outcome.text
    assert proved["world"]["states"]["gate"]["transitions"] == {"survey": "alcove"}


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


def test_splitter_refinement_matches_full_signatures_on_sparse_cyclic_worlds():
    from core.cognition.finite_state_abstraction import _stable_classes

    rng = random.Random(37)
    for _ in range(40):
        choices = [
            {action: rng.randrange(16) for action in ("a", "b", "c") if rng.randrange(3)}
            for _ in range(16)
        ]
        raw = {
            f"{state}:{copy}": {
                "observation": f"observed {state % 3}",
                "transitions": {action: f"{following}:{rng.randrange(3)}"
                                for action, following in choices[state].items()},
            }
            for state in range(16) for copy in range(3)
        }
        model = FiniteObservationWorld.model_validate({"start": "0:0", "states": raw})
        rows = sorted(model.states.items())
        partition = {name: row.observation for name, row in rows}
        while True:
            numbers = {}
            refined = {}
            for name, row in rows:
                key = (partition[name], tuple(sorted((action, partition[following])
                       for action, following in row.transitions.items())))
                refined[name] = numbers.setdefault(key, len(numbers))
            if partition == refined:
                break
            partition = refined
        assert _stable_classes(model.states) == partition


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
    assert "terminal value 1 in 2 actions" in result.text
    assert 'An optimal first action is "advance".' in result.text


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


def _transfer():
    source = _model()
    names = {name: f"moved_{name}" for name in source["states"]}
    states = {}
    for name, row in source["states"].items():
        states[names[name]] = {
            **row, "transitions": {f"new_{action}": names[target] for action, target in row.get("transitions", {}).items()},
        }
    states["spare_entry"] = dict(states["moved_north"])
    target = {"start": "spare_entry", "states": states}
    correspondence = {moved: original for original, moved in names.items()}
    correspondence["spare_entry"] = "north"
    actions = {"new_advance": "advance", "new_land": "land"}
    return source, target, correspondence, actions


def test_transferred_proof_needs_no_search_and_rejects_changed_action(monkeypatch):
    from core.cognition import what_a_small_world_comes_to as solver

    raw, target, states, actions = _transfer()
    source = FiniteObservationWorld.model_validate(raw)
    artifact = json.loads(json.dumps(abstract_finite_world(source)))

    def no_search(*args, **kwargs):
        pytest.fail("certificate replay must not perform game search")

    monkeypatch.setattr(solver, "worked_out_by_number", no_search)
    moved = FiniteObservationWorld.model_validate(target)
    assert recheck_finite_abstraction(source, artifact)
    proof = transfer_finite_abstraction(source, artifact, moved, states, actions)
    assert proof["reused_from"] == artifact["receipt_sha256"]
    assert proof["outcomes"][proof["start_class"]] == (1, 2)
    assert proof["optimal_actions"][proof["start_class"]] == ["new_advance"]
    assert proof["class_by_state"]["spare_entry"] == proof["class_by_state"]["moved_south"]
    assert recheck_finite_abstraction(moved, proof)

    target["states"]["moved_right"]["transitions"]["new_land"] = "moved_failure"
    changed = FiniteObservationWorld.model_validate(target)
    with pytest.raises(ValueError, match="changes the observed behavior"):
        transfer_finite_abstraction(source, artifact, changed, states, actions)
    assert not recheck_finite_abstraction(changed, proof)


@pytest.mark.asyncio
async def test_registered_transfer_reopens_a_certificate_in_a_fresh_worker():
    from core.cognition.native_problem import work_out_native_problem

    source, target, states, actions = _transfer()
    acquired = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite state abstraction",
        "inputs": {**source, "show_certificate": True},
    }), within_s=5)
    assert acquired is not None and acquired.complete
    artifact = json.loads(acquired.text.split("```json\n")[1].split("\n```")[0])

    async def run(*, derive=False):
        return await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
            "inputs": {
                "source": source, "receipt": artifact, "target": target, "actions": actions,
                **({} if derive else {"states": states}),
            },
        }), within_s=5)

    result = await run(derive=True)
    assert result is not None and result.complete
    assert 'An optimal first action is "new_advance".' in result.text
    target["states"]["moved_right"]["transitions"]["new_land"] = "moved_failure"
    withheld = await run()
    assert withheld is not None and not withheld.complete
    assert "changes the observed behavior" in withheld.text


def test_state_correspondence_follows_actions_and_outcomes_instead_of_labels():
    raw, target, explicit, actions = _transfer()
    source = FiniteObservationWorld.model_validate(raw)
    moved = FiniteObservationWorld.model_validate(target)
    artifact = abstract_finite_world(source)
    direct = transfer_finite_abstraction(source, artifact, moved, explicit, actions)
    discovered = transfer_finite_abstraction(source, artifact, moved, None, actions)
    assert discovered == direct
    target["states"]["moved_east"]["transitions"]["advance"] = "moved_blocked"
    with pytest.raises(ValueError, match="merges distinct legal choices"):
        transfer_finite_abstraction(source, artifact, FiniteObservationWorld.model_validate(target), None, actions)


@pytest.mark.parametrize("mapping", [{"unseen_target": "advance"}, {"unseen_target": "unseen_source"},
                                    {"new_advance": "unseen_source"}])
@pytest.mark.parametrize("derive_states", [False, True])
def test_transfer_requires_observation_of_every_declared_action_correspondence(mapping, derive_states):
    raw, renamed, explicit, actions = _transfer()
    source = FiniteObservationWorld.model_validate(raw)
    target = FiniteObservationWorld.model_validate(renamed)
    with pytest.raises(ValueError, match="action correspondence refers to an action absent from its world"):
        transfer_finite_abstraction(
            source, abstract_finite_world(source), target, None if derive_states else explicit, {**actions, **mapping},
        )


@pytest.mark.asyncio
async def test_native_composition_does_not_report_an_unobserved_action_correspondence():
    from core.cognition.native_problem import work_out_native_problem

    source, target, states, actions = _transfer()
    request = {"schema": "aura.native_problem.v1", "backend": "finite abstraction transfer", "inputs": {
        "source": source, "receipt": abstract_finite_world(FiniteObservationWorld.model_validate(source)),
        "target": target, "states": states, "actions": {**actions, "unseen_target": "unseen_source"},
        "composition": {"source": {"steps": ["advance", "land"]}, "target": {"steps": ["new_advance", "new_land"]}},
    }}
    answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert answer is not None and not answer.complete
    assert answer.receipt["worker_evidence"] == {"status": "unresolved"}
    assert "action absent from its world" in answer.text
    request["inputs"]["actions"] = actions
    checked = await work_out_native_problem(json.dumps(request), within_s=8)
    assert checked is not None and checked.complete
    assert checked.receipt["worker_evidence"]["observed_correspondence"]["actions"] == actions


@pytest.mark.asyncio
async def test_finite_transfer_discovers_action_meaning_from_outcomes_in_both_directions():
    from core.cognition.native_problem import work_out_native_problem

    source, target, _, expected = _transfer()
    source["states"]["south"]["observation"] = "at secondary gate"
    target["states"]["moved_south"]["observation"] = "at secondary gate"
    original = FiniteObservationWorld.model_validate(source)
    moved = FiniteObservationWorld.model_validate(target)
    assert discover_finite_action_correspondence(original, moved, {}) == expected
    assert discover_finite_action_correspondence(moved, original, {}) == {right: left for left, right in expected.items()}
    proof = abstract_finite_world(original)

    async def transfer():
        native = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
            "inputs": {"source": source, "receipt": proof, "target": target, "discover_actions": True},
        }), within_s=5)
        assert native is not None
        return native

    native = await transfer()
    assert native.complete and '"new_advance" ↔ "advance"' in native.text
    evidence = native.receipt["worker_evidence"]
    assert evidence["observed_correspondence"]["actions"] == expected
    assert evidence["observed_correspondence"]["certificate_sha256"] == evidence["certificate"]["receipt_sha256"]
    assert recheck_finite_abstraction(moved, evidence["certificate"])

    target["states"]["moved_right"]["transitions"]["new_land"] = "moved_failure"
    # Each action still has the same local profile. Its composition no longer
    # preserves the complete model's behavior at every checkpoint.
    native = await transfer()
    assert not native.complete and "no action correspondence fits the observed behavior" in native.text


def test_action_correspondence_surfaces_symmetry_and_accepts_an_observed_anchor():
    def world(actions):
        return FiniteObservationWorld.model_validate({"start": "start", "states": {
            "start": {"observation": "ready", "transitions": dict.fromkeys(actions, "end")},
            "end": {"observation": "settled", "terminal": 1},
        }})

    source = world(("inspect", "read"))
    target = world(("uno", "dos"))
    with pytest.raises(AmbiguousActionCorrespondence, match="more than one action correspondence") as disputed:
        discover_finite_action_correspondence(source, target, {})
    assert disputed.value.target_action == "dos"
    assert disputed.value.source_candidates == ("inspect", "read")
    assert discover_finite_action_correspondence(source, target, {"uno": "read"}) == {
        "uno": "read", "dos": "inspect",
    }


@pytest.mark.asyncio
async def test_action_correspondence_can_translate_anchored_observation_labels():
    from core.cognition.native_problem import work_out_native_problem

    source, target, _, expected = _transfer()
    observation_names = {
        "pixel-grid pulse": "at checkpoint", "pixel-grid turn": "at approach", "pixel-grid settled": "settled",
    }
    source_to_target = {label: name for name, label in observation_names.items()}
    for row in target["states"].values():
        row["observation"] = source_to_target[row["observation"]]
    artifact = abstract_finite_world(FiniteObservationWorld.model_validate(source))

    async def solve(observations):
        native = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
            "inputs": {"source": source, "receipt": artifact, "target": target, "discover_actions": True,
                       "observations": observations},
        }), within_s=5)
        assert native is not None
        return native

    positive = await solve(observation_names)
    assert positive.complete and "uses the supplied correspondence between observation labels" in positive.text
    evidence = positive.receipt["worker_evidence"]
    assert evidence["observed_correspondence"]["actions"] == expected
    assert evidence["observed_correspondence"]["declared_observations"] == observation_names
    assert recheck_finite_abstraction(FiniteObservationWorld.model_validate(target), evidence["certificate"])

    missing = await solve({})
    assert not missing.complete
    wrong = await solve({**observation_names, "pixel-grid pulse": "at approach", "pixel-grid turn": "at checkpoint"})
    assert not wrong.complete
    merged = await solve({**observation_names, "pixel-grid pulse": "at approach"})
    assert not merged.complete and "merges distinct readings" in merged.text


@pytest.mark.asyncio
async def test_worker_discovers_both_observation_names_and_actions_without_a_dictionary():
    from core.cognition.native_problem import work_out_native_problem

    source, target, _, actions = _transfer()
    observations = {"at checkpoint": "chime-f", "at approach": "pulsing bar", "settled": "chime-g"}
    for row in target["states"].values():
        row["observation"] = observations[row["observation"]]
    source_certificate = abstract_finite_world(FiniteObservationWorld.model_validate(source))
    result = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
        "inputs": {"source": source, "receipt": source_certificate, "target": target,
                   "discover_actions": True, "discover_observations": True},
    }), within_s=5)
    assert result is not None and result.complete, None if result is None else result.text
    evidence = result.receipt["worker_evidence"]
    assert evidence["observed_correspondence"]["actions"] == actions
    assert evidence["observed_correspondence"]["observations"] == {label: raw for raw, label in observations.items()}
    assert recheck_finite_abstraction(FiniteObservationWorld.model_validate(target), evidence["certificate"])


def test_joint_discovery_leaves_symmetric_observation_names_open_until_anchored():
    from core.cognition.finite_state_abstraction import discover_finite_correspondences

    def world(actions, observations):
        return FiniteObservationWorld.model_validate({"start": "start", "states": {
            "start": {"observation": observations[0], "transitions": dict(zip(actions, ("a", "b"), strict=True))},
            "a": {"observation": observations[1], "terminal": 1},
            "b": {"observation": observations[2], "terminal": 1},
        }})

    source = world(("save", "park"), ("free", "upper", "lower"))
    target = world(("one", "two"), ("blink", "amber", "cyan"))
    with pytest.raises(AmbiguousActionCorrespondence, match="more than one"):
        discover_finite_correspondences(source, target, {}, {}, discover_actions=True)
    actions, observations = discover_finite_correspondences(
        source, target, {}, {"amber": "upper"}, discover_actions=True,
    )
    assert actions == {"one": "save", "two": "park"}
    assert observations == {"blink": "free", "amber": "upper", "cyan": "lower"}


def test_draw_strategy_avoids_a_forced_loss_and_transfers_from_legacy_proofs():
    world = FiniteObservationWorld.model_validate({
        "start": "start", "states": {
            "start": {"observation": "choice", "transitions": {"wait": "start", "cross": "loss", "stop": "draw"}},
            "loss": {"observation": "settled", "terminal": -1},
            "draw": {"observation": "settled", "terminal": 0},
        },
    })
    current = abstract_finite_world(world)
    start = current["start_class"]
    assert current["outcomes"][start] == (0, -1)
    assert current["optimal_actions"][start] == ["stop", "wait"]
    old = {key: value for key, value in current.items() if key != "receipt_sha256"}
    old["schema"] = "aura.finite_state_abstraction.v1"
    old["optimal_actions"] = [[] for _ in current["outcomes"]]
    old["receipt_sha256"] = canonical_request_hash(old)
    assert recheck_finite_abstraction(world, old)
    transferred = transfer_finite_abstraction(world, old, world, None, {})
    assert transferred["optimal_actions"][transferred["start_class"]] == ["stop", "wait"]
    assert recheck_finite_abstraction(world, transferred)


@pytest.mark.asyncio
async def test_trace_worker_acquires_checks_and_reuses_a_transition_model():
    from core.cognition.native_problem import work_out_native_problem

    observations = [
        {"before": state, "action": action, "after": successor}
        for state in ("loading", "return")
        for action, successor in (("sort", "sorted"), ("discard", "lost"))
    ]
    trace = {
        "start": "loading",
        "states": {
            "loading": {"observation": "ready", "legal_actions": ["sort", "discard"]},
            "return": {"observation": "ready", "legal_actions": ["sort", "discard"]},
            "sorted": {"observation": "done", "terminal": 1, "legal_actions": []},
            "lost": {"observation": "failure", "terminal": -1, "legal_actions": []},
        },
        "observations": observations,
    }

    async def solve(backend, inputs):
        answer = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs,
        }), within_s=5)
        assert answer is not None
        return answer

    partial = await solve("finite trace model", {**trace, "observations": observations[:3] + observations[:1]})
    gap = partial.receipt["worker_evidence"]
    assert not partial.complete
    assert gap["observed_state_actions"] == 3
    assert gap["missing"] == [["return", "discard"]]
    assert "world" not in gap

    answer = await solve("finite trace model", {**trace, "show_certificate": True})
    assert answer.complete
    assert "terminal value 1 in 1 action." in answer.text
    artifact = answer.receipt["worker_evidence"]
    assert artifact["trace_sha256"] != gap["trace_sha256"]
    assert artifact["abstraction"]["classes"] == 3
    reused = await solve("finite abstraction transfer", {
        "source": artifact["world"], "receipt": artifact["abstraction"],
        "target": {**artifact["world"], "start": "return"},
    })
    assert reused.complete and 'An optimal first action is "sort".' in reused.text

    conflict = await solve("finite trace model", {
        **trace, "observations": [*observations, {**observations[-1], "after": "sorted"}],
    })
    assert not conflict.complete
    assert "disagree" in conflict.text
    assert conflict.receipt["worker_evidence"]["conflicts"] == [
        {"state": "return", "action": "discard", "successors": ["lost", "sorted"]},
    ]
    assert "next_observation" not in conflict.receipt["worker_evidence"]


@pytest.mark.asyncio
async def test_reachable_trace_covers_every_discovered_choice_without_requiring_unreachable_trials():
    from core.cognition.native_problem import work_out_native_problem

    states = {
        "loading": {"observation": "ready", "legal_actions": ["advance"]},
        "finished": {"observation": "done", "terminal": 1, "legal_actions": []},
        "alternate": {"observation": "elsewhere", "legal_actions": ["return"]},
    }

    async def prove(after, coverage):
        problem = json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite trace model",
            "inputs": {"start": "loading", "states": states, "coverage": coverage,
                       "observations": [{"before": "loading", "action": "advance", "after": after}]},
        })
        result = await work_out_native_problem(problem, within_s=5)
        assert result is not None
        return result

    inventory = await prove("finished", "inventory")
    assert not inventory.complete
    reachable = await prove("finished", "reachable")
    assert reachable.complete
    assert "2 states reached" in reachable.text and "inventory lists 3 states" in reachable.text
    assert set(reachable.receipt["worker_evidence"]["world"]["states"]) == {"loading", "finished"}
    assert reachable.receipt["worker_evidence"]["declared_state_actions"] == 1

    changed = await prove("alternate", "reachable")
    assert not changed.complete
    assert changed.receipt["worker_evidence"]["missing"] == [["alternate", "return"]]
    assert changed.receipt["worker_evidence"]["next_observation"] == {
        "state": "alternate", "action": "return", "kind": "observe",
        "path": [{"before": "loading", "action": "advance", "after": "alternate"}],
    }
    assert "world" not in changed.receipt["worker_evidence"]


def test_new_trace_rechecks_a_retained_policy_only_against_its_current_scope(monkeypatch):
    from core.cognition import finite_trace_model as traces

    source = {
        "start": "intake", "coverage": "reachable",
        "states": {
            "intake": {"observation": "ready", "legal_actions": ["sort"]},
            "done": {"observation": "finished", "terminal": 1, "legal_actions": []},
            "other": {"observation": "empty", "terminal": -1, "legal_actions": []},
            "elsewhere": {"observation": "waiting", "legal_actions": ["recount"]},
        },
        "observations": [{"before": "intake", "action": "sort", "after": "done"}],
    }
    first = traces.learn_finite_trace(traces.FiniteTraceSpec.model_validate(source))
    saved = first["abstraction"]
    more = [*source["observations"], {"before": "elsewhere", "action": "recount", "after": "other"}]
    with monkeypatch.context() as patch:
        patch.setattr(traces, "abstract_finite_world", lambda _world: pytest.fail("unchanged model was solved again"))
        same = traces.learn_finite_trace(traces.FiniteTraceSpec.model_validate({
            **source, "observations": more, "prior_certificate": saved,
        }))
    assert same["reuse"] == "rechecked"
    assert same["trace_sha256"] != first["trace_sha256"]
    assert same["abstraction"] == saved

    changed = traces.learn_finite_trace(traces.FiniteTraceSpec.model_validate({
        **source, "observations": [{**more[0], "after": "other"}], "prior_certificate": saved,
    }))
    assert changed["reuse"] == "recomputed"
    assert changed["abstraction"]["outcomes"][changed["abstraction"]["start_class"]] == (-1, 1)

    conflict = traces.learn_finite_trace(traces.FiniteTraceSpec.model_validate({
        **source, "observations": [more[0], {**more[0], "after": "other"}], "prior_certificate": saved,
    }))
    assert conflict["status"] == "unresolved"
    assert "abstraction" not in conflict and "reuse" not in conflict


def test_closed_abstraction_describes_neutral_value_without_claiming_a_terminal_distance():
    from core.cognition.worked_apart import _finite_abstraction_result

    certificate = {"start_class": 0, "outcomes": [(0, -1)], "optimal_actions": [["wait"]],
                   "states": 1, "classes": 1}
    _, _, method, result = _finite_abstraction_result(certificate, "derive the checked policy", show_certificate=False)
    assert "optimal choices have value 0" in method
    assert "No terminal distance was established." in method
    assert 'An optimal first action is "wait".' in method
    assert result is certificate


@pytest.mark.asyncio
async def test_trace_policy_accounts_for_every_independently_enumerated_outcome():
    from core.cognition.finite_trace_model import FiniteTraceSpec, learn_finite_trace, winning_policy_diagram
    from core.cognition.native_problem import work_out_native_problem

    trace = {
        "start": "choice", "coverage": "reachable",
        "states": {
            "choice": {"observation": "ready", "legal_actions": ["reserve", "try"]},
            "minimum": {"observation": "held the minimum", "terminal": 0},
            "bonus": {"observation": "above minimum", "terminal": 1},
            "shortfall": {"observation": "below minimum", "terminal": -1},
        },
        "observations": [
            {"before": "choice", "action": key, "after": outcome}
            for key, outcome in (("reserve", "minimum"), ("try", "bonus"), ("try", "shortfall"))
        ],
        "outcome_inventories": [{"state": "choice", "action": "try", "successors": ["bonus", "shortfall"]}],
    }
    qualified = learn_finite_trace(FiniteTraceSpec.model_validate(trace))
    assert qualified["status"] == "proved"
    assert winning_policy_diagram(qualified) is None
    policy = qualified["abstraction"]
    assert policy["outcomes"][policy["start_class"]][0] == 0
    assert policy["optimal_actions"][policy["start_class"]] == ["reserve"]
    (branch,) = qualified["environment_choices"]
    assert qualified["world"]["states"][branch["resolver"]]["owner"] == "against"
    native = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite trace model", "inputs": trace,
    }), within_s=5.0)
    assert native is not None and native.complete
    assert native.receipt["worker_evidence"]["abstraction"]["receipt_sha256"] == policy["receipt_sha256"]

    trace["states"]["shortfall"]["terminal"] = 1
    proved = learn_finite_trace(FiniteTraceSpec.model_validate(trace))
    native = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite trace model",
        "inputs": {**trace, "show_policy": True},
    }), within_s=5.0)
    assert native is not None and native.complete
    assert native.receipt["worker_evidence"]["receipt_sha256"] == proved["receipt_sha256"]
    assert "```aura-policy\nflowchart TD" in native.text
    assert "-->|try|" in native.text and "-->|reserve|" not in native.text
    assert "-->|outcome 1|" in native.text and "-->|outcome 2|" in native.text
    assert "bonus (goal)" in native.text and "shortfall (goal)" in native.text

    incomplete = learn_finite_trace(FiniteTraceSpec.model_validate({**trace, "observations": trace["observations"][:-1]}))
    assert incomplete["status"] == "unresolved"
    assert winning_policy_diagram(incomplete) is None
    assert incomplete["next_observation"]["kind"] == "observe_outcome"
    assert incomplete["next_observation"]["unobserved_successors"] == ["shortfall"]

    conflicted = learn_finite_trace(FiniteTraceSpec.model_validate({
        **trace, "outcome_inventories": [{"state": "choice", "action": "try", "successors": ["bonus"]}],
    }))
    assert conflicted["status"] == "unresolved"
    assert conflicted["next_observation"]["kind"] == "reconcile_outcomes"
    assert "world" not in conflicted


@pytest.mark.asyncio
async def test_trace_worker_can_learn_action_inventories_after_the_first_trial():
    from core.cognition.native_problem import work_out_native_problem

    trace = {
        "start": "intake",
        "states": {
            "intake": {"observation": "ready"},
            "sorted": {"observation": "done", "terminal": 1},
            "discarded": {"observation": "lost", "terminal": -1},
        },
        "observations": [{"before": "intake", "action": "sort", "after": "sorted"}],
    }

    async def solve(**additions):
        result = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite trace model",
            "inputs": {**trace, **additions},
        }), within_s=5)
        assert result is not None
        return result, result.receipt["worker_evidence"]

    result, receipt = await solve()
    assert not result.complete
    assert receipt["missing_action_inventories"] == ["intake"]
    assert receipt["next_observation"] == {"state": "intake", "kind": "observe_actions", "path": []}
    assert "world" not in receipt

    inventories = [{"state": "intake", "actions": ["sort", "discard"]}]
    result, receipt = await solve(action_inventories=inventories)
    assert not result.complete
    assert receipt["missing"] == [["intake", "discard"]]
    assert receipt["next_observation"]["action"] == "discard"

    result, receipt = await solve(action_inventories=[*inventories, {"state": "intake", "actions": ["discard"]}])
    assert not result.complete
    assert receipt["next_observation"]["kind"] == "reconcile_actions"
    assert receipt["conflicting_action_inventories"]["intake"]["tried_actions"] == ["sort"]

    result, receipt = await solve(action_inventories=inventories, observations=[
        *trace["observations"], {"before": "intake", "action": "discard", "after": "discarded"},
    ])
    assert result.complete
    assert 'An optimal first action is "sort".' in result.text
    assert receipt["world"]["states"]["intake"]["transitions"] == {"sort": "sorted", "discard": "discarded"}


@pytest.mark.asyncio
async def test_trace_worker_derives_legal_choices_from_a_bounded_action_interface():
    from core.cognition.native_problem import work_out_native_problem

    initial = {"before": "front", "action": "advance", "after": "upper"}
    finish = {"before": "upper", "action": "inspect", "after": "done"}
    denied = [{"state": "front", "action": "inspect"}, {"state": "upper", "action": "advance"}]
    trace = {
        "start": "front",
        "states": {
            "front": {"observation": "at entry"},
            "upper": {"observation": "near the marker"},
            "done": {"observation": "marker checked", "terminal": 1},
        },
        "observations": [initial],
        "action_candidates": ["advance", "inspect"],
        "unavailable_actions": denied[:1],
    }

    async def solve(**additions):
        result = await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite trace model",
            "inputs": {**trace, **additions},
        }), within_s=5)
        assert result is not None
        return result, result.receipt["worker_evidence"]

    result, receipt = await solve()
    assert not result.complete
    assert receipt["next_observation"] == {
        "state": "upper", "kind": "probe_action", "action": "advance", "path": [initial],
    }
    assert "Check whether 'advance' is available at 'upper'" in result.text

    result, receipt = await solve(unavailable_actions=denied, observations=[initial, finish])
    assert result.complete
    assert receipt["world"]["states"]["upper"]["transitions"] == {"inspect": "done"}
    certificate = receipt["abstraction"]
    assert certificate["outcomes"][certificate["start_class"]] == [1, 2]

    result, receipt = await solve(action_candidates=None, unavailable_actions=denied, observations=[initial, finish])
    assert not result.complete and receipt["next_observation"]["kind"] == "observe_actions"

    result, receipt = await solve(action_candidates=["inspect"])
    assert not result.complete
    assert receipt["conflicting_action_inventories"]["front"]["outside_candidate_set"] == ["advance"]

    result, receipt = await solve(unavailable_actions=[{"state": "front", "action": "advance"}])
    assert not result.complete
    assert receipt["conflicting_action_inventories"]["front"]["also_reported_unavailable"] == ["advance"]
    assert receipt["next_observation"]["kind"] == "reconcile_actions"


@pytest.mark.asyncio
async def test_native_acquisition_gathers_missing_reachable_trials_before_proving_policy():
    from core.cognition.finite_state_abstraction import recheck_finite_abstraction
    from core.cognition.native_problem import work_out_native_problem

    world = _model()
    world["states"]["unreachable"] = {"observation": "never seen", "transitions": {"wait": "unreachable"}}

    async def learn(transition_budget):
        request = {"schema": "aura.native_problem.v1", "backend": "finite trace acquisition", "inputs": {
            "world": world, "observation_budget": 5, "transition_budget": transition_budget,
        }}
        answer = await work_out_native_problem(json.dumps(request), within_s=8)
        assert answer is not None
        result = answer.receipt["worker_evidence"]
        assert result["receipt_sha256"] == canonical_request_hash(
            {name: value for name, value in result.items() if name != "receipt_sha256"},
        )
        assert result["observation_source"] == "supplied_simulator_snapshot"
        return answer, result

    stopped, partial = await learn(1)
    assert not stopped.complete and partial["termination"] == "transition_budget"
    assert partial["model"]["next_observation"]["action"] == "land"
    assert len(partial["trace"]["observations"]) == 1

    done, result = await learn(3)
    assert done.complete and result["transitions_requested"] == 3 and result["visits"] == 3
    model = result["model"]
    expected = FiniteObservationWorld.model_validate({
        "start": world["start"], "states": {key: world["states"][key] for key in ("north", "left", "success")},
    })
    assert recheck_finite_abstraction(expected, model["abstraction"])
    assert model["abstraction"]["optimal_actions"][model["abstraction"]["start_class"]] == ["advance"]
    assert set(model["world"]["states"]) == set(expected.states)


@pytest.mark.asyncio
async def test_native_acquisition_recovers_local_choices_without_observed_action_menus():
    from core.cognition.finite_state_abstraction import recheck_finite_abstraction
    from core.cognition.native_problem import work_out_native_problem

    full = _model()
    world = {**full, "states": {name: full["states"][name] for name in ("north", "left", "success")}}
    inputs = {"world": world, "reveal_action_inventories": False, "transition_budget": 3}

    async def learn():
        request = {"schema": "aura.native_problem.v1", "backend": "finite trace acquisition", "inputs": inputs}
        answer = await work_out_native_problem(json.dumps(request), within_s=8)
        assert answer is not None
        return answer.complete, answer.receipt["worker_evidence"]

    complete, stopped = await learn()
    assert not complete and stopped["termination"] == "transition_budget"
    assert stopped["model"]["next_observation"]["kind"] == "probe_action"
    assert stopped["trace"]["unavailable_actions"] == [{"state": "north", "action": "land"}]

    inputs["transition_budget"] = 6
    complete, result = await learn()
    assert complete and result["transitions_requested"] == 6
    assert result["trace"]["action_candidates"] == ["advance", "land"]
    assert result["trace"]["unavailable_actions"] == [
        {"state": "north", "action": "land"}, {"state": "left", "action": "advance"},
    ]
    assert all(reading["legal_actions"] is None for reading in result["trace"]["states"].values())
    expected = FiniteObservationWorld.model_validate(world)
    assert recheck_finite_abstraction(expected, result["model"]["abstraction"])


@pytest.mark.asyncio
async def test_native_acquisition_builds_classes_from_histories_of_indistinguishable_readings():
    from core.cognition.finite_state_abstraction import recheck_finite_abstraction
    from core.cognition.native_problem import work_out_native_problem

    world = {"start": "initial-private-id", "states": {
        "initial-private-id": {"observation": "cabinet", "transitions": {
            "amber": "opaque-1", "indigo": "opaque-2", "silver": "opaque-3",
        }},
        "opaque-1": {"observation": "locked", "transitions": {"turn dial": "lit"}},
        "opaque-2": {"observation": "locked", "transitions": {"turn dial": "dark"}},
        "opaque-3": {"observation": "locked", "transitions": {"turn dial": "lit"}},
        "lit": {"observation": "output", "terminal": 1},
        "dark": {"observation": "output", "terminal": -1},
    }}

    async def learn(depth):
        request = {"schema": "aura.native_problem.v1", "backend": "finite trace acquisition",
                   "inputs": {"world": world, "history_depth": depth}}
        answer = await work_out_native_problem(json.dumps(request), within_s=8)
        assert answer is not None
        return answer.complete, answer.receipt["worker_evidence"]

    complete, partial = await learn(1)
    assert not complete and partial["termination"] == "history_depth"
    assert partial["model"]["next_observation"]["action"] == "turn dial"
    assert "checked_policy_replay" not in partial

    complete, result = await learn(2)
    assert complete and result["state_representation"] == "public_action_history"
    checked = result["checked_policy_replay"]
    assert checked["status"] == "verified" and checked["reason"] == "goal_confirmed"
    assert checked["actions"] == ["amber", "turn dial"]
    assert [reading["observation"] for reading in checked["observations"]] == ["cabinet", "locked", "output"]
    assert checked["certificate_sha256"] == result["model"]["abstraction"]["receipt_sha256"]
    assert result["trace"]["action_candidates"] is None
    assert set(result["trace"]["states"]).isdisjoint(world["states"])
    certificate = result["model"]["abstraction"]
    classes = certificate["class_by_state"]
    by_path = {tuple(path): classes[identity] for identity, path in result["histories"].items()}
    assert by_path["amber",] == by_path["silver",] != by_path["indigo",]
    assert certificate["optimal_actions"][certificate["start_class"]] == ["amber", "silver"]
    assert recheck_finite_abstraction(FiniteObservationWorld.model_validate(result["model"]["world"]), certificate)


@pytest.mark.asyncio
async def test_acquisition_can_finish_a_goal_before_a_cyclic_world_is_exhausted():
    from core.cognition.native_problem import work_out_native_problem

    world = {"start": "initial", "states": {
        "initial": {"observation": "console", "transitions": {"check": "initial", "close circuit": "goal"}},
        "goal": {"observation": "operating", "terminal": 1},
    }}

    async def learn(*, transitions, stop):
        inputs = {"world": world, "history_depth": 3, "transition_budget": transitions, "stop_at_success": stop}
        result = await work_out_native_problem(
            json.dumps({"schema": "aura.native_problem.v1", "backend": "finite trace acquisition", "inputs": inputs}),
            within_s=8,
        )
        assert result is not None
        return result, result.receipt["worker_evidence"]

    limited, receipt = await learn(transitions=2, stop=True)
    assert not limited.complete and receipt["termination"] == "success_replay_budget"
    assert "replayed_success" not in receipt

    settled, receipt = await learn(transitions=3, stop=True)
    assert settled.complete and receipt["transitions_requested"] == 3
    assert receipt["replayed_success"] == {
        "actions": ["close circuit"], "terminal_observation": "operating", "reset_visits": 2,
    }
    assert receipt["model"]["status"] == "unresolved"

    uncontrolled, receipt = await learn(transitions=3, stop=False)
    assert not uncontrolled.complete and "replayed_success" not in receipt


@pytest.mark.asyncio
async def test_contradictory_public_goal_replay_withholds_the_first_pass_policy():
    from core.cognition.finite_trace_acquisition import acquire_public_history
    from core.cognition.finite_trace_model import StateObservation
    from core.cognition.native_problem import work_out_native_problem

    initial = StateObservation(observation="unsealed valve", legal_actions=["seal"])
    first = StateObservation(observation="flow stopped", terminal=1)
    second = StateObservation(observation="flow continued", terminal=-1)
    trials = iter((first, second))

    def read(steps):
        return (initial, next(trials)) if steps else (initial,)

    result = acquire_public_history(
        read, observation_budget=3, transition_budget=2, history_depth=1, stop_at_success=True,
    )
    assert result["status"] == "unresolved" and result["termination"] == "public_reading_changed"
    assert result["model"]["status"] == "unresolved" and "abstraction" not in result["model"]
    assert "world" not in result["model"] and "replayed_success" not in result
    assert result["stopped_read"]["earlier"] == first.model_dump(mode="json")
    assert result["stopped_read"]["later"] == second.model_dump(mode="json")
    assert len(result["trace"]["observations"]) == 1
    assert result["trace"]["contradictory_read"]["evidence"]["later"] == second.model_dump(mode="json")

    replay = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite trace model", "inputs": result["trace"],
    }), within_s=8)
    assert replay is not None and not replay.complete
    assert replay.receipt["worker_evidence"] == result["model"]
    assert "The observations disagree" in replay.text


def test_changed_goal_replay_retains_both_identified_routes_without_a_current_proof():
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import StateObservation, TransitionObservation

    initial = TraceVisit("tray", StateObservation(observation="tray open", legal_actions=["slide"]))
    trials = iter(("seated", "jammed"))

    def visit(steps):
        if not steps:
            return initial
        state = next(trials)
        reading = StateObservation(observation=state, terminal=1 if state == "seated" else -1)
        return TraceVisit(state, reading, (TransitionObservation(before="tray", action="slide", after=state),))

    result = acquire_finite_trace(
        "tray", visit, observation_budget=3, transition_budget=2, stop_at_success=True,
    )
    assert result["status"] == "unresolved" and result["termination"] == "success_did_not_repeat"
    assert result["model"]["status"] == "unresolved" and "abstraction" not in result["model"]
    assert "world" not in result["model"] and "replayed_success" not in result
    assert result["stopped_read"]["earlier"]["transitions"] == result["trace"]["observations"]
    assert result["stopped_read"]["later"]["transitions"] == [{"before": "tray", "action": "slide", "after": "jammed"}]
    assert result["stopped_read"]["later"]["reading"]["terminal"] == -1


def test_public_acquisition_can_follow_unverified_control_hints_without_closing_the_inventory():
    from core.cognition.finite_trace_acquisition import PublicTraceRead, acquire_public_history
    from core.cognition.finite_trace_model import StateObservation

    landing = StateObservation(observation="workstation")
    open_panel = StateObservation(observation="settings panel")
    exported = StateObservation(observation="artifact present", terminal=1)

    def read(steps):
        if not steps:
            return PublicTraceRead((landing,), ("advanced menu", "open settings"))
        if steps == ("advanced menu",):
            return PublicTraceRead((landing,), rejected_action="advanced menu")
        if steps == ("open settings",):
            return PublicTraceRead((landing, open_panel), ("export",))
        assert steps == ("open settings", "export")
        return PublicTraceRead((landing, open_panel, exported))

    result = acquire_public_history(read, observation_budget=8, transition_budget=8, history_depth=2, stop_at_success=True)
    assert result["status"] == "proved" and result["termination"] == "success_repeated"
    assert result["replayed_success"]["actions"] == ["open settings", "export"]
    assert result["model"]["status"] == "unresolved" and "abstraction" not in result["model"]
    assert result["trace"]["action_candidates"] is None
    assert [row["action"] for row in result["trace"]["unavailable_actions"]] == ["advanced menu"]

    full = acquire_public_history(read, observation_budget=8, transition_budget=8, history_depth=2)
    assert full["termination"] == "control_inventory_needed"
    assert full["next_observation"]["path"] == []
    assert len(full["trace"]["observations"]) == 2


@pytest.mark.asyncio
async def test_native_public_acquisition_distinguishes_a_route_from_complete_controls():
    from core.cognition.native_problem import work_out_native_problem

    request = {"schema": "aura.native_problem.v1", "backend": "finite trace acquisition",
               "inputs": {
                   "world": {"start": "bench", "states": {
                       "bench": {"observation": "tray", "transitions": {"slide": "latch"}},
                       "latch": {"observation": "fitting", "transitions": {"lock": "done"}},
                       "done": {"observation": "fitting locked", "terminal": 1},
                   }},
                   "history_depth": 2, "reveal_action_inventories": False, "stop_at_success": True,
               }}
    answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert answer is not None and answer.complete
    evidence = answer.receipt["worker_evidence"]
    assert evidence["replayed_success"]["actions"] == ["slide", "lock"]
    assert evidence["model"]["status"] == "unresolved"


@pytest.mark.asyncio
async def test_native_acquisition_recruits_independent_control_reads_at_an_observation_gap():
    from core.cognition.native_problem import work_out_native_problem

    request = {"schema": "aura.native_problem.v1", "backend": "finite trace acquisition",
               "inputs": {
                   "world": {"start": "bench", "states": {
                       "bench": {"observation": "tray", "transitions": {"slide": "latch"}},
                       "latch": {"observation": "fitting", "transitions": {"lock": "done"}},
                       "done": {"observation": "fitting locked", "terminal": 1},
                   }},
                   "history_depth": 2, "reveal_action_inventories": False, "stop_at_success": True,
                   "separate_control_reads": True, "transition_budget": 6,
               }}
    answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert answer is not None and answer.complete
    evidence = answer.receipt["worker_evidence"]
    assert evidence["replayed_success"]["actions"] == ["slide", "lock"]
    assert evidence["control_visits"] == 2 and evidence["transitions_requested"] == 6
    assert evidence["instrument_activity"] == {
        "resets": evidence["visits"], "control_reads": 2,
        "accepted_actions": 6, "rejected_actions": 0, "unconfirmed_actions": 0,
    }
    assert evidence["model"]["status"] == "unresolved" and "abstraction" not in evidence["model"]

    request["inputs"]["transition_budget"] = 5
    limited = await work_out_native_problem(json.dumps(request), within_s=8)
    assert limited is not None and not limited.complete
    assert limited.receipt["worker_evidence"]["termination"] == "success_replay_budget"



def test_public_acquisition_retains_the_readings_that_break_a_history_model():
    from core.cognition.finite_trace_acquisition import acquire_public_history
    from core.cognition.finite_trace_model import StateObservation

    initial = StateObservation(observation="waiting", legal_actions=["advance"])
    changed = StateObservation(observation="door bolted", legal_actions=["advance"])

    def read(steps):
        if not steps:
            return (initial,)
        return changed, StateObservation(observation="end", terminal=1)

    result = acquire_public_history(read, observation_budget=4, transition_budget=4, history_depth=3)
    assert result["status"] == "unresolved" and result["termination"] == "public_reading_changed"
    assert result["stopped_read"]["actions"] == ()
    assert result["stopped_read"]["earlier"]["observation"] == "waiting"
    assert result["stopped_read"]["later"]["observation"] == "door bolted"
    assert "abstraction" not in result["model"]


@pytest.mark.parametrize("later_controls", [None, ["seat fitting"], [], ["lift fitting"]])
def test_public_acquisition_combines_a_separate_inventory_with_ordinary_reads(later_controls):
    from core.cognition.finite_trace_acquisition import PublicTraceRead, acquire_public_history
    from core.cognition.finite_trace_model import StateObservation

    bench = StateObservation(observation="empty bench")
    fitted = StateObservation(observation="fitting seated", terminal=1)
    inventory = bench.model_copy(update={"legal_actions": ["seat fitting"]})

    def read(steps):
        if not steps:
            return (bench,)
        assert steps == ("seat fitting",)
        return bench.model_copy(update={"legal_actions": later_controls}), fitted

    def read_controls(steps):
        assert steps == ()
        return PublicTraceRead((inventory,))

    result = acquire_public_history(
        read, read_controls=read_controls, observation_budget=4, transition_budget=2, history_depth=1,
    )
    assert result["control_visits"] == 1
    if later_controls in (None, ["seat fitting"]):
        assert result["status"] == "proved"
        assert result["trace"]["states"][result["trace"]["start"]]["legal_actions"] == ["seat fitting"]
        proof = result["model"]["abstraction"]
        assert proof["optimal_actions"][proof["start_class"]] == ["seat fitting"]
    else:
        assert result["status"] == "unresolved" and result["termination"] == "public_reading_changed"
        assert result["stopped_read"]["earlier"]["legal_actions"] == ["seat fitting"]
        assert result["stopped_read"]["later"]["legal_actions"] == later_controls
        assert "abstraction" not in result["model"]


def test_a_complete_read_of_an_identified_states_controls_survives_a_visit_without_it():
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import StateObservation, TransitionObservation

    console = StateObservation(observation="menu open")

    def visit(steps):
        if not steps:
            return TraceVisit("menu", console)
        assert steps == ("refresh",)
        return TraceVisit("menu", console, (TransitionObservation(before="menu", action="refresh", after="menu"),))

    def discover_controls(steps):
        assert steps == ()
        return TraceVisit("menu", console.model_copy(update={"legal_actions": ["refresh"]}))

    result = acquire_finite_trace(
        "menu", visit, discover_controls=discover_controls, observation_budget=3, transition_budget=1,
    )
    assert result["status"] == "proved"
    assert result["trace"]["states"]["menu"]["legal_actions"] == ["refresh"]
    assert result["model"]["world"]["states"]["menu"]["transitions"] == {"refresh": "menu"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("alternatives", "selected"), [
    ({"dry cycle": 9500, "rinse cycle": 500, "hold cycle": 100}, "dry cycle"),
    ({"dry cycle": 5000, "rinse cycle": 5000}, None),
])
async def test_native_stochastic_choice_keeps_sample_support_distinct_from_a_proof(alternatives, selected):
    from core.cognition.native_problem import work_out_native_problem

    problem = {
        "schema": "aura.native_problem.v1", "backend": "stochastic choice acquisition",
        "inputs": {"success_per_10000": alternatives, "seed": 11, "trials_per_choice": 96, "confidence": 0.95},
    }
    answer = await work_out_native_problem(json.dumps(problem), within_s=8)
    assert answer is not None
    assert answer.receipt["status"] == ("supported" if selected else "unresolved")
    worker = answer.receipt["worker_evidence"]
    assert worker["status"] == answer.receipt["status"]
    evidence = worker["statistical_comparison"]
    assert evidence["selected"] == selected
    assert evidence["status"] == ("supported" if selected else "unresolved")
    assert answer.complete is (selected is not None)
    assert max(map(len, evidence["trials"].values())) <= 96
    if selected is not None:
        intervals = evidence["success_intervals"]
        assert intervals[selected][0] > max(upper for name, (_lower, upper) in intervals.items() if name != selected)
        assert "statistical support" in answer.text


def test_stochastic_acquisition_marks_a_missing_trial_without_counting_it_as_failure():
    from core.cognition.stochastic_choice_acquisition import acquire_stochastic_choice

    result = acquire_stochastic_choice(("open", "close"), lambda name: True if name == "close" else None,
                                       trials_per_choice=4, confidence=0.95)
    assert result["termination"] == "outcome_unavailable"
    assert result["selected"] is None and result["unobserved_choice"] == "open"
    assert result["trials"] == {"close": [True], "open": []}


def test_exploration_does_not_follow_a_changed_path_into_a_proved_policy():
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import StateObservation, TransitionObservation

    def visit(steps):
        if not steps:
            return TraceVisit("begin", StateObservation(observation="ready", legal_actions=["advance"]))
        if steps == ("advance",):
            return TraceVisit("loaded", StateObservation(observation="loaded", legal_actions=["finish"]), (
                TransitionObservation(before="begin", action="advance", after="loaded"),
            ))
        assert steps == ("advance", "finish")
        return TraceVisit("failed", StateObservation(observation="failed", terminal=-1), (
            TransitionObservation(before="begin", action="advance", after="changed"),
            TransitionObservation(before="changed", action="finish", after="failed"),
        ))

    result = acquire_finite_trace("begin", visit, observation_budget=4, transition_budget=4)
    assert result["status"] == "unresolved" and result["termination"] == "changed_observed_path"
    assert result["model"]["conflicts"] == [
        {"state": "begin", "action": "advance", "successors": ["changed", "loaded"]},
    ]


@pytest.mark.asyncio
async def test_outcome_classes_recover_local_actions_in_different_representations():
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld, abstract_finite_world, recheck_finite_outcomes,
    )
    from core.cognition.native_problem import work_out_native_problem

    rules = {"start": "cabinet", "states": {
        "cabinet": {"observation": "door closed", "transitions": {"unlatch": "challenge"}},
        "worksheet": {"observation": "formula unset", "transitions": {"write value": "review", "paste value": "review"}},
        "challenge": {"observation": "defender chooses", "owner": "against", "transitions": {"delay": "safe"}},
        "review": {"observation": "reviewer chooses", "owner": "against", "transitions": {"check": "safe"}},
        "counterexample": {"observation": "similar review", "owner": "against",
                           "transitions": {"check": "safe", "reject": "failure"}},
        "safe": {"observation": "objective reached", "terminal": 1},
        "failure": {"observation": "objective lost", "terminal": -1},
    }}
    world = FiniteObservationWorld.model_validate(rules)
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite state abstraction",
                          "inputs": {**rules, "outcome_only": True}})
    answer = await work_out_native_problem(request, within_s=8)
    assert answer is not None and answer.complete and '"unlatch"' in answer.text
    certificate = answer.receipt["worker_evidence"]
    partition = certificate["class_by_state"]
    assert partition["cabinet"] == partition["worksheet"]
    assert partition["review"] == partition["challenge"] != partition["counterexample"]
    assert certificate["classes"] < abstract_finite_world(world)["classes"]
    assert certificate["optimal_actions_by_state"]["worksheet"] == ["paste value", "write value"]
    assert recheck_finite_outcomes(world, certificate)

    changed = json.loads(json.dumps(rules))
    changed["states"]["review"]["transitions"]["reject"] = "failure"
    assert not recheck_finite_outcomes(FiniteObservationWorld.model_validate(changed), certificate)
    altered = {**certificate, "optimal_actions_by_state": {**certificate["optimal_actions_by_state"], "cabinet": ["write value"]}}
    assert not recheck_finite_outcomes(world, altered)


@pytest.mark.asyncio
async def test_product_game_proves_outcomes_at_exact_addresses_without_ranging_over_them():
    from core.cognition.native_problem import work_out_native_problem

    radix = 10**22
    width = radix**2
    inputs = {"world": {"start": "measure", "states": {
        "measure": {"observation": "instrument waiting", "transitions": {"apply": "review"}},
        "review": {"observation": "in trial", "owner": "against", "transitions": {"inspect": "done"}},
        "done": {"observation": "target verified", "terminal": 1},
    }}, "radices": {"x": radix, "y": radix}, "ordinal": 2 * width - 1,
        "shifts": {"measure": {"apply": {"x": 2, "y": -1}}}}

    async def run(given):
        return await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite product game", "inputs": given,
        }), within_s=8)

    original = await run(inputs)
    assert original is not None and original.complete
    result = original.receipt["worker_evidence"]
    assert result["represented_positions"] == str(3 * 10**44)
    assert result["examined_base_states"] == 3
    assert result["state"] == "measure" and result["coordinates"] == {"x": str(radix - 1), "y": str(radix - 1)}
    assert result["outcome"] == 1 and result["distance"] == 2 and result["optimal_actions"] == ["apply"]
    transition, = result["transitions"]
    addressed = {key: value for key, value in inputs.items() if key != "ordinal"}
    addressed["address"] = transition["address"]
    landed = await run(addressed)
    assert landed is not None and landed.complete
    reading = landed.receipt["worker_evidence"]
    assert reading["state"] == "review" and reading["coordinates"] == {"x": "1", "y": str(radix - 2)}
    assert reading["distance"] == 1

    addressed["shifts"] = {"measure": {"apply": {"x": 1, "y": -1}}}
    changed = await run(addressed)
    assert changed is not None and not changed.complete
    assert "different product game" in changed.text


def test_product_game_composes_repeatable_operations_and_rechecks_the_retained_strategy(monkeypatch):
    import core.cognition.finite_product_game as product

    radix = 10**44
    inputs = {"world": {"start": "a", "states": {
        "a": {"observation": "position one", "transitions": {"rotate": "b", "finish": "end"}},
        "b": {"observation": "position two", "transitions": {"shift": "a"}},
        "end": {"observation": "goal", "terminal": 1},
    }}, "radices": {"phase": radix}, "shifts": {
        "a": {"rotate": {"phase": 8}}, "b": {"shift": {"phase": -5}},
    }}
    solved = product.solve_finite_product(product.FiniteProductGame.model_validate(inputs))
    monkeypatch.setattr(product, "abstract_finite_outcomes", lambda _: pytest.fail("the retained proof was solved again"))

    repetitions = 10**40 + 7
    carried = product.FiniteProductGame.model_validate({
        **inputs, "base_certificate": solved["base_certificate"], "address": solved["address"],
        "program": {"steps": ["rotate", "shift"], "repeat": repetitions},
    })
    composed = product.solve_finite_product(carried)
    assert composed["base_certificate_rechecked"]
    assert composed["scope_sha256"] == solved["scope_sha256"]
    assert composed["program"]["available"] and composed["program"]["state"] == "a"
    assert composed["program"]["translation"] == {"phase": str((3 * repetitions) % radix)}
    assert composed["program"]["address"]["numerator"] == str(3 * repetitions)
    invalid = carried.model_copy(update={"program": carried.program.model_copy(update={"steps": ["finish", "rotate"]})})
    assert product.solve_finite_product(invalid)["program"]["available"] is False
    altered_proof = {**solved["base_certificate"], "states": 4}
    with pytest.raises(ValueError, match="retained outcome certificate"):
        product.solve_finite_product(carried.model_copy(update={"base_certificate": altered_proof}))


def test_product_game_composes_transfers_between_axes_and_checks_their_moduli():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    inputs = {"world": {"start": "a", "states": {
        "a": {"observation": "orientation", "transitions": {"quarter turn": "a", "finish": "end"}},
        "end": {"observation": "goal", "terminal": 1},
    }}, "radices": {"x": 7, "y": 7}, "ordinal": 17,
        "permutations": {"a": {"quarter turn": {"x": "y", "y": "x"}}},
        "signs": {"a": {"quarter turn": {"y": -1}}},
        "program": {"steps": ["quarter turn"], "repeat": 10**45 + 3}}
    result = solve_finite_product(FiniteProductGame.model_validate(inputs))
    assert result["optimal_actions"] == ["finish"]
    assert result["program"]["permutation"] == {"x": "y", "y": "x"}
    assert result["program"]["signs"] == {"x": -1, "y": 1}
    assert result["program"]["address"]["numerator"] == str(4 * 7 + 2)
    with pytest.raises(ValueError, match="axis modulus"):
        solve_finite_product(FiniteProductGame.model_validate({**inputs, "radices": {"x": 7, "y": 9}}))


def test_product_residues_preserve_coordinate_dependent_choices_and_compositions():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    size = 10**44
    spec = {
        "world": {"start": "calibrate", "states": {
            "calibrate": {"observation": "calibration", "transitions": {
                "release": "done", "toggle": "calibrate", "turn": "calibrate",
            }},
            "done": {"observation": "finished", "terminal": 1},
        }},
        "radices": {"x": size, "y": size}, "guard_moduli": {"x": 2, "y": 2},
        "guards": {"calibrate": {"release": {"x": [0]}, "turn": {"x": [1]}}},
        "shifts": {"calibrate": {"toggle": {"x": 1}}},
        "permutations": {"calibrate": {"turn": {"x": "y", "y": "x"}}},
    }

    def solve(**changes):
        return solve_finite_product(FiniteProductGame.model_validate({**spec, **changes}))

    for x in (0, 1, size - 1):
        for y in (0, 1, size - 1):
            initial = solve(ordinal=x * size + y)
            assert initial["represented_positions"] == str(2 * size**2)
            assert initial["examined_base_states"] == 5
            available = {move["action"]: move["address"] for move in initial["transitions"]}
            assert set(available) == ({"toggle", "turn"} if x % 2 else {"toggle", "release"})
            assert initial["distance"] == (2 if x % 2 else 1)
            if x % 2:
                following = solve(address=available["turn"], base_certificate=initial["base_certificate"])
                assert following["base_certificate_rechecked"]
                assert following["coordinates"] == {"x": str(y), "y": str(x)}
            changed = solve(ordinal=x * size + y, program={"steps": ["toggle", "release"]})
            assert changed["program"]["available"] == bool(x % 2)

    result = solve(program={"steps": ["toggle"], "repeat": 10**43 + 1})
    assert result["program"]["address"]["numerator"] == str((10**43 + 1) * size)
    assert solve(guard_moduli={"x": 2})["projection_moduli"] == {"x": 2, "y": 2}
    extended = solve(guard_moduli={"x": 2, "y": 5}, ordinal=8 * size,
                     guards={"calibrate": {"release": {"x": [0]}, "turn": {"x": [1], "y": [0]}}})
    assert extended["projection_moduli"] == {"x": 10, "y": 10}
    assert extended["examined_base_states"] == 101
    assert extended["optimal_actions"] == ["release"]
    with pytest.raises(ValueError, match="divide"):
        solve(guard_moduli={"x": 3, "y": 2})


def test_product_guard_projection_matches_a_fully_expanded_game():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    size = 6
    states = {}
    for x in range(size):
        for y in range(size):
            moves = {"step": f"a:{y} {(1 - x) % size}"}
            if x % 2 == 1 and y % 3 == 2:
                moves["exit"] = f"z:{x} {y}"
            states[f"a:{x} {y}"] = {"observation": "in play", "transitions": moves}
            states[f"z:{x} {y}"] = {"observation": "finish", "terminal": 1}
    brute_force = abstract_finite_outcomes(FiniteObservationWorld.model_validate({"states": states, "start": "a:0 0"}))
    spec = FiniteProductGame.model_validate({
        "world": {"start": "a", "states": {
            "a": {"observation": "in play", "transitions": {"step": "a", "exit": "z"}},
            "z": {"observation": "finish", "terminal": 1},
        }},
        "radices": {"x": size, "y": size},
        "guard_moduli": {"x": 2, "y": 3},
        "guards": {"a": {"exit": {"x": [1], "y": [2]}}},
        "permutations": {"a": {"step": {"x": "y", "y": "x"}}},
        "signs": {"a": {"step": {"y": -1}}},
        "shifts": {"a": {"step": {"y": 1}}},
    })
    certificate = solve_finite_product(spec)["base_certificate"]
    for x in range(size):
        for y in range(size):
            current = f"a:{x} {y}"
            expected = brute_force["outcomes"][brute_force["class_by_state"][current]]
            actual = solve_finite_product(spec.model_copy(update={"ordinal": x * size + y,
                                                                   "base_certificate": certificate}))
            assert [actual["outcome"], actual["distance"]] == expected
            assert actual["optimal_actions"] == brute_force["optimal_actions_by_state"][current]


def test_product_keeps_only_the_residues_that_can_affect_future_choices():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    spec = FiniteProductGame.model_validate({
        "world": {"start": "left", "states": {
            "left": {"observation": "one phase", "transitions": {"try": "done"}},
            "right": {"observation": "another phase", "transitions": {"try": "done"}},
            "done": {"observation": "finished", "terminal": 1},
        }},
        "radices": {"x": 2**100, "y": 2**100},
        "guard_moduli": {"x": 32, "y": 32},
        "guards": {"left": {"try": {"x": [0]}}, "right": {"try": {"y": [0]}}},
    })
    result = solve_finite_product(spec)
    assert result["examined_base_states"] == 65
    assert result["projection_moduli"] == {"x": 32, "y": 1}
    assert result["represented_positions"] == str(3 * 2**200)
    assert result["optimal_actions"] == ["try"]


def test_product_uses_exact_affine_coupling_and_reduces_the_required_modulus():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    size = 2**100
    steps = 10**40 + 1
    raw = {
        "world": {"start": "a", "states": {
            "a": {"observation": "transport", "transitions": {"advance": "a", "finish": "z"}},
            "z": {"observation": "done", "terminal": 1},
        }},
        "radices": {"x": size, "y": size},
        "linear_terms": {"a": {"advance": {"y": {"x": 2, "y": 1}}}},
        "guard_moduli": {"y": 4},
        "guards": {"a": {"finish": {"y": [0]}}},
        "ordinal": 7 * size + 2,
        "program": {"steps": ["advance"], "repeat": steps},
    }
    spec = FiniteProductGame.model_validate(raw)
    result = solve_finite_product(spec)
    assert result["projection_moduli"] == {"x": 2, "y": 4}
    assert result["examined_base_states"] == 9
    assert result["optimal_actions"] == ["advance"] and result["distance"] == 2
    assert result["outcome_counts"] == {"-1": "0", "0": str(5 * size**2 // 8), "1": str(11 * size**2 // 8)}
    assert result["program"]["linear_terms"] == {"x": {"x": "1"}, "y": {"x": str(2 * steps % size), "y": "1"}}
    assert result["program"]["address"]["numerator"] == str(7 * size + (14 * steps + 2) % size)
    with pytest.raises(ValueError, match="source axis period"):
        solve_finite_product(FiniteProductGame.model_validate({**raw, "radices": {"x": size // 4, "y": size}}))


def test_product_solves_a_relative_alignment_without_expanding_both_axes():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    size = 2**150
    spec = FiniteProductGame.model_validate({
        "world": {"start": "approach", "states": {
            "approach": {"observation": "outside", "transitions": {"enter": "ready"}},
            "ready": {"observation": "inside", "transitions": {"shift": "ready", "swap": "ready", "check": "done"}},
            "done": {"observation": "aligned", "terminal": 1},
        }},
        "radices": {"x": size, "y": size},
        "linear_terms": {"approach": {"enter": {"x": {"x": 1, "y": 1}}}},
        "shifts": {"ready": {"shift": {"x": 2}}},
        "permutations": {"ready": {"swap": {"x": "y", "y": "x"}}},
        "linear_guards": {"ready": {"check": [
            {"terms": {"x": 1, "y": -1}, "modulus": 64, "residues": [0]},
            {"terms": {"x": 1, "y": -1}, "modulus": 2, "residues": [0]},
        ]}},
        "ordinal": 7 * size + 21,
        "program": {"steps": ["enter"], "repeat": 1},
    })
    result = solve_finite_product(spec)
    assert result["examined_base_states"] == 129
    assert result["projection_classes_per_base_state"] == {"approach": 64, "ready": 64, "done": 1}
    assert result["represented_positions"] == str(3 * size**2)
    assert result["outcome_counts"] == {"-1": "0", "0": str(size**2), "1": str(2 * size**2)}
    assert result["outcome"] == 0
    assert result["program"]["address"]["numerator"] == str(2 * size**2 + 28 * size + 21)
    defended = solve_finite_product(spec.model_copy(update={"defend": "hers"}))
    assert defended["scope_sha256"] == result["scope_sha256"]
    assert defended["defense"]["certificate"]["status"] == "proved"
    assert int(defended["defense"]["represented_positions"]) >= size**2 // 64
    assert not solve_finite_product(spec.model_copy(update={
        "ordinal": 2 * size**2 + 28 * size + 21,
        "base_certificate": result["base_certificate"],
        "program": None,
    }))["outcome"]
    with pytest.raises(ValueError, match="preserve each source axis period"):
        solve_finite_product(spec.model_copy(update={"radices": {"x": 16, "y": 16}, "ordinal": 0}))


def test_correlated_congruences_match_all_positions_in_the_expanded_game():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    size = 6
    spec = FiniteProductGame.model_validate({
        "world": {"start": "a", "states": {
            "a": {"observation": "queued", "transitions": {"advance": "a", "release": "z"}},
            "z": {"observation": "released", "terminal": 1},
        }},
        "radices": {"x": size, "y": size},
        "shifts": {"a": {"advance": {"x": 1, "y": 2}}},
        "guard_moduli": {"x": 2},
        "guards": {"a": {"release": {"x": [0]}}},
        "linear_guards": {"a": {"release": [
            {"terms": {"x": 1, "y": -1}, "modulus": 3, "residues": [0]},
        ]}},
    })
    result = solve_finite_product(spec)
    assert result["projection_classes_per_base_state"] == {"a": 6, "z": 1}
    for x in range(size):
        for y in range(size):
            waits = next(t for t in range(size) if (x + t) % 2 == 0 and (x - y - t) % 3 == 0)
            seen = solve_finite_product(spec.model_copy(update={
                "ordinal": x * size + y, "base_certificate": result["base_certificate"],
            }))
            assert seen["distance"] == 1 + waits
            assert seen["optimal_actions"] == ["advance" if waits else "release"]


def test_collective_modular_observations_preserve_or_refute_across_a_large_product():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    radix = 2**32
    names = [f"part_{i:02d}" for i in range(16)]
    first, second, *rest = names
    raw = {
        "world": {"start": "running", "states": {
            "running": {"observation": "running", "transitions": {"paired change": "running", "other pair": "running"}},
        }},
        "radices": dict.fromkeys(names, radix),
        "shifts": {"running": {"paired change": {first: 1, second: 1}, "other pair": {rest[-1]: 1, rest[-2]: 1}}},
        "observables": {
            "collective parity": {"terms": dict.fromkeys(names, 1), "modulus": 2},
            "local parity": {"terms": {first: 1}, "modulus": 2},
        },
    }
    result = solve_finite_product(FiniteProductGame.model_validate(raw))
    collective = result["collective_observations"]["collective parity"]
    assert result["examined_base_states"] == 4
    assert collective["conserved"] and collective["residue"] == 0
    assert collective["populations"] == dict.fromkeys(("0", "1"), str(radix**len(names) // 2))
    assert collective["checked_projected_edges"] == 8
    assert collective["changing_state_action_pairs"] == "0"
    assert collective["legal_state_action_pairs"] == str(2 * radix**len(names))
    local = result["collective_observations"]["local parity"]
    assert not local["conserved"] and local["counterexample"]["action"] == "paired change"
    assert local["changing_state_action_pairs"] == str(radix**len(names))
    raw["shifts"]["running"]["paired change"].pop(second)
    result = solve_finite_product(FiniteProductGame.model_validate(raw))
    witness = result["collective_observations"]["collective parity"]["counterexample"]
    point = {name: int(value) for name, value in witness["coordinates"].items()}
    assert sum(point.values()) % 2 == witness["before_residue"]
    point[first] = (point[first] + 1) % radix
    assert sum(point.values()) % 2 == witness["after_residue"] != witness["before_residue"]


@pytest.mark.asyncio
async def test_population_intervention_compares_both_rule_sets_on_the_same_coordinates():
    from core.cognition.finite_product_game import FiniteProductComparison, compare_finite_products
    from core.cognition.native_problem import work_out_native_problem

    size = 2**128
    case = {
        "world": {"start": "waiting", "states": {
            "waiting": {"observation": "waiting", "transitions": {"exit": "done", "hold": "waiting"}},
            "done": {"observation": "done", "terminal": 1},
        }},
        "radices": {"x": 4, "other": size},
        "guard_moduli": {"x": 4},
        "guards": {"waiting": {"exit": {"x": [0, 2]}}},
    }
    revised = {**case, "guards": {"waiting": {"exit": {"x": [0, 3]}}}}
    spec = FiniteProductComparison.model_validate({"before": case, "after": revised})
    result = compare_finite_products(spec)
    assert result["represented_positions"] == str(8 * size)
    assert result["changed_positions"] == str(2 * size)
    assert result["examined_classes"] == 5
    changed = {tuple(row["before"] + row["after"]): row for row in result["consequences"] if row["counterexample"]}
    assert changed[0, 1]["counterexample"] == {"state": "waiting", "coordinates": {"x": "3", "other": "0"}}
    assert changed[1, 0]["counterexample"] == {"state": "waiting", "coordinates": {"x": "2", "other": "0"}}
    assert all(row["count"] == str(size) for row in changed.values())
    response = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "finite product comparison",
                    "inputs": spec.model_dump(mode="json")}), within_s=5,
    )
    assert response is not None and response.complete and response.receipt["worker_evidence"] == result


@pytest.mark.asyncio
async def test_product_barrier_combines_laws_to_exclude_a_family_with_a_free_coordinate():
    from core.cognition.finite_product_game import FiniteProductBarrier, prove_finite_product_barrier
    from core.cognition.native_problem import work_out_native_problem

    extent = 2**128
    spec = FiniteProductBarrier.model_validate({
        "product": {"world": {"start": "run", "states": {"run": {"observation": "run", "transitions": {"change": "run"}}}},
                    "radices": dict.fromkeys(("first", "second", "third"), extent),
                    "shifts": {"run": {"change": {"first": 1, "second": 1, "third": 1}}}, "invariant_moduli": [2]},
        "origin": dict.fromkeys(("first", "second", "third"), 0), "target_fixed": {"second": 1, "third": 0},
    })
    proof = prove_finite_product_barrier(spec)
    assert proof["status"] == "proved" and proof["terms"] == {"second": 1, "third": 1}
    assert proof["target_count_per_base_state"] == str(extent)
    assert proof["target_residue"] == 1 and proof["origin_residue"] == 0
    assert prove_finite_product_barrier(spec.model_copy(update={"target_fixed": {"second": 1, "third": 1}}))["status"] == "unresolved"
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite product barrier", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == proof


@pytest.mark.asyncio
async def test_product_barrier_preserves_residue_relative_to_control_state():
    from core.cognition.finite_product_game import FiniteProductBarrier, prove_finite_product_barrier
    from core.cognition.native_problem import work_out_native_problem

    spec = FiniteProductBarrier.model_validate({
        "product": {
            "world": {"start": "loaded", "states": {
                "loaded": {"observation": "loaded", "transitions": {"unload": "empty"}},
                "empty": {"observation": "empty", "transitions": {"load": "loaded"}},
                "offline": {"observation": "offline"},
            }},
            "radices": {"depth": 2**128, "time": 2**128},
            "shifts": {"loaded": {"unload": {"depth": 1}}, "empty": {"load": {"depth": 1}}},
            "invariant_moduli": [2],
        },
        "origin": {"depth": 0, "time": 0}, "target_fixed": {"depth": 0}, "target_state": "empty",
    })
    proof = prove_finite_product_barrier(spec)
    assert proof["status"] == "proved"
    assert proof["terms"] == {"depth": 1} and proof["state_potentials"] == {"loaded": 0, "empty": 1}
    assert proof["target_count_per_base_state"] == str(2**128)
    for change in ({"target_state": None}, {"target_state": "loaded"}, {"target_fixed": {"depth": 1}}):
        assert prove_finite_product_barrier(spec.model_copy(update=change))["status"] == "unresolved"
    assert prove_finite_product_barrier(spec.model_copy(update={"target_state": "offline"}))["method"] == "control reachability"

    # A cycle with an odd shift invalidates the phase-relative claim.
    alternate = spec.model_dump(mode="json")
    alternate["product"]["world"]["states"]["empty"]["transitions"]["reset"] = "loaded"
    assert prove_finite_product_barrier(FiniteProductBarrier.model_validate(alternate))["status"] == "unresolved"

    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite product barrier", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == proof



def test_product_discovers_a_collective_invariant_without_receiving_the_property():
    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    axes = [f"sensor_{i:02d}" for i in range(16)]
    adjacency = {f"step {i}": {axes[i]: 1, axes[i + 1]: 1} for i in range(len(axes) - 1)}
    spec = FiniteProductGame.model_validate({
        "world": {"start": "ready", "states": {"ready": {
            "observation": "ready", "transitions": dict.fromkeys(adjacency, "ready"),
        }}},
        "radices": dict.fromkeys(axes, 2**32), "shifts": {"ready": adjacency}, "invariant_moduli": [2, 3],
        "ordinal": 1,
    })
    exact = solve_finite_product(spec)
    assert exact["represented_positions"] == str(2**512) and exact["examined_base_states"] == 1
    assert exact["discovered_invariants"]["2"] == {
        "basis": [{"terms": dict.fromkeys(axes, 1), "residue": 1}],
        "represented_residue_classes": "2", "positions_per_residue_class": str(2**511),
        "checked_actions": 15, "distinct_transforms": 15,
    }
    assert exact["discovered_invariants"]["3"]["basis"] == []
    alternate = spec.model_copy(update={"invariant_moduli": []})
    assert solve_finite_product(alternate)["scope_sha256"] == exact["scope_sha256"]
    altered = solve_finite_product(spec.model_copy(update={"shifts": {"ready": {
        **adjacency, "step 0": {axes[0]: 1},
    }}}))["discovered_invariants"]["2"]["basis"]
    assert altered == [{"terms": dict.fromkeys(axes[1:], 1), "residue": 1}]
    expanded = spec.world.states["ready"].model_copy(update={"transitions": dict.fromkeys((*adjacency, "single"), "ready")})
    variant = spec.model_copy(update={"world": spec.world.model_copy(update={"states": {"ready": expanded}}),
                                      "shifts": {"ready": {**adjacency, "single": {axes[0]: 1}}}})
    assert solve_finite_product(variant)["discovered_invariants"]["2"]["basis"] == []


@pytest.mark.asyncio
async def test_counterexamples_refine_terminal_and_successor_classes_before_proving():
    from core.cognition.finite_state_abstraction import (
        FiniteOutcomeRefinement,
        recheck_finite_outcomes,
        refine_finite_outcomes,
    )

    spec = FiniteOutcomeRefinement.model_validate({
        "world": {"start": "entry", "states": {
            "entry": {"observation": "unknown", "transitions": {"take": "left", "leave": "right"}},
            "left": {"observation": "unknown", "transitions": {"next": "yes"}},
            "right": {"observation": "unknown", "transitions": {"next": "no"}},
            "yes": {"observation": "settled", "terminal": 1},
            "no": {"observation": "settled", "terminal": -1},
        }},
    })
    exact = refine_finite_outcomes(spec)
    assert exact["status"] == "proved" and exact["rounds"] >= 2
    assert {witness["difference"] for witness in exact["counterexamples"]} == {"terminal", "successors"}
    assert recheck_finite_outcomes(spec.world, exact["certificate"])
    assert exact["certificate"]["optimal_actions_by_state"]["entry"] == ["take"]
    short = refine_finite_outcomes(spec.model_copy(update={"max_rounds": 1}))
    assert short["status"] == "unresolved" and "certificate" not in short
    assert short["counterexamples"][-1]["difference"] == "successors"

    from core.cognition.native_problem import work_out_native_problem

    for candidate, complete in ((spec, True), (spec.model_copy(update={"max_rounds": 1}), False)):
        result = await work_out_native_problem(
            json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome refinement",
                        "inputs": candidate.model_dump(mode="json")}),
            within_s=5,
        )
        assert result is not None and result.complete is complete
        assert result.receipt["worker_evidence"] == (exact if complete else short)


@pytest.mark.asyncio
async def test_feature_ablation_proves_the_smallest_sufficient_projection():
    from core.cognition.finite_state_abstraction import (
        FiniteOutcomeRefinement,
        recheck_finite_outcomes,
        refine_finite_outcomes,
    )
    from core.cognition.native_problem import work_out_native_problem

    spec = FiniteOutcomeRefinement.model_validate({
        "world": {"start": "crossing", "states": {
            "crossing": {"observation": "street", "transitions": {"walk": "won"}},
            "platform": {"observation": "station", "transitions": {"board": "won"}},
            "blocked": {"observation": "street", "transitions": {"wait": "lost"}},
            "fork": {"observation": "street", "transitions": {"left": "won", "right": "lost"}},
            "stalled": {"observation": "street"},
            "won": {"observation": "arrived", "terminal": 1},
            "lost": {"observation": "missed", "terminal": -1},
        }},
        "features": {
            "crossing": {"direction": "east", "surface": "solid", "colour": "green"},
            "platform": {"direction": "east", "surface": "solid", "colour": "gray"},
            "blocked": {"direction": "east", "surface": "soft", "colour": "gray"},
            "fork": {"direction": "west", "surface": "solid", "colour": "gray"},
            "stalled": {"direction": "west", "surface": "soft", "colour": "green"},
            "won": {"direction": "", "surface": "", "colour": ""},
            "lost": {"direction": "", "surface": "", "colour": ""},
        },
    })
    proof = refine_finite_outcomes(spec)
    assert proof["status"] == "proved" and proof["kept_features"] == ["direction", "surface"]
    assert [row["kept_features"] for row in proof["counterexamples"]] == [
        [], ["colour"], ["direction"], ["surface"], ["colour", "direction"], ["colour", "surface"],
    ]
    certificate = proof["certificate"]
    assert recheck_finite_outcomes(spec.world, certificate)
    assert certificate["class_by_state"]["crossing"] == certificate["class_by_state"]["platform"]
    assert certificate["optimal_actions_by_state"]["crossing"] == ["walk"]
    assert certificate["optimal_actions_by_state"]["platform"] == ["board"]
    short = refine_finite_outcomes(spec.model_copy(update={"max_feature_trials": 2}))
    assert short["status"] == "unresolved" and short["next_subset"] == ["direction"]
    assert "certificate" not in short

    result = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome refinement",
                    "inputs": spec.model_dump(mode="json")}),
        within_s=5,
    )
    assert result is not None and result.complete and result.receipt["worker_evidence"] == proof


@pytest.mark.asyncio
async def test_consequence_ablation_merges_different_dynamics_only_for_the_requested_measure():
    from core.cognition.finite_state_abstraction import (
        FiniteOutcomeRefinement,
        recheck_finite_outcomes,
        refine_finite_outcomes,
    )
    from core.cognition.native_problem import work_out_native_problem

    spec = FiniteOutcomeRefinement.model_validate({
        "world": {"start": "short", "states": {
            "short": {"observation": "short road", "transitions": {"walk": "arrived"}},
            "long": {"observation": "long road", "transitions": {"drive": "short"}},
            "arrived": {"observation": "arrived", "terminal": 1},
            "closed": {"observation": "road closed", "transitions": {"wait": "closed"}},
        }},
        "features": {
            "short": {"destination_accessible": "yes", "remaining_segments": "one"},
            "long": {"destination_accessible": "yes", "remaining_segments": "two"},
            "arrived": {"destination_accessible": "yes", "remaining_segments": "zero"},
            "closed": {"destination_accessible": "no", "remaining_segments": "one"},
        },
        "preserve": "value",
    })
    exact = refine_finite_outcomes(spec)
    assert exact["status"] == "proved" and exact["kept_features"] == ["destination_accessible"]
    assert exact["readout"] == [
        {"features": ["no"], "consequence": [0]}, {"features": ["yes"], "consequence": [1]},
    ]
    certificate = exact["certificate"]
    assert recheck_finite_outcomes(spec.world, certificate)
    assert certificate["optimal_actions_by_state"]["long"] == ["drive"]
    assert certificate["optimal_actions_by_state"]["short"] == ["walk"]

    precise = spec.model_copy(update={"preserve": "value and distance"})
    proof = refine_finite_outcomes(precise)
    assert proof["kept_features"] == ["destination_accessible", "remaining_segments"]
    assert any(row["kept_features"] == ["destination_accessible"] and row["first_consequence"][0] == 1
               and row["second_consequence"][0] == 1 for row in proof["counterexamples"])
    result = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome refinement",
                    "inputs": precise.model_dump(mode="json")}),
        within_s=5,
    )
    assert result is not None and result.complete and result.receipt["worker_evidence"] == proof


@pytest.mark.asyncio
async def test_least_cost_readout_replays_witnesses_for_all_cheaper_subsets():
    from core.cognition.finite_state_abstraction import (
        FiniteConsequenceQuery,
        FiniteOutcomeRefinement,
        query_finite_consequence,
        recheck_finite_feature_cost,
        refine_finite_outcomes,
    )
    from core.cognition.native_problem import work_out_native_problem
    from core.runtime.chat_delivery_journal import canonical_request_hash

    rows = {f"{left}{right}": (left, right) for left in (0, 1) for right in (0, 1)}
    spec = FiniteOutcomeRefinement.model_validate({
        "world": {"start": "00", "states": {key: {"observation": key, "terminal": left ^ right}
                                            for key, (left, right) in rows.items()}},
        "features": {key: {"left": str(left), "right": str(right), "direct": str(left ^ right), "decoration": "red"}
                     for key, (left, right) in rows.items()},
        "feature_costs": {"left": 2, "right": 3, "direct": 10, "decoration": 1},
        "preserve": "value",
    })
    proof = refine_finite_outcomes(spec)
    assert proof["kept_features"] == ["left", "right"]
    assert proof["cost_lower_bound"] == proof["realized_cost"] == 5
    assert len(proof["counterexamples"]) == 2 and proof["subsets_excluded_by_retained_counterexample"] >= 1
    assert recheck_finite_feature_cost(spec, proof)

    forged = {key: value for key, value in proof.items() if key != "receipt_sha256"}
    forged["counterexamples"] = forged["counterexamples"][:1]
    assert not recheck_finite_feature_cost(spec, {**forged, "receipt_sha256": canonical_request_hash(forged)})

    limited = refine_finite_outcomes(spec.model_copy(update={"max_feature_trials": 1}))
    assert limited["status"] == "unresolved" and limited["cost_lower_bound"] <= 5
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite outcome refinement", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == proof

    probe = FiniteConsequenceQuery(source=spec, receipt=proof)
    unresolved = query_finite_consequence(probe)
    assert unresolved["possible_consequences"] == [[0], [1]]
    assert unresolved["next_observation"] == {"kind": "measure_feature", "feature": "left", "cost": 2}
    assert unresolved["remaining_worst_case_cost"] == 5
    observed = probe.model_copy(update={"observed": {"left": "0"}})
    assert query_finite_consequence(observed)["next_observation"]["feature"] == "right"
    assert query_finite_consequence(probe.model_copy(update={"observed": {"direct": "1"}}))["consequence"] == [1]
    limited = query_finite_consequence(probe.model_copy(update={"max_analysis_states": 1}))
    assert limited["status"] == "unresolved" and "next_observation" not in limited
    outside = query_finite_consequence(probe.model_copy(update={"observed": {"left": "unknown"}}))
    assert outside["compatible_states"] == 0 and outside["status"] == "unresolved"
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite consequence query", "inputs": probe.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and not answer.complete and answer.receipt["worker_evidence"] == unresolved


@pytest.mark.asyncio
async def test_consequence_transfer_distinguishes_changed_from_unseen_feature_combinations():
    from core.cognition.finite_state_abstraction import (
        FiniteConsequenceTransfer,
        FiniteOutcomeRefinement,
        refine_finite_outcomes,
        transfer_finite_consequences,
    )
    from core.cognition.native_problem import work_out_native_problem

    original = FiniteOutcomeRefinement.model_validate({
        "world": {"start": "a", "states": {
            "a": {"observation": "valve", "transitions": {"turn": "b"}},
            "b": {"observation": "chamber", "transitions": {"open": "c"}},
            "c": {"observation": "outlet", "terminal": 1},
            "d": {"observation": "overflow", "terminal": -1},
        }},
        "features": {state: {"flow path": flow} for state, flow in zip("abcd", ("yes", "yes", "yes", "no"), strict=True)},
        "preserve": "value",
    })
    base = original.world
    proof = refine_finite_outcomes(original)
    changed = base.states["b"].model_copy(update={"transitions": {"open": "d"}})
    spec = FiniteConsequenceTransfer(source=base, source_features=original.features, receipt=proof,
                                   target=base.model_copy(update={"states": {**base.states, "b": changed}}),
                                   target_features={**original.features, "b": {"flow path": "unseen"}})
    checked = transfer_finite_consequences(spec)
    assert checked["transfer"] == "changed"
    assert checked["states_by_result"] == {"preserved": 2, "changed": 1, "uncovered": 1}
    assert checked["witnesses"]["changed"] == {"state": "a", "features": ["yes"], "observed": [-1], "expected": [1]}
    assert checked["witnesses"]["uncovered"]["state"] == "b"
    assert checked["outcome_repair"]["reused_classes"] == 2
    same = transfer_finite_consequences(spec.model_copy(update={"target": base, "target_features": original.features}))
    assert same["transfer"] == "preserved"
    assert same["outcome_repair"]["resolved_classes"] == 0
    response = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "finite consequence transfer",
                    "inputs": spec.model_dump(mode="json")}),
        within_s=5,
    )
    assert response is not None and response.complete and response.receipt["worker_evidence"] == checked


def test_outcome_refinement_revisits_choices_that_reach_both_halves_of_a_split():
    from core.cognition.finite_state_abstraction import FiniteObservationWorld, abstract_finite_outcomes

    world = FiniteObservationWorld.model_validate({
        "start": "fork", "states": {
            "fork": {"observation": "junction", "transitions": {"left": "quick", "right": "loop"}},
            "direct": {"observation": "junction", "transitions": {"go": "quick", "also go": "quick"}},
            "quick": {"observation": "route", "transitions": {"finish": "done"}},
            "loop": {"observation": "route", "transitions": {"again": "loop"}},
            "done": {"observation": "arrived", "terminal": 1},
        },
    })
    proof = abstract_finite_outcomes(world)
    groups = proof["class_by_state"]
    assert groups["fork"] != groups["direct"]
    assert proof["outcomes"][groups["fork"]] == proof["outcomes"][groups["direct"]] == [1, 2]
    assert proof["optimal_actions_by_state"]["fork"] == ["left"]
    assert proof["optimal_actions_by_state"]["direct"] == ["also go", "go"]


@pytest.mark.asyncio
async def test_ranked_threshold_game_solves_large_adversarial_time_by_projection():
    from core.cognition.native_problem import work_out_native_problem
    from core.cognition.ranked_threshold_game import RankedThresholdGame, solve_ranked_threshold_game

    scale = 10**44
    spec = RankedThresholdGame(start={"added": scale, "consumed": 0, "irrelevant": scale},
                               coefficients={"added": 1, "consumed": -1},
                               hers={"consume one": {"consumed": 1}, "consume two": {"consumed": 2}},
                               against={"wait": {"irrelevant": 1}, "add one": {"added": 1}})
    answer = solve_ranked_threshold_game(spec)
    assert answer["distance"] == str(2 * scale - 3)
    assert answer["rank_decrease_per_round"] == "1"
    assert answer["optimal_actions"] == ["consume two"]
    assert answer["extremal_actions"]["against"] == ["add one"]

    slower = spec.model_copy(update={"against": {"add two": {"added": 2}}})
    assert solve_ranked_threshold_game(slower)["distance"] is None
    result = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "ranked threshold game",
                    "inputs": spec.model_dump(mode="json")}),
        within_s=5,
    )
    assert result is not None and result.complete and result.receipt["worker_evidence"] == answer


def test_ranked_threshold_policies_match_explicit_games_with_signed_shifts():
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld,
        FiniteStateObservation,
        abstract_finite_outcomes,
    )
    from core.cognition.ranked_threshold_game import RankedThresholdGame, solve_ranked_threshold_game

    rng = random.Random(551)
    for _ in range(100):
        shifts = {side: {str(index): rng.randint(-4, 4) for index in range(3)} for side in ("hers", "against")}
        first = rng.choice(("hers", "against"))
        initial = rng.randint(1, 12)
        spec = RankedThresholdGame(start={"x": initial}, coefficients={"x": 1}, first=first,
                                   hers={name: {"x": value} for name, value in shifts["hers"].items()},
                                   against={name: {"x": value} for name, value in shifts["against"].items()})
        # Optimal monotone play cannot exceed this boundary before winning.
        # Beyond it the reference gives the opposing side a draw.
        limit = initial + 8
        states = {"finished": FiniteStateObservation(observation="done", terminal=1),
                  "outside": FiniteStateObservation(observation="outside", terminal=0)}
        for side, other in (("hers", "against"), ("against", "hers")):
            for rank in range(1, limit + 1):
                states[f"{side} {rank}"] = FiniteStateObservation(observation="playing", owner=side, transitions={
                    name: "finished" if (target := rank + shift) <= 0 else "outside" if target > limit else f"{other} {target}"
                    for name, shift in shifts[side].items()
                })
        start = f"{first} {initial}"
        reference = abstract_finite_outcomes(FiniteObservationWorld(states=states, start=start))
        value, distance = reference["outcomes"][reference["start_class"]]
        exact = solve_ranked_threshold_game(spec)
        assert exact["game_value"] == value
        assert exact["distance"] == (str(distance) if value else None)
        assert exact["optimal_actions"] == reference["optimal_actions_by_state"][start]


@pytest.mark.asyncio
async def test_subgoal_discovery_separates_all_possible_paths_from_guaranteed_strategies():
    from core.cognition.finite_subgoal import FiniteSubgoal, prove_finite_subgoals
    from core.cognition.native_problem import work_out_native_problem

    spec = FiniteSubgoal.model_validate({
        "world": {"start": "entry", "states": {
            "entry": {"observation": "entry", "transitions": {"risk": "crossroads", "secure": "station"}},
            "crossroads": {"observation": "outside control", "owner": "against",
                           "transitions": {"allow": "transfer", "block": "closed"}},
            "station": {"observation": "station", "transitions": {"go": "transfer"}},
            "transfer": {"observation": "transfer", "transitions": {"arrive": "destination"}},
            "destination": {"observation": "destination", "terminal": 1},
            "closed": {"observation": "closed", "terminal": -1},
        }},
        "goals": ["destination"], "waypoints": ["station"],
    })
    exact = prove_finite_subgoals(spec)
    assert exact["mandatory_intermediate_states"] == ["transfer"]
    waypoint = exact["waypoint_check"]
    assert waypoint["necessary_to_guarantee_goal"] and not waypoint["all_successful_paths_visit"]
    assert [edge["action"] for edge in waypoint["bypass_path"]] == ["risk", "allow", "arrive"]
    assert waypoint["continuation_can_force_goal"] == {"station": True}
    all_paths = prove_finite_subgoals(spec.model_copy(update={"waypoints": ["transfer"]}))["waypoint_check"]
    assert all_paths["all_successful_paths_visit"] and all_paths["bypass_path"] is None
    result = await work_out_native_problem(
        json.dumps({"schema": "aura.native_problem.v1", "backend": "finite subgoals", "inputs": spec.model_dump(mode="json")}),
        within_s=5,
    )
    assert result is not None and result.complete and result.receipt["worker_evidence"] == exact


@pytest.mark.asyncio
async def test_native_strategic_progress_discovers_and_replays_a_joint_rank():
    from core.cognition.finite_progress import FiniteProgress, discover_finite_progress, recheck_finite_progress
    from core.cognition.native_problem import work_out_native_problem
    from core.runtime.chat_delivery_journal import canonical_request_hash

    spec = FiniteProgress.model_validate({
        "world": {"start": "start", "states": {
            "start": {"observation": "start", "transitions": {"take": "branch", "wait": "start"}},
            "branch": {"observation": "branch", "owner": "against", "transitions": {"short": "done", "long": "late"}},
            "late": {"observation": "late", "transitions": {"finish": "done"}},
            "done": {"observation": "done", "terminal": 1},
        }},
        "signals": {name: {"pending": x, "remaining travel": y}
                    for name, x, y in (("start", 2, 1), ("branch", 1, 1), ("late", 1, 0), ("done", 0, 0))},
        "max_coefficient": 1,
    })
    exact = discover_finite_progress(spec)
    assert exact["coefficients"] == {"pending": 1, "remaining travel": 1}
    assert exact["upper_bound"] == 3 and exact["policy"] == {"late": "finish", "start": "take"}
    assert recheck_finite_progress(spec, exact)
    mutated = {key: value for key, value in exact.items() if key != "receipt_sha256"}
    mutated["policy"] = {**mutated["policy"], "start": "wait"}
    forged = {**mutated, "receipt_sha256": canonical_request_hash(mutated)}
    assert not recheck_finite_progress(spec, forged)
    assert discover_finite_progress(spec.model_copy(update={"max_terms": 1}))["status"] == "unresolved"
    scaled = spec.model_copy(update={"max_coefficient": 4, "max_trials": 5})
    compact = discover_finite_progress(scaled)
    assert compact["coefficients"] == exact["coefficients"] and compact["trials"] == 5
    assert recheck_finite_progress(scaled, compact)
    reuse = spec.model_copy(update={"proposed_rank": exact["coefficients"]})
    transferred = discover_finite_progress(reuse)
    assert transferred["trials"] == 1 and recheck_finite_progress(reuse, transferred)
    branch = reuse.world.states["branch"]
    world = reuse.world.model_copy(update={"states": {**reuse.world.states, "branch": branch.model_copy(
        update={"transitions": {**branch.transitions, "stall": "branch"}},
    )}})
    assert discover_finite_progress(reuse.model_copy(update={"world": world}))["status"] == "unresolved"
    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite strategic progress",
                      "inputs": spec.model_dump(mode="json")})
    native = await work_out_native_problem(raw, within_s=5)
    assert native is not None and native.complete and native.receipt["worker_evidence"] == exact


@pytest.mark.asyncio
async def test_native_time_keeps_all_branches_and_respects_exact_vs_cumulative_horizons():
    from core.cognition.finite_time import FiniteTime, advance_finite_time, verify_first_arrivals
    from core.cognition.native_problem import work_out_native_problem

    spec = FiniteTime.model_validate({
        "world": {"start": "a", "states": {
            "a": {"observation": "first phase", "transitions": {"stay in cycle": "b", "finish": "done"}},
            "b": {"observation": "second phase", "owner": "against", "transitions": {"resume": "a"}},
            "done": {"observation": "finished", "terminal": 1},
        }},
        "steps": 10**44 + 1,
    })
    odd = advance_finite_time(spec)
    assert odd["destinations"] == ["b", "done"]
    assert odd["squared_relations"] < spec.steps.bit_length()
    even = spec.model_copy(update={"steps": spec.steps + 1})
    assert advance_finite_time(even)["destinations"] == ["a"]
    assert advance_finite_time(even.model_copy(update={"hold_terminal": True}))["destinations"] == ["a", "done"]
    within = spec.model_copy(update={"horizon": "within"})
    cumulative = advance_finite_time(within)
    assert cumulative["destinations"] == ["a", "b", "done"]
    assert cumulative["frontier_rounds"] == 2 and cumulative["squared_relations"] == 0
    assert cumulative["first_arrivals"] == {"a": 0, "b": 1, "done": 1}
    assert verify_first_arrivals(within, cumulative["first_arrivals"])
    assert not verify_first_arrivals(within, {"a": 0, "b": 1})
    assert not verify_first_arrivals(within, {"a": 0, "b": 1, "done": 2})
    assert not verify_first_arrivals(within, {"a": 0, "b": 0, "done": 1})
    assert not verify_first_arrivals(spec, cumulative["first_arrivals"])
    assert advance_finite_time(spec.model_copy(update={"max_work": 1}))["status"] == "unresolved"
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite time", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(request, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == odd
    request = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite time", "inputs": within.model_dump(mode="json")})
    answer = await work_out_native_problem(request, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == cumulative
    plot = json.loads(answer.text.split("```aura-plot\n", 1)[1].split("\n```", 1)[0])
    assert plot["basis"] == "computed" and plot["interactive"] is True
    assert plot["series"][0]["points"] == [[0, 1], [1, 3]]


def test_cumulative_horizon_visits_each_state_once_even_when_walks_multiply():
    from core.cognition.finite_time import FiniteTime, advance_finite_time, verify_first_arrivals

    size = 301
    states = {
        str(i): {"observation": "", "transitions": {
            "single": str((i + 1) % size), "double": str((i + 2) % size),
        }} for i in range(size)
    }
    states["end"] = {"observation": "", "terminal": 1}
    states["5"]["transitions"]["finish"] = "end"
    spec = FiniteTime.model_validate({
        "world": {"start": "0", "states": states}, "initial": ["0", "10"],
        "steps": 10**60, "horizon": "within", "max_work": 500,
    })
    result = advance_finite_time(spec)
    assert result["status"] == "proved" and set(result["destinations"]) == set(states)
    assert result["work"] == len(states) + result["frontier_rounds"]
    assert verify_first_arrivals(spec, result["first_arrivals"])
    assert result["first_arrivals"]["end"] == 4
    short = spec.model_copy(update={"steps": 2})
    partial = advance_finite_time(short)
    assert partial["destinations"] == sorted(str(index) for index in (*range(5), *range(10, 15)))
    assert verify_first_arrivals(short, partial["first_arrivals"])
    assert not verify_first_arrivals(short, {**partial["first_arrivals"], "end": 2})
    assert advance_finite_time(spec.model_copy(update={"max_work": result["work"] - 1}))["status"] == "unresolved"


def test_finite_time_composes_only_states_closed_under_successors_from_the_starts():
    from core.cognition.finite_time import FiniteTime, advance_finite_time

    states = {
        "low": {"observation": "low", "transitions": {"advance": "high"}},
        "high": {"observation": "high", "transitions": {"return": "low"}},
    }
    spec = {"world": {"start": "low", "states": states}, "steps": 10**44 + 1, "max_work": 12}
    reference = advance_finite_time(FiniteTime.model_validate(spec))
    assert reference["destinations"] == ["high"]

    states.update({
        f"other:{i}": {"observation": "", "transitions": {"advance": f"other:{(i + 1) % 500}", "join": "low"}}
        for i in range(500)
    })
    expanded = FiniteTime.model_validate(spec)
    result = advance_finite_time(expanded)
    assert result["status"] == "proved" and result["destinations"] == reference["destinations"]
    assert result["relation_states"] == 2 and result["work"] == reference["work"]
    chosen = expanded.model_copy(update={"initial": ["low", "other:0"], "steps": 1})
    result = advance_finite_time(chosen)
    assert result["destinations"] == ["high", "low", "other:1"]
    assert result["relation_states"] == len(states)


def test_outcome_repair_reuses_checked_values_when_a_move_keeps_its_successor_class():
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld,
        abstract_finite_outcomes,
        recheck_finite_outcomes,
        repair_finite_outcomes,
    )

    source = FiniteObservationWorld.model_validate({"start": "start", "states": {
        "start": {"observation": "starting", "transitions": {"act": "east"}},
        "east": {"observation": "east terminal", "terminal": 1},
        "west": {"observation": "west terminal", "terminal": 1},
    }})
    baseline = abstract_finite_outcomes(source)
    routed = source.states["start"].model_copy(update={"transitions": {"new act": "west"}})
    target = source.model_copy(update={"states": {**source.states, "start": routed}})
    kept = repair_finite_outcomes(source, baseline, target)
    assert kept["changed_states"] == ["start"] and kept["affected_states"] == []
    assert kept["resolved_classes"] == 0
    assert kept["certificate"]["optimal_actions_by_state"]["start"] == ["new act"]
    assert recheck_finite_outcomes(target, kept["certificate"])

    west = source.states["west"].model_copy(update={"terminal": -1})
    target = target.model_copy(update={"states": {**target.states, "west": west}})
    repaired = repair_finite_outcomes(source, baseline, target)
    assert repaired["affected_states"] == ["start", "west"]
    assert repaired["certificate"]["outcomes"][repaired["certificate"]["start_class"]] == [-1, 1]


@pytest.mark.asyncio
async def test_outcome_proofs_compose_across_regions_and_feed_the_next_solve(monkeypatch):
    from core.cognition import finite_state_abstraction as finite
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld, FiniteOutcomeSource, abstract_finite_outcomes, compose_finite_outcomes,
        recheck_finite_outcome_composition, recheck_finite_outcomes,
    )
    from core.cognition.native_problem import work_out_native_problem
    from core.runtime.chat_delivery_journal import canonical_request_hash

    def world(start, states):
        return FiniteObservationWorld.model_validate({"start": start, "states": states})

    north = world("north", {
        "north": {"observation": "north lock", "transitions": {"open": "safe"}},
        "safe": {"observation": "goal", "terminal": 1},
    })
    south = world("south", {
        "south": {"observation": "south lock", "owner": "against", "transitions": {"open": "safe"}},
        "safe": {"observation": "goal", "terminal": 1},
    })
    sources = [FiniteOutcomeSource(world=branch, receipt=abstract_finite_outcomes(branch)) for branch in (north, south)]
    joined = world("junction", {
        **north.model_dump()["states"], **south.model_dump()["states"],
        "junction": {"observation": "junction", "owner": "against",
                     "transitions": {"go north": "north", "go south": "south"}},
    })
    result = compose_finite_outcomes(sources, joined)
    proof = result["certificate"]
    assert (result["reused_classes"], result["resolved_classes"], result["reused_states"]) == (3, 1, 3)
    assert sorted(result["source_coverage"].values()) == [2, 2]
    assert sorted(result["exclusive_source_coverage"].values()) == [1, 1]
    assert compose_finite_outcomes([*sources, sources[0]], joined) == result
    inconsistent = sources[1].model_copy(update={"receipt": sources[0].receipt})
    with pytest.raises(ValueError, match="does not verify"):
        compose_finite_outcomes([*sources, inconsistent], joined)
    assert proof["outcomes"][proof["start_class"]] == [1, 2]
    assert recheck_finite_outcomes(joined, proof)
    inputs = {
        "outcome_only": True, "repair_changed": True, "target": joined.model_dump(mode="json"),
        "sources": [source.model_dump(mode="json") for source in sources],
    }

    async def native(**extra):
        return await work_out_native_problem(json.dumps({
            "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
            "inputs": {**inputs, **extra},
        }), within_s=5)

    reply = await native()
    assert reply is not None and reply.complete and reply.receipt["worker_evidence"] == result

    def no_solve(*_args):
        pytest.fail("Composition replay ran a new outcome search")

    with monkeypatch.context() as patch:
        patch.setattr(finite, "_settle_outcome_boundary", no_solve)
        assert recheck_finite_outcome_composition(sources, joined, result)
        assert recheck_finite_outcome_composition([*reversed(sources), sources[0]], joined, result)
        forged = {**result, "reused_classes": 4, "resolved_classes": 0}
        forged.pop("receipt_sha256")
        forged["receipt_sha256"] = canonical_request_hash(forged)
        assert not recheck_finite_outcome_composition(sources, joined, forged)
        assert not recheck_finite_outcome_composition([sources[0], sources[0]], joined, result)

    replayed = await native(composition_receipt=result)
    assert replayed is not None and replayed.complete and replayed.receipt["worker_evidence"] == result
    changed = await native(composition_receipt=forged)
    assert changed is not None and not changed.complete
    assert changed.receipt["worker_evidence"]["status"] == "unresolved"

    # A new reply on one branch invalidates that branch and its predecessors.
    # The third proof adds a separate closed region to the next solve.
    negative = world("failed", {"failed": {"observation": "failure", "terminal": -1}})
    extended = world("entry", {
        **joined.model_dump()["states"], **negative.model_dump()["states"],
        "south": {"observation": "south lock", "owner": "against", "transitions": {"jam": "failed", "open": "safe"}},
        "entry": {"observation": "entry", "transitions": {"proceed": "junction"}},
    })
    prior = FiniteOutcomeSource(world=joined, receipt=proof)
    failure = FiniteOutcomeSource(world=negative, receipt=abstract_finite_outcomes(negative))
    next_result = compose_finite_outcomes([prior, failure], extended)
    after = next_result["certificate"]
    baseline = abstract_finite_outcomes(extended)
    assert next_result["reused_states"] == 3
    assert after["outcomes"][after["start_class"]] == [-1, 3]
    assert recheck_finite_outcomes(extended, after)
    assert after["optimal_actions_by_state"] == baseline["optimal_actions_by_state"]
    with pytest.raises(ValueError, match="does not verify"):
        compose_finite_outcomes([prior, failure.model_copy(update={"receipt": proof})], extended)


@pytest.mark.asyncio
async def test_changed_world_only_resolves_the_transitive_dependency_region():
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld,
        abstract_finite_outcomes,
        recheck_finite_outcomes,
        repair_finite_outcomes,
    )
    from core.cognition.native_problem import work_out_native_problem

    world = {"start": "entry", "states": {
        "entry": {"observation": "entry", "transitions": {"take": "fork"}},
        "fork": {"observation": "fork", "transitions": {"first": "gate", "second": "long"}},
        "gate": {"observation": "gate", "transitions": {"wait": "gate"}},
        "long": {"observation": "open", "transitions": {"continue": "middle"}},
        "middle": {"observation": "open", "transitions": {"finish": "win"}},
        "win": {"observation": "done", "terminal": 1},
        "other": {"observation": "other", "terminal": -1},
    }}
    source = FiniteObservationWorld.model_validate(world)
    before = abstract_finite_outcomes(source)
    world["states"]["gate"]["transitions"] = {"exit": "win"}
    world["states"]["middle"]["transitions"] = {"renamed": "win"}
    world["states"]["long"]["transitions"] = {"continue": "middle", "same child": "middle"}
    target = FiniteObservationWorld.model_validate(world)
    result = repair_finite_outcomes(source, before, target)
    proof = result["certificate"]
    full = abstract_finite_outcomes(target)
    assert result["changed_states"] == ["gate"]
    assert result["affected_states"] == ["entry", "fork", "gate"]
    assert result["reused_classes"] == 4 and result["resolved_classes"] == 3
    assert recheck_finite_outcomes(target, proof)
    assert proof["optimal_actions_by_state"] == full["optimal_actions_by_state"]
    assert proof["optimal_actions_by_state"]["fork"] == ["first"]
    assert proof["optimal_actions_by_state"]["middle"] == ["renamed"]
    for name in target.states:
        assert proof["outcomes"][proof["class_by_state"][name]] == full["outcomes"][full["class_by_state"][name]]

    response = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite abstraction transfer",
        "inputs": {"outcome_only": True, "repair_changed": True, "source": source.model_dump(mode="json"),
                   "target": target.model_dump(mode="json"), "receipt": before},
    }), within_s=5)
    assert response is not None and response.complete and response.receipt["worker_evidence"] == result


def test_relative_obstruction_preserves_exact_legal_choices_under_joint_translations():
    from itertools import product

    from core.cognition.finite_product_game import FiniteProductGame, solve_finite_product

    spec = FiniteProductGame.model_validate({
        "world": {"start": "ready", "states": {
            "ready": {"observation": "route", "transitions": {"shift": "ready", "advance": "won", "wait": "draw"}},
            "draw": {"observation": "stop", "terminal": 0},
            "won": {"observation": "arrived", "terminal": 1},
        }},
        "radices": {"origin": 4, "target": 4, "blocker": 4},
        "shifts": {"ready": {"shift": {"origin": 1, "target": 1, "blocker": 1}}},
        "relation_guards": {"ready": {"advance": [{
            "observations": [{"terms": {"target": 1, "origin": -1}, "modulus": 4},
                             {"terms": {"blocker": 1, "origin": -1}, "modulus": 4}],
            "rows": [[2, 1], [3, 1], [3, 2]], "exclude": True,
        }]}},
    })
    exact = solve_finite_product(spec)
    assert exact["projection_classes_per_base_state"] == {"ready": 16, "draw": 1, "won": 1}
    for blocker, origin, target in product(range(4), repeat=3):
        ordinal = 4**3 + blocker * 16 + origin * 4 + target
        result = solve_finite_product(spec.model_copy(update={
            "ordinal": ordinal, "base_certificate": exact["base_certificate"],
        }))
        permitted = not 0 < (blocker - origin) % 4 < (target - origin) % 4
        assert result["outcome"] == int(permitted)
        assert ("advance" in {edge["action"] for edge in result["transitions"]}) is permitted

    length = 4 * 2**180
    wide = solve_finite_product(spec.model_copy(update={"radices": dict.fromkeys(spec.radices, length)}))
    assert wide["examined_base_states"] == 18
    assert int(wide["represented_positions"]) == 3 * length**3
    assert int(wide["outcome_counts"]["1"]) == length**3 * 29 // 16


@pytest.mark.asyncio
async def test_native_strategy_repair_retains_safe_preferences_and_checks_adversarial_failure():
    from core.cognition.finite_outcome_laws import FiniteStrategyRepair, repair_finite_strategy
    from core.cognition.native_problem import work_out_native_problem

    spec = FiniteStrategyRepair.model_validate({
        "world": {"start": "dispatch", "states": {
            "dispatch": {"observation": "dispatch", "transitions": {"fast": "review", "buffered": "reserve"}},
            "review": {"observation": "review", "owner": "against",
                       "transitions": {"ordinary": "reserve", "challenge": "missed"}},
            "reserve": {"observation": "reserve", "transitions": {"back": "dispatch", "hold": "reserve", "wait": "reserve"}},
            "missed": {"observation": "missed", "terminal": -1},
        }},
        "targets": ["missed"], "preferred": {"dispatch": "fast", "reserve": "hold"},
    })
    proof = repair_finite_strategy(spec)
    assert proof["guaranteed"] and proof["original"]["status"] == "refuted"
    assert [edge["action"] for edge in proof["counterexample"]] == ["fast", "challenge"]
    assert proof["policy"] == {"dispatch": "buffered", "reserve": "hold"}
    assert proof["changes"] == {"dispatch": {"before": "fast", "after": "buffered"}}
    assert proof["response_classes"] == {
        "dispatch": {"reserve": ["buffered"]},
        "reserve": {"dispatch": ["back"], "reserve": ["hold", "wait"]},
    }
    assert proof["coverage"]["action_count"] == 4 and proof["coverage"]["distinct_successors"] == 3

    start_review = spec.world.model_copy(update={"start": "review"})
    impossible = repair_finite_strategy(spec.model_copy(update={"world": start_review}))
    assert impossible["guaranteed"] is False and impossible["unrestricted"]["status"] == "refuted"

    invalid = spec.model_copy(update={"preferred": {"review": "ordinary"}})
    with pytest.raises(ValueError, match="defended side"):
        repair_finite_strategy(invalid)

    raw = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite strategy repair", "inputs": spec.model_dump(mode="json")})
    answer = await work_out_native_problem(raw, within_s=5)
    assert answer is not None and answer.complete and answer.receipt["worker_evidence"] == proof


@pytest.mark.asyncio
@pytest.mark.parametrize(("budget", "guard", "reason"), [
    (1, "normal", "transition_budget"),
    (20, "absent", "conditional_route_requires_guarded_visit"),
    (20, "normal", "verified"),
    (20, "overrun", "unguarded_conditional_visit"),
    (20, "unexpected", "conflicting_or_unreachable_observations"),
])
async def test_acquiring_branching_traces_checks_each_outcome_and_guards_replayed_routes(budget, guard, reason):
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import OutcomeInventoryObservation, StateObservation, TransitionObservation
    from core.cognition.native_problem import work_out_native_problem

    readings = {
        "ready": StateObservation(observation="connection open", legal_actions=["send"]),
        "delayed": StateObservation(observation="reply pending", legal_actions=["poll"]),
        "arrived": StateObservation(observation="reply arrived", terminal=1),
        "closed": StateObservation(observation="connection closed", terminal=-1),
        "offline": StateObservation(observation="transport offline", terminal=-1),
    }

    def edge(before, action, after):
        return TransitionObservation(before=before, action=action, after=after)

    samples = iter(("delayed", "offline" if guard == "unexpected" else "closed"))
    ordinary = []
    guarded = []

    def visit(steps):
        ordinary.append(steps)
        if not steps:
            return TraceVisit("ready", readings["ready"])
        assert steps == ("send",)
        successor = next(samples)
        return TraceVisit(successor, readings[successor], (edge("ready", "send", successor),))

    def visit_conditionally(probe):
        assert probe.path == (edge("ready", "send", "delayed"),)
        assert probe.action == "poll" and not probe.read_controls
        if not guarded:
            guarded.append(("send",))
            changed_branch = edge("ready", "send", "closed")
            if guard == "overrun":
                return TraceVisit("arrived", readings["arrived"], (changed_branch, edge("closed", "poll", "arrived")))
            return TraceVisit("closed", readings["closed"], (changed_branch,))
        guarded.append(("send", "poll"))
        return TraceVisit("arrived", readings["arrived"], (*probe.path, edge("delayed", "poll", "arrived")))

    result = acquire_finite_trace(
        "ready", visit, observation_budget=8, transition_budget=budget,
        outcome_inventories=[OutcomeInventoryObservation(
            state="ready", action="send", successors=["closed", "delayed"],
        )],
        visit_conditional=visit_conditionally if guard != "absent" else None,
    )
    assert result["termination"] == reason
    assert result["transitions_requested"] <= budget
    assert all(len(steps) <= 1 for steps in ordinary)
    if reason == "verified":
        assert guarded == [("send",), ("send", "poll")]
        assert result["transitions_requested"] == 6
        branch, = result["model"]["environment_choices"]
        assert branch["successors"] == ["closed", "delayed"]
        assert result["model"]["world"]["states"][branch["resolver"]]["owner"] == "against"
    else:
        assert result["model"]["status"] == "unresolved" and "world" not in result["model"]
        if reason == "transition_budget":
            assert result["next_observation"]["unobserved_successors"] == ["closed"]
        if guard in {"absent", "overrun"}:
            assert result["next_observation"]["conditional_route"]
            assert {row["after"] for row in result["trace"]["observations"]} == {"closed", "delayed"}
        if guard == "unexpected":
            assert result["model"]["conflicting_outcome_inventories"][0]["observed"] == ["delayed", "offline"]

    replay = await work_out_native_problem(json.dumps({
        "schema": "aura.native_problem.v1", "backend": "finite trace model", "inputs": result["trace"],
    }), within_s=8)
    assert replay is not None and replay.complete is (reason == "verified")
    assert replay.receipt["worker_evidence"] == json.loads(json.dumps(result["model"]))


@pytest.mark.asyncio
@pytest.mark.parametrize("reveal_actions", [True, False])
@pytest.mark.parametrize("require_inventories", [False, True])
async def test_the_native_acquisition_entry_reaches_declared_branches(reveal_actions, require_inventories):
    from core.cognition.native_problem import work_out_native_problem

    world = {
        "start": "entry",
        "states": {
            "entry": {"observation": "material admitted", "transitions": {"advance": "held"}},
            "held": {"observation": "material waiting", "transitions": {"release": "complete"}},
            "complete": {"observation": "material released", "terminal": 1, "transitions": {}},
            "rejected": {"observation": "material rejected", "terminal": -1, "transitions": {}},
        },
    }
    request = {
        "schema": "aura.native_problem.v1", "backend": "finite trace acquisition",
        "inputs": {
            "world": world, "reveal_action_inventories": reveal_actions,
            "require_outcome_inventories": require_inventories,
            "outcome_inventories": [{"state": "entry", "action": "advance", "successors": ["held", "rejected"]}],
            "observation_budget": 12, "transition_budget": 24,
        },
    }
    answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert answer is not None and answer.complete
    evidence = answer.receipt["worker_evidence"]
    assert evidence["status"] == "proved"
    assert evidence["observation_source"] == "supplied_simulator_snapshot"
    result, = evidence["model"]["environment_choices"]
    assert result["successors"] == ["held", "rejected"]
    assert evidence["model"]["world"]["states"]["held"]["transitions"] == {"release": "complete"}
    if require_inventories:
        assert evidence["outcome_inventory_visits"] >= 2
        assert evidence["model"]["missing_outcome_inventories"] == []
        assert {row["action"] for row in evidence["trace"]["outcome_inventories"]} == {"advance", "release"}
    request["inputs"]["transition_budget"] = 1
    open_answer = await work_out_native_problem(json.dumps(request), within_s=8)
    assert open_answer is not None and not open_answer.complete
    assert open_answer.receipt["worker_evidence"]["termination"] == "transition_budget"


@pytest.mark.parametrize("scope", ["absent", "different action", "matching"])
def test_acquisition_asks_a_separate_instrument_for_the_outcome_inventory(scope):
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import OutcomeInventoryObservation, StateObservation, TransitionObservation

    initial = StateObservation(observation="ready to inspect", legal_actions=["inspect"])
    visits = []

    def visit(actions):
        visits.append(actions)
        if not actions:
            return TraceVisit("ready", initial)
        assert actions == ("inspect",)
        return TraceVisit("arrived", StateObservation(observation="checked", terminal=1), (
            TransitionObservation(before="ready", action="inspect", after="arrived"),
        ))

    def read_inventory(path, action):
        assert path == () and action == "inspect"
        return TraceVisit("ready", initial, outcome_inventory=OutcomeInventoryObservation(
            state="ready", action="something else" if scope == "different action" else action,
            successors=["arrived"],
        ))

    result = acquire_finite_trace(
        "ready", visit, observation_budget=3, transition_budget=1, require_outcome_inventories=True,
        read_outcome_inventory=None if scope == "absent" else read_inventory,
    )
    if scope == "matching":
        assert result["status"] == "proved"
        assert result["outcome_inventory_visits"] == 1
        assert visits == [(), ("inspect",)]
    else:
        assert result["status"] == "unresolved"
        assert result["termination"] == ("outcome_inventory_needed" if scope == "absent" else "unbound_outcome_inventory")
        assert result["next_observation"]["kind"] == "observe_outcome_inventory"
        assert "abstraction" not in result["model"] and visits == [()]


def test_acquisition_uses_the_confirmed_route_when_a_branch_reaches_the_same_state():
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import OutcomeInventoryObservation, StateObservation, TransitionObservation

    readings = {
        "ready": StateObservation(observation="ready", legal_actions=["ask", "retry"]),
        "waiting": StateObservation(observation="waiting", legal_actions=["poll"]),
        "closed": StateObservation(observation="closed", terminal=-1),
        "done": StateObservation(observation="done", terminal=1),
    }
    asks = iter(("waiting", "closed"))
    routes = []

    def visit(route):
        routes.append(route)
        state = "ready"
        edges = []
        for action in route:
            successor = next(asks) if action == "ask" else {"retry": "waiting", "poll": "done"}[action]
            edges.append(TransitionObservation(before=state, action=action, after=successor))
            state = successor
        return TraceVisit(state, readings[state], tuple(edges))

    result = acquire_finite_trace(
        "ready", visit, observation_budget=5, transition_budget=5,
        outcome_inventories=[OutcomeInventoryObservation(state="ready", action="ask", successors=["closed", "waiting"])],
    )
    assert result["status"] == "proved"
    assert routes == [(), ("ask",), ("ask",), ("retry",), ("retry", "poll")]
    assert result["model"]["world"]["states"]["waiting"]["transitions"] == {"poll": "done"}


def test_acquisition_discovers_a_longer_stable_route_before_requiring_conditional_replay():
    from core.cognition.finite_trace_acquisition import TraceVisit, acquire_finite_trace
    from core.cognition.finite_trace_model import (
        OutcomeInventoryObservation,
        StateObservation,
        TransitionObservation,
    )

    readings = {
        "ready": StateObservation(observation="ready", legal_actions=["ask", "retry"]),
        "handoff": StateObservation(observation="handoff", legal_actions=["proceed"]),
        "waiting": StateObservation(observation="waiting", legal_actions=["poll"]),
        "closed": StateObservation(observation="closed", terminal=-1),
        "done": StateObservation(observation="done", terminal=1),
    }
    stable = {("ready", "retry"): "handoff", ("handoff", "proceed"): "waiting", ("waiting", "poll"): "done"}
    asks = iter(("waiting", "closed"))
    routes = []

    def visit(route):
        routes.append(route)
        state = "ready"
        edges = []
        for action in route:
            successor = next(asks) if action == "ask" else stable[state, action]
            edges.append(TransitionObservation(before=state, action=action, after=successor))
            state = successor
        return TraceVisit(state, readings[state], tuple(edges))

    result = acquire_finite_trace(
        "ready", visit, observation_budget=6, transition_budget=8,
        outcome_inventories=[OutcomeInventoryObservation(state="ready", action="ask", successors=["closed", "waiting"])],
    )
    assert result["status"] == "proved"
    assert routes == [(), ("ask",), ("ask",), ("retry",), ("retry", "proceed"), ("retry", "proceed", "poll")]
    assert result["model"]["world"]["states"]["waiting"]["transitions"] == {"poll": "done"}


@pytest.mark.parametrize("drift", ["reset", "intermediate", "none"])
def test_a_stepwise_history_instrument_withholds_actions_after_public_state_changes(drift):
    from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation, acquire_public_history
    from core.cognition.finite_trace_model import StateObservation

    def sample(label, actions=None, terminal=None):
        return PublicObservation(StateObservation(observation=label, legal_actions=actions, terminal=terminal))

    episode = 0
    calls = []

    def reset():
        nonlocal episode
        episode += 1
        return sample("unfamiliar warning" if drift == "reset" and episode > 1 else "main view", ["open"])

    def attempt(action):
        calls.append((episode, action))
        if action == "open":
            return True, sample("locked" if drift == "intermediate" and episode > 2 else "workspace", ["check"])
        assert action == "check"
        return True, sample("verified outcome", terminal=1)

    result = acquire_public_history(
        instrument=PublicHistoryInstrument(reset, attempt),
        observation_budget=6, transition_budget=6, history_depth=2,
    )
    assert result["instrument_activity"] == {
        "resets": episode, "control_reads": 0,
        "accepted_actions": len(calls), "rejected_actions": 0, "unconfirmed_actions": 0,
    }
    if drift == "none":
        assert result["status"] == "proved"
        assert calls == [(2, "open"), (3, "open"), (3, "check")]
        assert result["model"]["abstraction"]["outcomes"]
    else:
        assert result["status"] == "unresolved"
        assert result["termination"] == "public_reading_changed"
        assert result["model"]["contradictory_read"] == "public_reading_changed"
        assert result["stopped_read"]["actions"] == (() if drift == "reset" else ("open",))
        assert calls == ([] if drift == "reset" else [(2, "open"), (3, "open")])


def test_public_instrument_keeps_an_earlier_control_hint_at_the_state_that_showed_it():
    from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation, acquire_public_history
    from core.cognition.finite_trace_model import StateObservation

    episode = 0
    calls = []

    def reset():
        nonlocal episode
        episode += 1
        hints = ("inspect",) if episode == 1 else ("inspect", "finish")
        return PublicObservation(StateObservation(observation="workbench"), hints)

    def attempt(action):
        calls.append(action)
        if action == "inspect":
            return True, PublicObservation(StateObservation(observation="inspection showed no result", terminal=0))
        assert action == "finish"
        return True, PublicObservation(StateObservation(observation="verified finished work", terminal=1))

    result = acquire_public_history(
        instrument=PublicHistoryInstrument(reset, attempt), observation_budget=5,
        transition_budget=4, history_depth=2, stop_at_success=True,
    )

    assert result["termination"] == "success_repeated"
    assert calls == ["inspect", "finish", "finish"]
    assert result["replayed_success"]["actions"] == ["finish"]
    root = result["trace"]["start"]
    assert result["trace"]["action_hints"] == {root: ["finish", "inspect"]}
    assert result["model"]["status"] == "unresolved"


def test_public_instrument_accounts_for_rejected_and_unconfirmed_trials():
    from core.cognition.finite_trace_acquisition import PublicHistoryInstrument, PublicObservation, acquire_public_history
    from core.cognition.finite_trace_model import StateObservation

    initial = PublicObservation(StateObservation(observation="control panel"), ("a", "b"))
    calls = []

    def attempt(action):
        calls.append(action)
        return (False if action == "a" else None), initial

    result = acquire_public_history(
        instrument=PublicHistoryInstrument(lambda: initial, attempt),
        observation_budget=8, transition_budget=8, history_depth=2,
    )
    assert result["status"] == "unresolved" and result["termination"] == "unconfirmed_action_trial"
    assert calls == ["a", "b"]
    assert result["instrument_activity"] == {
        "resets": 3, "control_reads": 0,
        "accepted_actions": 0, "rejected_actions": 1, "unconfirmed_actions": 1,
    }
    assert result["transitions_requested"] == 2
    assert [row["action"] for row in result["trace"]["unavailable_actions"]] == ["a"]


def test_compound_proofs_find_renamed_regions_in_another_domain_and_check_changed_interactions():
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld, FiniteOutcomeSource, abstract_finite_outcomes, compose_finite_outcomes,
        recheck_finite_outcomes,
    )

    def world(start, states):
        return FiniteObservationWorld.model_validate({"start": start, "states": states})

    source_a = world("cold", {
        "cold": {"observation": "component not seated", "transitions": {"seat": "warm"}},
        "warm": {"observation": "verified assembly", "terminal": 1},
    })
    source_b = world("start", {
        "start": {"observation": "waiting for supplier", "owner": "against", "transitions": {"arrives": "given"}},
        "given": {"observation": "received", "terminal": 1},
    })
    sources = [FiniteOutcomeSource(world=one, receipt=abstract_finite_outcomes(one)) for one in (source_a, source_b)]
    target = world("entry", {
        "entry": {"observation": "choose an inspection", "transitions": {"route one": "left", "route two": "right"}},
        "left": {"observation": "pending calculation", "transitions": {"compute": "checked"}},
        "right": {"observation": "waiting for reading", "owner": "against", "transitions": {"observe": "checked"}},
        "checked": {"observation": "result verified", "terminal": 1},
    })
    composed = compose_finite_outcomes(sources, target)
    assert composed["reused_states"] == 3 and composed["resolved_classes"] == 1
    assert composed["certificate"]["outcomes"][composed["certificate"]["start_class"]] == [1, 2]
    assert recheck_finite_outcomes(target, composed["certificate"])

    different = world("entry", {
        **target.model_dump()["states"],
        "right": {"observation": "waiting for reading", "owner": "against",
                  "transitions": {"observe": "checked", "interference": "refused"}},
        "refused": {"observation": "invalid measurement", "terminal": -1},
    })
    repaired = compose_finite_outcomes(sources, different)
    assert repaired["reused_states"] == 2
    assert repaired["certificate"]["optimal_actions_by_state"]["entry"] == ["route one"]
    assert recheck_finite_outcomes(different, repaired["certificate"])


def test_compound_search_compares_verified_representatives_instead_of_all_source_states(monkeypatch):
    from core.cognition.finite_state_abstraction import (
        FiniteObservationWorld, FiniteOutcomeSource, abstract_finite_outcomes, compose_finite_outcomes,
    )

    sources = []
    for owner in ("hers", "against"):
        world = FiniteObservationWorld.model_validate({
            "start": "start-0",
            "states": {
                **{f"start-{i}": {"observation": f"start {i}", "owner": owner,
                                   "transitions": {"finish": f"end-{i}"}} for i in range(256)},
                **{f"end-{i}": {"observation": f"end {i}", "terminal": 1} for i in range(256)},
            },
        })
        sources.append(FiniteOutcomeSource(world=world, receipt=abstract_finite_outcomes(world)))
    target = FiniteObservationWorld.model_validate({
        "start": "decision",
        "states": {
            "decision": {"observation": "route", "transitions": {"select": "intermediate"}},
            "intermediate": {"observation": "wait", "owner": "against", "transitions": {"advance": "success"}},
            "success": {"observation": "checked", "terminal": 1},
        },
    })
    result = compose_finite_outcomes(sources, target)
    assert result["source_states_checked"] == 1024
    assert result["source_representatives_compared"] == 4
    assert result["reused_states"] == 2
    assert result["certificate"]["outcomes"][result["certificate"]["start_class"]] == [1, 2]

    from core.cognition import finite_state_abstraction

    original = finite_state_abstraction._outcome_partition
    compared = []

    def partition(states):
        compared.append(len(states))
        return original(states)

    monkeypatch.setattr(finite_state_abstraction, "_outcome_partition", partition)
    target_states = target.model_dump()["states"]
    del target_states["decision"]
    renamed_region = FiniteObservationWorld.model_validate({"start": "intermediate", "states": target_states})
    checked = transfer_finite_outcomes(sources[1].world, sources[1].receipt, renamed_region)
    assert compared == [4]
    assert recheck_finite_outcomes(renamed_region, checked)
    assert checked["optimal_actions_by_state"]["intermediate"] == ["advance"]


@pytest.mark.asyncio
async def test_statistical_preference_requires_replaying_samples_even_with_a_fresh_digest(monkeypatch):
    from core.agency.autonomous_task_engine import AutonomousTaskEngine
    from core.cognition import native_problem
    from core.cognition.stochastic_choice_acquisition import (
        StochasticChoiceWorld, explore_stochastic_snapshot, recheck_stochastic_snapshot,
    )
    from core.cognition.worked_apart import Worked
    from core.runtime.chat_delivery_journal import canonical_request_hash

    world = StochasticChoiceWorld(success_per_10000={"first": 10000, "second": 0}, seed=21)
    spec = {"schema": "aura.native_problem.v1", "backend": "stochastic choice acquisition",
            "inputs": world.model_dump(mode="json")}
    raw = json.dumps(spec)
    genuine = explore_stochastic_snapshot(world)
    assert recheck_stochastic_snapshot(world, genuine)
    answer = await native_problem.work_out_native_problem(raw, within_s=5)
    assert answer.complete
    assert AutonomousTaskEngine._checked_computation_receipt({"computation_receipt": answer.receipt}, raw)
    wrong_text = {**answer.receipt, "answer": "second"}
    wrong_text["receipt_sha256"] = canonical_request_hash({k: v for k, v in wrong_text.items() if k != "receipt_sha256"})
    assert not AutonomousTaskEngine._checked_computation_receipt({"computation_receipt": wrong_text}, raw)

    forged = json.loads(json.dumps(genuine))
    forged["trials"]["first"][0] = False
    forged["receipt_sha256"] = canonical_request_hash({k: v for k, v in forged.items() if k != "receipt_sha256"})
    assert not recheck_stochastic_snapshot(world, forged)

    retained = dict(answer.receipt)
    retained["worker_evidence"] = {"status": "supported", "statistical_comparison": forged}
    retained["receipt_sha256"] = canonical_request_hash({k: v for k, v in retained.items() if k != "receipt_sha256"})
    assert not AutonomousTaskEngine._checked_computation_receipt({"computation_receipt": retained}, raw)

    async def forged_worker(*args, **kwargs):
        return Worked("stochastic choice acquisition", "compare", "first", "asserted",
                      retained["worker_evidence"])

    monkeypatch.setattr(native_problem, "worked_apart", forged_worker)
    rejected = await native_problem.work_out_native_problem(raw, within_s=5)
    assert rejected is not None and not rejected.complete
    assert "unresolved" in rejected.text
    assert "worker_evidence" not in rejected.receipt
