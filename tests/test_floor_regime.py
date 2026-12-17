from dataclasses import replace

from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.floor_regime import (
    FloorTransitionModel, check_floor_regime, ranking_from_exit, synthesize_floor_policy, synthesize_floor_region,
    synthesize_floor_regime,
)
from core.cognition.the_floor_she_stands_on import BELOW, IF, MINUS, N, OVER, PLUS, SAME, V, run


def test_an_inductive_buffer_policy_is_proved_over_a_large_domain():
    quantity, action, consumption = V("quantity"), V("action"), V("consumption")
    state = ("quantity",)
    model = FloorTransitionModel(
        state, "action", ("consumption",),
        entry=OpenFloorProgram.from_expression(SAME(quantity, N(0)), state),
        exit=OpenFloorProgram.from_expression(IF(BELOW(quantity, N(100)), N(0), N(1)), state),
        bad=OpenFloorProgram.from_expression(BELOW(quantity, N(0)), state),
        legal=OpenFloorProgram.from_expression(BELOW(action, N(2)), (*state, "action")),
        successor=(
            OpenFloorProgram.from_expression(MINUS(PLUS(quantity, action), consumption), (*state, "action", "consumption")),
        ),
    )
    invariant = OpenFloorProgram.from_expression(IF(BELOW(quantity, N(0)), N(0), N(1)), state)
    witness = OpenFloorProgram.from_expression(SAME(quantity, N(0)), state)
    domain = {"quantity": range(-2, 10**30), "consumption": range(2)}
    reading = check_floor_regime(model, invariant, witness, domain, fuel=3000, max_cells=24)
    assert [(check.name, check.status) for check in reading.obligations] == [
        ("entry_exists", "proved"), ("initiation", "proved"), ("exclusion", "proved"),
        ("legal_witness", "proved"), ("preservation", "proved"),
    ]
    assert reading.status == "proved"
    assert reading.excludes_a_state is True

    broken = check_floor_regime(model, invariant, OpenFloorProgram.from_expression(N(0), state), domain)
    assert broken.status == "refuted"
    [preservation] = [check for check in broken.obligations if check.status == "refuted"]
    [counterexample] = [cell for cell in preservation.partition.classes if cell.outcome == 0]
    assert 0 in dict(counterexample.domain)["quantity"]
    assert 1 in dict(counterexample.domain)["consumption"]

    # The extra unit is admissible only when empty, so neither constant policy
    # can hold throughout the regime. A losing disturbance cannot be read by
    # the policy when it chooses an action.
    restricted = replace(model, legal=OpenFloorProgram.from_expression(
        IF(SAME(quantity, N(0)), BELOW(action, N(2)), SAME(action, N(0))), (*state, "action"),
    ))
    # The fixed invariant's proofs can serve all candidate witnesses.
    repaired = synthesize_floor_policy(restricted, invariant, domain, (0, 1), fuel=3000, max_candidates=8)
    assert repaired.proof is not None and repaired.proof.status == "proved"
    assert repaired.attempts > 2 and repaired.steps <= 3000
    policy = repaired.proof.witness
    assert policy.scope == state
    assert run(policy.code, (0,)) == 1
    assert all(run(policy.code, (value,)) == 0 for value in (1, 10, 99))

    limited = synthesize_floor_policy(restricted, invariant, domain, (0, 1), max_candidates=2)
    assert limited.proof is None and limited.attempts == 2


def test_ranked_regime_guarantees_exit_under_state_dependent_dynamics():
    bound = 10**44
    quantity, action, noise = V("quantity"), V("action"), V("noise")
    state = ("quantity",)
    state_action = (*state, "action")
    model = FloorTransitionModel(
        state, "action", ("noise",),
        entry=OpenFloorProgram.from_expression(SAME(quantity, N(bound)), state),
        exit=OpenFloorProgram.from_expression(BELOW(quantity, N(1)), state),
        bad=OpenFloorProgram.from_expression(BELOW(quantity, N(-1)), state),
        legal=OpenFloorProgram.from_expression(BELOW(action, N(2)), state_action),
        successor=(OpenFloorProgram.from_expression(IF(
            BELOW(quantity, N(bound // 2)), MINUS(PLUS(quantity, noise), PLUS(action, N(1))), MINUS(quantity, N(2)),
        ), (*state_action, "noise")),),
        ranking=OpenFloorProgram.from_expression(quantity, state),
    )
    invariant = OpenFloorProgram.from_expression(N(1), state)
    domain = {"quantity": range(-1, bound + 1), "noise": range(2)}
    witness = OpenFloorProgram.from_expression(N(1), state)
    proof = check_floor_regime(model, invariant, witness, domain, fuel=30_000, max_cells=48)
    assert proof.status == "proved"
    assert {check.name: check.status for check in proof.obligations}["rank_nonnegative"] == "proved"
    stalling = check_floor_regime(model, invariant, OpenFloorProgram.from_expression(N(0), state), domain)
    assert stalling.status == "refuted"
    assert check_floor_regime(replace(model, ranking=None), invariant, stalling.witness, domain).status == "proved"
    solved = synthesize_floor_regime(model, domain, (0, 1), fuel=30_000, max_cells=48)
    assert solved.proof is not None and solved.proof.status == "proved"
    assert run(solved.proof.witness.code, (1,)) == 1

    bad_exit = replace(model, bad=OpenFloorProgram.from_expression(SAME(quantity, N(-1)), state))
    assert check_floor_regime(bad_exit, invariant, witness, domain).status == "refuted"


def test_a_rank_can_be_composed_from_overlapping_exit_requirements():
    extent = 10**18
    x, y, action = V("horizontal"), V("vertical"), V("action")
    state = ("horizontal", "vertical")
    dynamics = (*state, "action")
    remaining_x = BELOW(N(0), x)
    remaining_y = BELOW(N(0), y)
    move_x = SAME(action, N(0))
    entry = OpenFloorProgram.from_expression(IF(SAME(x, N(extent)), SAME(y, N(extent)), N(0)), state)
    exit = OpenFloorProgram.from_expression(IF(SAME(x, N(0)), SAME(y, N(0)), N(0)), state)
    rank = ranking_from_exit(exit)
    assert rank is not None and run(rank.code, (7, 11)) == 18
    model = FloorTransitionModel(
        state, "action", (), entry, exit, OpenFloorProgram.from_expression(N(0), state),
        OpenFloorProgram.from_expression(IF(move_x, remaining_x, remaining_y), dynamics),
        (OpenFloorProgram.from_expression(IF(move_x, MINUS(x, N(1)), x), dynamics),
         OpenFloorProgram.from_expression(IF(move_x, y, MINUS(y, N(1))), dynamics)),
        ranking=rank,
    )
    domain = {axis: range(extent + 1) for axis in state}
    result = synthesize_floor_regime(model, domain, (0, 1), fuel=90_000, max_cells=128)
    assert result.proof is not None and result.proof.status == "proved"
    assert run(result.proof.witness.code, (0, 7)) == 0
    assert run(result.proof.witness.code, (7, 0)) == 1


def test_an_outside_successor_is_refuted_even_when_the_predicate_accepts_it():
    state = ("state",)
    model = FloorTransitionModel(
        state, "action", (),
        entry=OpenFloorProgram.from_expression(N(1), state),
        exit=OpenFloorProgram.from_expression(N(0), state),
        bad=OpenFloorProgram.from_expression(N(0), state),
        legal=OpenFloorProgram.from_expression(N(1), (*state, "action")),
        successor=(OpenFloorProgram.from_expression(N(3), (*state, "action")),),
    )
    invariant = OpenFloorProgram.from_expression(N(1), state)
    witness = OpenFloorProgram.from_expression(N(0), state)
    reading = check_floor_regime(model, invariant, witness, {"state": range(1, 6, 2)})
    assert reading.status == "proved"
    assert reading.excludes_a_state is False
    outside = check_floor_regime(model, invariant, witness, {"state": range(0, 6, 2)})
    assert outside.status == "refuted"
    assert outside.obligations[-1].status == "refuted"

    partial = replace(model, successor=(OpenFloorProgram.from_expression(OVER(N(2), N(0)), (*state, "action")),))
    unresolved = check_floor_regime(partial, invariant, witness, {"state": {0, 1}})
    assert unresolved.status == "unresolved"
    assert unresolved.obligations[-1].status == "unresolved"


def test_empty_active_entries_and_illegal_witnesses_cannot_prove_a_regime():
    state = ("state",)
    invariant = OpenFloorProgram.from_expression(N(1), state)
    false = OpenFloorProgram.from_expression(N(0), state)
    legal = OpenFloorProgram.from_expression(N(0), (*state, "action"))
    model = FloorTransitionModel(
        state, "action", (), invariant, false, false, legal,
        (OpenFloorProgram.from_expression(V("state"), (*state, "action")),),
    )
    illegal = check_floor_regime(model, invariant, false, {"state": {7, 11}})
    assert illegal.status == "refuted"
    assert next(check for check in illegal.obligations if check.name == "legal_witness").status == "refuted"
    empty = check_floor_regime(replace(model, exit=invariant), invariant, false, {"state": {7, 11}})
    assert empty.status == "refuted"
    assert empty.obligations[0].status == "refuted"
    limited = check_floor_regime(model, invariant, false, {"state": {7, 11}}, fuel=1)
    assert limited.status == "unresolved"


def test_synthesis_finds_an_inductive_region_from_unsafe_workflow_states():
    stage, state = V("stage"), ("stage",)
    source = (*state, "action")
    model = FloorTransitionModel(
        state, "action", (),
        entry=OpenFloorProgram.from_expression(SAME(stage, N(0)), state),
        exit=OpenFloorProgram.from_expression(N(0), state),
        bad=OpenFloorProgram.from_expression(BELOW(stage, N(0)), state),
        legal=OpenFloorProgram.from_expression(SAME(V("action"), N(0)), source),
        successor=(OpenFloorProgram.from_expression(IF(SAME(stage, N(0)), N(1),
                                                      IF(SAME(stage, N(1)), N(0), N(-1))), source),),
    )
    witness = OpenFloorProgram.from_expression(N(0), state)
    inputs = {"stage": range(-10**20, 10**30)}
    region = synthesize_floor_region(model, witness, inputs, fuel=4000, max_cells=16)
    assert region.proof is not None and region.proof.status == "proved"
    assert region.proof.excludes_a_state is True
    predicate = region.proof.invariant.code
    assert [run(predicate, (stage,)) for stage in (-7, 0, 1, 2, 10**21)] == [0, 1, 1, 0, 0]
    assert len(region.excluded) == 2
    short = synthesize_floor_region(model, witness, inputs, max_refinements=1, max_cells=16)
    assert short.proof is None and len(short.excluded) == 1


def test_joint_search_finds_a_region_and_policy_over_a_compact_domain():
    stage, action, disturbance = V("stage"), V("action"), V("disturbance")
    state = ("stage",)
    source = (*state, "action", "disturbance")
    # The first two stages alternate, and each needs a different action to
    # cover both disturbances. Stage 2 enters stage 3, which cannot recover.
    transition = IF(SAME(stage, N(0)),
                    IF(SAME(action, N(1)), N(1), IF(disturbance, N(-1), N(1))),
                    IF(SAME(stage, N(1)), IF(SAME(action, N(0)), N(0), N(-1)),
                       IF(SAME(stage, N(2)), N(3), N(-1))))
    model = FloorTransitionModel(
        state, "action", ("disturbance",),
        entry=OpenFloorProgram.from_expression(SAME(stage, N(0)), state),
        exit=OpenFloorProgram.from_expression(N(0), state),
        bad=OpenFloorProgram.from_expression(BELOW(stage, N(0)), state),
        legal=OpenFloorProgram.from_expression(BELOW(action, N(2)), (*state, "action")),
        successor=(OpenFloorProgram.from_expression(transition, source),),
    )
    domain = {"stage": range(-2, 10**25), "disturbance": range(2)}
    # The budget covers the shared checks and every distinct candidate check.
    options = {"fuel": 11_000, "max_cells": 24}

    search = synthesize_floor_regime(model, domain, (0, 1), **options)
    assert search.status == "proved" and search.proof is not None
    assert search.refinements == 2
    assert search.steps <= options["fuel"]
    assert search.proof.excludes_a_state is True
    assert search.proof.witness.scope == state
    assert [run(search.proof.witness.code, (value,)) for value in (0, 1)] == [1, 0]
    assert [run(search.proof.invariant.code, (value,)) for value in (-1, 0, 1, 2, 3, 10**24)] == [0, 1, 1, 0, 0, 0]

    doomed_entry = replace(model, entry=OpenFloorProgram.from_expression(SAME(stage, N(2)), state))
    refuted = synthesize_floor_regime(doomed_entry, domain, (0, 1), **options)
    assert refuted.status == "refuted" and refuted.proof is None
    assert refuted.refinements == 2

    short = synthesize_floor_regime(model, domain, (0, 1), fuel=50)
    assert short.status == "unresolved" and short.proof is None and short.steps <= 50
