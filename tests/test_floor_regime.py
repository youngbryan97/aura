from dataclasses import replace

from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.floor_regime import FloorTransitionModel, check_floor_regime
from core.cognition.the_floor_she_stands_on import BELOW, IF, MINUS, N, OVER, PLUS, SAME, V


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
