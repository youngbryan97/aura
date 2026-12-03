"""Exercise joint operation and argument binding on grounded evidence."""

import pytest

from core.cognition.semantic_argument_options import OptionArguments, bind_argument_options
from core.learning.semantic_context_binding import BindingContext, BindingRole, ContextReferent


@pytest.mark.parametrize(
    ("with_argument", "without_argument", "argument", "value_type"),
    [
        ("copy", "inspect", "destination", "Location"),
        ("schedule", "preview", "start", "DateTime"),
        ("weigh", "identify", "scale", "Instrument"),
    ],
)
def test_shared_solver_compares_joint_options_and_their_required_arguments(
    with_argument, without_argument, argument, value_type,
):
    active = ContextReferent("operation", with_argument, "Operation", "available procedure")
    inactive = ContextReferent("operation", without_argument, "Operation", "available procedure")
    known = ContextReferent("request", "observed value", value_type, "span:13:19")
    context = BindingContext((active, inactive, known), {"Operation": None, value_type: None})
    selector = BindingRole("operation", "requested effect", "Operation")
    role = BindingRole(argument, argument, value_type, unbound_cost=3.0)
    contracts = {
        active.key: OptionArguments(required=frozenset({argument})),
        inactive.key: OptionArguments(inactive=frozenset({argument})),
    }
    evidence = {("operation", active.key): 2.0, ("operation", inactive.key): 0.0}
    outcome = bind_argument_options(context, selector, (role,), contracts,
                                    costs={**evidence, (argument, known.key): -3.0})
    assert dict(outcome.binding.bindings) == {argument: known.key, "operation": active.key}
    assert dict(outcome.binding.alternatives) == {argument: None, "operation": inactive.key}
    assert outcome.binding.energy == pytest.approx(-1.0)
    assert outcome.binding.margin == pytest.approx(1.0)

    tied = bind_argument_options(context, selector, (role,), contracts,
                                 costs={**evidence, (argument, known.key): -2.0})
    assert tied.binding.status == "ambiguous" and not tied.binding.executable

    without = bind_argument_options(context, selector, (role,), contracts, costs=evidence)
    assert without.binding.executable
    assert without.inactive_roles == {argument}
    assert without.binding.energy == pytest.approx(0.0)

    withheld = bind_argument_options(context, selector, (role,), contracts, costs=evidence,
                                      required_by_request=frozenset({argument}))
    assert withheld.binding.status == "infeasible"


def test_declaring_an_operation_does_not_supply_evidence_that_it_was_requested():
    action = ContextReferent("operation", "label", "Operation", "available procedure")
    outcome = bind_argument_options(
        BindingContext((action,), {"Operation": None}), BindingRole("operation", "effect", "Operation"),
        (), {action.key: OptionArguments()}, costs={},
    )
    assert outcome.binding.status == "unsupported"


def test_whole_interpretation_must_satisfy_an_independent_effect_constraint():
    from core.cognition.procedure import Effect, Precondition

    copy = ContextReferent("operation", "copy", "Action", "procedure:copy")
    move = ContextReferent("operation", "move", "Action", "procedure:move")
    state = {"original_present": True}
    preservation = Precondition("original_present", "boolean", True)
    effects = {copy.key: Effect("copy_present", "boolean", True),
               move.key: Effect("original_present", "boolean", False)}

    def still_has_original(bindings):
        effect = effects[dict(bindings)["operation"]]
        return preservation.satisfied_by(effect.applied_to(state))

    context = BindingContext((copy, move), {"Action": None})
    outcome = bind_argument_options(
        context, BindingRole("operation", "wanted effect", "Action"), (),
        {copy.key: OptionArguments(), move.key: OptionArguments()},
        costs={("operation", copy.key): 1.0, ("operation", move.key): 0.0},
        accepts=still_has_original,
    )
    assert outcome.binding.bindings == (("operation", copy.key),)
    assert outcome.binding.executable and not outcome.binding.alternatives
