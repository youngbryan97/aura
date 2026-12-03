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


def test_declaring_an_operation_does_not_supply_evidence_that_it_was_requested():
    action = ContextReferent("operation", "label", "Operation", "available procedure")
    outcome = bind_argument_options(
        BindingContext((action,), {"Operation": None}), BindingRole("operation", "effect", "Operation"),
        (), {action.key: OptionArguments()}, costs={},
    )
    assert outcome.binding.status == "unsupported"
