"""Exercise joint operation and argument binding on grounded evidence."""

import hashlib

import pytest

from core.cognition.procedure import Effect, Precondition, Signature
from core.cognition.semantic_argument_options import (
    EffectForecast,
    OptionArguments,
    RequestedEffects,
    bind_argument_options,
    evaluate_argument_expression,
)
from core.cognition.the_floor_she_stands_on import OutOfFuel
from core.learning.semantic_context_binding import BindingContext, BindingRole, ContextReferent
from core.learning.semantic_program_ir import SemanticIRInstruction, SemanticProgramIR, TokenSpan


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


@pytest.mark.parametrize(("keep", "replace", "original", "result", "side_effect"), [
    ("copy", "move", "library:original", "library:archive", "library:folder_shared"),
    ("add_hold", "reschedule", "calendar:existing", "calendar:hold", "calendar:people_notified"),
    ("capture_trial", "overwrite_setup", "instrument:setup", "instrument:trial", "instrument:heater_on"),
])
def test_whole_interpretation_must_satisfy_independent_effects(keep, replace, original, result, side_effect):
    kept = ContextReferent("operation", keep, "Action", f"procedure:{keep}")
    changed = ContextReferent("operation", replace, "Action", f"procedure:{replace}")
    scope = BindingContext((kept, changed), {"Action": None})
    before = {original: "previous setting", side_effect: False}
    requested = RequestedEffects(
        required=(Precondition(result, "boolean", True),),
        prohibited=(Precondition(side_effect, "boolean", True),),
        preserved=frozenset({original}),
    )
    goal = Effect(result, "boolean", True)
    forecasts = {
        kept.key: EffectForecast(Signature(effects=(goal,)), frozenset(before)),
        changed.key: EffectForecast(Signature(effects=(goal, Effect(original, "string", "new setting"),
                                                        Effect(side_effect, "boolean", True)))),
    }
    outcome = bind_argument_options(
        scope, BindingRole("operation", "wanted effect", "Action"), (),
        {kept.key: OptionArguments(), changed.key: OptionArguments()},
        costs={("operation", kept.key): 1.0, ("operation", changed.key): 0.0},
        effects=requested, before=before, forecast=lambda bindings: forecasts[dict(bindings)["operation"]],
    )
    assert outcome.binding.bindings == (("operation", kept.key),)
    assert outcome.binding.executable and not outcome.binding.alternatives


def test_unknown_effects_cannot_settle_prohibitions_or_preservation():
    before = {"original": 10, "shared": False}
    preserve = RequestedEffects(preserved=frozenset({"original"}))
    forbid = RequestedEffects(prohibited=(Precondition("shared", "boolean", True),))
    ambiguous = EffectForecast(Signature(effects=(Effect("original", "integer"), Effect("shared", "boolean"))))
    blank = EffectForecast(Signature())
    unaffected = EffectForecast(Signature(), unchanged=frozenset({"original", "shared"}))
    assert not ambiguous.satisfies(preserve, before)
    assert not ambiguous.satisfies(forbid, before)
    assert not blank.satisfies(preserve, before)
    assert not blank.satisfies(forbid, before)
    assert unaffected.satisfies(preserve, before) and unaffected.satisfies(forbid, before)
    assert not unaffected.satisfies(forbid, {"original": 10})
    assert not unaffected.satisfies(forbid, {"original": 10, "shared": "invalid observation"})


def test_a_forecast_uses_the_bound_referent_before_accepting_the_operation():
    operation = ContextReferent("operation", "apply", "Action", "contract:apply")
    protected = ContextReferent("location", "protected", "Location", "world:protected")
    open_slot = ContextReferent("location", "open", "Location", "world:open")
    context = BindingContext((operation, protected, open_slot), {"Action": None, "Location": None})
    before = {protected.identity: 4, open_slot.identity: 0}

    def forecast(bindings):
        _, target = dict(bindings)["target"]
        return EffectForecast(
            Signature(effects=(Effect(target, "integer", 12),)),
            unchanged=frozenset(before.keys() - {target}),
        )

    outcome = bind_argument_options(
        context, BindingRole("operation", "operation", "Action"),
        (BindingRole("target", "where to apply it", "Location"),),
        {operation.key: OptionArguments(required=frozenset({"target"}))},
        costs={("operation", operation.key): 0.0, ("target", protected.key): 0.0, ("target", open_slot.key): 1.0},
        effects=RequestedEffects(preserved=frozenset({protected.identity})), before=before, forecast=forecast,
    )
    assert outcome.binding.executable
    assert dict(outcome.binding.bindings)["target"] == open_slot.key


@pytest.mark.parametrize(
    ("effect", "role_name", "expression", "op", "offsets", "operation", "operands", "arguments", "result", "kind"),
    [
        ("read", "end_line", "15 less 4", "sub", ((0, 2), (3, 7), (8, 9)), TokenSpan(1, 2),
         (TokenSpan(2, 3), TokenSpan(0, 1)), (1, 0), 11, "integer"),
        ("calibrate", "sample_order", "sort [9, 4]", "sorted_up", ((0, 4), (5, 11)), TokenSpan(0, 1),
         (TokenSpan(1, 2),), (0,), (4, 9), "integer_sequence"),
    ],
)
def test_floor_result_is_a_typed_candidate_bound_to_its_request(
    effect, role_name, expression, op, offsets, operation, operands, arguments, result, kind,
):
    tokens = tuple(range(len(offsets)))
    program = SemanticProgramIR(
        source_token_ids=tokens, source_text_sha256=hashlib.sha256(expression.encode()).hexdigest(),
        input_spans=operands,
        instructions=(SemanticIRInstruction(op, arguments, operation, tuple(operands[i] for i in arguments), ()),),
        report_value=len(operands), model_basis_receipt_sha256="1" * 64, transducer_receipt_sha256="2" * 64,
    )
    prefix = f"{effect} with "
    scope = ("conversation", "request-3")
    observation = {
        "source_id": "request-3", "character_span": (len(prefix), len(prefix) + len(expression)),
        "source_token_ids": tokens, "offset_mapping": offsets, "program": program, "scope": scope, "tick": 3,
    }
    computed = evaluate_argument_expression(prefix + expression, **observation)
    assert computed.value == result and computed.referent.type_name == kind
    assert computed.referent.source == "request-3"

    action = ContextReferent("operation", effect, "Action", "registered procedure")
    selector = BindingRole("operation", "requested effect", "Action")
    context = BindingContext((action, computed.referent), {"Action": None, kind: None})
    contracts = {action.key: OptionArguments(required=frozenset({role_name}))}
    costs = {("operation", action.key): 0.0}
    role = BindingRole(role_name, role_name, kind, scope=scope, tick=3)
    # The value and its type do not, by themselves, establish its role.
    unclear = bind_argument_options(context, selector, (role,), contracts, costs=costs)
    assert unclear.binding.status == "infeasible"

    costs[(role_name, computed.referent.key)] = 0.0
    bound = bind_argument_options(context, selector, (role,), contracts, costs=costs)
    assert dict(bound.binding.bindings)[role_name] == computed.referent.key
    assert bound.binding.executable

    other_turn = BindingRole(role_name, role_name, kind, scope=("conversation", "request-4"), tick=4)
    out_of_scope = bind_argument_options(context, selector, (other_turn,), contracts, costs=costs)
    assert out_of_scope.binding.status == "infeasible"

    with pytest.raises(ValueError, match="source text differs"):
        evaluate_argument_expression(prefix + expression.swapcase().replace("4", "5"), **observation)
    with pytest.raises(OutOfFuel):
        evaluate_argument_expression(prefix + expression, **observation, fuel=1)
