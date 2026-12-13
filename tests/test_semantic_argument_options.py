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
from core.runtime.argument_types import operation_argument_contracts


def test_effect_binder_specializes_a_verified_result_without_reexecuting_the_program(monkeypatch):
    from core.cognition import semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerProgressions
    from core.cognition.the_floor_she_stands_on import BELOW, IF, N, V

    program = OpenFloorProgram.from_expression(IF(BELOW(V("input"), N(0)), N(1), N(2)), ("input",))
    evaluation = options._EffectEvaluation()
    assert evaluation.evaluate(program, (range(10**33),)).counts == ((2, 10**33),)

    ran = options.classify_floor_program
    calls = []

    def measure(*args, **kwargs):
        calls.append(args[1])
        return ran(*args, **kwargs)

    monkeypatch.setattr(options, "classify_floor_program", measure)
    narrowed = IntegerProgressions((range(1, 10), range(10**32, 10**33)))
    assert evaluation.evaluate(program, (narrowed,)).counts == ((2, narrowed.count),)
    assert not calls
    assert Precondition("input", "integer", 1).over_integers(narrowed) is None
    assert evaluation.evaluate(program, (range(-1, 1),)).counts == ((1, 1), (2, 1))
    assert len(calls) == 1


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


def test_an_absence_requirement_needs_a_typed_observation():
    request = RequestedEffects(required=(Precondition("origin", "string", negated=True),))
    unchanged = EffectForecast(Signature(), unchanged=frozenset({"origin"}))
    assert unchanged.assess(request, {"origin": "original artifact"}).contradicted == {"origin"}
    assert unchanged.assess(request, {"origin": False}).unobserved == {"origin"}
    assert unchanged.assess(request, {"origin": None}).satisfied
    assert unchanged.assess(request, {}).unobserved == {"origin"}


def test_the_binder_keeps_a_missing_effect_open_without_binding_an_operation():
    option = ContextReferent("operation", "relocate", "Action", "procedure:relocate")
    before = {"origin": "original artifact"}
    request = RequestedEffects(required=(Precondition("origin", "string", negated=True),))

    def solve(forecast):
        return bind_argument_options(
            BindingContext((option,), {"Action": None}),
            BindingRole("operation", "effect", "Action"), (),
            {option.key: OptionArguments()}, costs={("operation", option.key): 0.0},
            effects=request, before=before, forecast=lambda _bindings: forecast,
        )

    unresolved = solve(EffectForecast(Signature(effects=(Effect("origin", "string"),))))
    assert unresolved.binding.status == "partial"
    assert not unresolved.binding.executable and not unresolved.binding.bindings
    assert unresolved.unobserved_effects == {"origin"}

    ruled_out = solve(EffectForecast(Signature(), unchanged=frozenset({"origin"})))
    assert ruled_out.binding.status == "infeasible"
    assert not ruled_out.unobserved_effects

    proven = solve(EffectForecast(Signature(), absent=frozenset({"origin"})))
    assert proven.binding.executable and not proven.unobserved_effects


@pytest.mark.parametrize(("unresolved_cost", "expected"), [(0.0, "partial"), (1.1, "ambiguous"), (3.0, "bound")])
def test_an_unobserved_plausible_effect_remains_an_interpretation_rival(unresolved_cost, expected):
    unresolved = ContextReferent("operation", "adjust-in-place", "Action", "procedure:adjust")
    settled = ContextReferent("operation", "replace", "Action", "procedure:replace")
    context = BindingContext((unresolved, settled), {"Action": None})
    request = RequestedEffects(required=(Precondition("configuration", "integer", 2),))

    def forecast(bindings):
        value = None if dict(bindings)["operation"] == unresolved.key else 2
        return EffectForecast(Signature(effects=(Effect("configuration", "integer", value),)))

    interpretation = bind_argument_options(
        context, BindingRole("operation", "wanted effect", "Action"), (),
        {unresolved.key: OptionArguments(), settled.key: OptionArguments()},
        costs={("operation", unresolved.key): unresolved_cost, ("operation", settled.key): 1.0},
        effects=request, before={}, forecast=forecast, minimum_margin=0.2,
    )
    assert interpretation.binding.status == expected
    assert interpretation.binding.executable is (expected == "bound")
    assert interpretation.unobserved_effects == (set() if expected == "bound" else {"configuration"})


def test_an_effect_can_establish_absence_as_a_grounded_result():
    removed, destination = "attachment:source", "attachment:destination"
    before = {removed: "receipt", destination: None}
    target = Effect(destination, "string", "receipt")
    signature = Signature(preconditions=(Precondition(removed, "string", "receipt"),), effects=(target,))
    copy = EffectForecast(signature, unchanged=frozenset({removed}))
    transfer = EffectForecast(signature, absent=frozenset({removed}))
    absent_because_of_the_operation = RequestedEffects(
        required=(Precondition(destination, "string", "receipt"), Precondition(removed, "string", negated=True)),
    )

    assert transfer.satisfies(absent_because_of_the_operation, before)
    assert not copy.satisfies(absent_because_of_the_operation, before)
    assert not EffectForecast(signature).satisfies(absent_because_of_the_operation, before)
    assert not transfer.satisfies(absent_because_of_the_operation, {destination: None})
    assert not transfer.satisfies(RequestedEffects(preserved=frozenset({removed})), before)

    with pytest.raises(ValueError, match="conflicting output"):
        EffectForecast(signature, absent=frozenset({destination}))
    with pytest.raises(ValueError, match="conflicting output"):
        EffectForecast(signature, unchanged=frozenset({removed}), absent=frozenset({removed}))


@pytest.mark.asyncio
async def test_declared_inactive_arguments_stop_file_and_http_dispatch(monkeypatch):
    from core.skills import file_operation, http_request

    def attempted(*args, **kwargs):
        pytest.fail("an unresolved operation reached its resource")

    monkeypatch.setattr(file_operation.FileOperationSkill, "_safe_resolve", attempted)
    monkeypatch.setattr(http_request, "check_url", attempted)

    read = await file_operation.FileOperationSkill().execute(
        {"action": "read", "path": "/tmp/report.txt", "destination": "/tmp/other.txt"},
    )
    get = await http_request.HttpRequestSkill().execute(
        {"url": "https://example.org/data", "json_body": {"record": "new"}},
    )
    assert read["ok"] is False and "does not take 'destination'" in read["error"]
    assert get["ok"] is False and "does not take 'json_body'" in get["error"]
    assert "record" not in get["error"]
    assert file_operation.FileOpInput(action="read", path="/tmp/report.txt", destination=None).destination is None
    assert http_request.HttpRequestInput(url="https://example.org/data", json_body=None).method == "GET"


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
    ("ability", "selector", "active_operation", "inactive_operation", "required_name", "explicit_name"),
    [
        ("file", "action", "copy", "exists", "path", "destination"),
        ("http", "method", "POST", "GET", "url", "json_body"),
    ],
)
def test_real_input_schema_supplies_operation_argument_contracts(
    ability, selector, active_operation, inactive_operation, required_name, explicit_name,
):
    from core.skills.file_operation import FileOpInput
    from core.skills.http_request import HttpRequestInput

    form = FileOpInput if ability == "file" else HttpRequestInput
    declared = operation_argument_contracts(form, selector)
    first, second = (
        ContextReferent("operation", value, "Operation", f"{form.__name__}:{selector}")
        for value in (active_operation, inactive_operation)
    )
    roles = tuple(BindingRole(name, name, name, unbound_cost=0.0) for name in form.model_fields if name != selector)
    common, explicit = (
        ContextReferent("request", name, name, f"request:evidence:{name}") for name in (required_name, explicit_name)
    )
    context = BindingContext((first, second, common, explicit), {name: None for name in (
        "Operation", *(role.type_name for role in roles),
    )})
    contracts = {item.key: declared[item.identity] for item in (first, second)}
    costs = {(selector, first.key): 1.0, (selector, second.key): 0.0, (required_name, common.key): 0.0}
    chosen = bind_argument_options(context, BindingRole(selector, "operation", "Operation"), roles, contracts, costs=costs)
    assert chosen.binding.executable and dict(chosen.binding.bindings)[selector] == second.key
    assert explicit_name in chosen.inactive_roles
    constrained = bind_argument_options(
        context, BindingRole(selector, "operation", "Operation"), roles, contracts,
        costs={**costs, (explicit_name, explicit.key): -1.0}, required_by_request=frozenset({explicit_name}),
    )
    assert constrained.binding.executable and dict(constrained.binding.bindings)[selector] == first.key
    assert dict(constrained.binding.bindings)[explicit_name] == explicit.key


def test_unfilled_operation_inputs_stay_out_of_the_native_capability_gate():
    from types import SimpleNamespace

    from core.cognition.invoking_herself import bind_skill_arguments
    from core.skills.file_operation import FileOpInput

    capability = SimpleNamespace(input_model=FileOpInput)
    assert bind_skill_arguments(capability, given={"action": "copy", "path": "/source"}) is None
    completed = bind_skill_arguments(
        capability, given={"action": "copy", "path": "/source", "destination": "/destination"},
    )
    assert completed["destination"] == "/destination"


@pytest.mark.asyncio
async def test_file_executor_enforces_the_same_required_fields_before_touching_a_path(monkeypatch):
    from core.skills.file_operation import FileOperationSkill

    def unexpected_resolution(*args, **kwargs):
        pytest.fail("an incomplete operation reached the path resolver")

    skill = FileOperationSkill()
    monkeypatch.setattr(skill, "_safe_resolve", unexpected_resolution)
    copied = await skill.execute({"action": "copy", "path": "/unused"})
    patched = await skill.execute({"action": "patch", "path": "/unused", "start_line": 1})
    assert copied == {"ok": False, "error": "Missing 'destination' for copy action"}
    assert patched == {"ok": False, "error": "Missing 'content', 'end_line' for patch action"}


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


def test_a_computed_effect_can_refute_a_binding_over_all_observed_inputs():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import MINUS, PLUS, V

    correct = ContextReferent("operation", "settle", "Action", "procedure:settle")
    incompatible = ContextReferent("operation", "clear", "Action", "procedure:clear")
    context = BindingContext((correct, incompatible), {"Action": None})
    request = RequestedEffects(required=(Precondition("level", "integer", 5),))
    base, additional = V("base"), V("additional")
    scope = ("base", "additional")
    signature = Signature(
        preconditions=(Precondition("base", "integer"), Precondition("additional", "integer")),
        effects=(Effect("level", "integer"),),
    )
    forecasts = {
        correct.key: EffectForecast(
            signature, integer_outputs=(("level", OpenFloorProgram.from_expression(
                MINUS(PLUS(base, additional), additional), scope,
            )),), input_domains={"additional": tuple(range(2000))},
        ),
        incompatible.key: EffectForecast(
            signature, integer_outputs=(("level", OpenFloorProgram.from_expression(
                MINUS(additional, additional), scope,
            )),), input_domains={"additional": tuple(range(2000))},
        ),
    }

    interpretation = bind_argument_options(
        context, BindingRole("operation", "effect", "Action"), (),
        {correct.key: OptionArguments(), incompatible.key: OptionArguments()},
        costs={("operation", correct.key): 1.0, ("operation", incompatible.key): 0.0},
        effects=request, before={"base": 5}, forecast=lambda bindings: forecasts[dict(bindings)["operation"]],
    )
    assert interpretation.binding.bindings == (("operation", correct.key),)
    assert interpretation.binding.executable and not interpretation.unobserved_effects
    outside = forecasts[correct.key].assess(request, {"base": 5, "additional": 3000})
    assert outside.inconsistent_inputs == {"additional"} and outside.unobserved == {"level"}
    assert not outside.input_consistent and not outside.refuted


def test_varying_outputs_can_all_refute_a_requirement_or_all_exclude_a_prohibition():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import V

    forecast = EffectForecast(
        Signature(effects=(Effect("out", "integer"),)),
        integer_outputs=(("out", OpenFloorProgram.from_expression(V("choice"), ("choice",))),),
        input_domains={"choice": (3, 5)},
    )
    wanted = RequestedEffects(required=(Precondition("out", "integer", 4),))
    prohibited = RequestedEffects(prohibited=(Precondition("out", "integer", 4),))
    mixed = RequestedEffects(required=(Precondition("out", "integer", 3),))
    assert forecast.assess(wanted, {}).contradicted == {"out"}
    assert forecast.assess(prohibited, {}).satisfied
    assert forecast.assess(mixed, {}).unobserved == {"out"}
    assert forecast.assess(mixed, {"choice": 3}).satisfied
    assert forecast.assess(mixed, {"choice": 5}).contradicted == {"out"}


def test_effect_obligation_checks_the_class_without_listing_distinct_outputs():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import V

    forecast = EffectForecast(
        Signature(preconditions=(Precondition("choice", "integer"),), effects=(Effect("out", "integer"),)),
        integer_outputs=(("out", OpenFloorProgram.from_expression(V("choice"), ("choice",))),),
        input_domains={"choice": range(0, 10**30, 2)},
    )
    impossible = Precondition("out", "integer", 3)
    supported = Precondition("out", "integer", 4)
    assert forecast.assess(RequestedEffects(required=(impossible,)), {}).contradicted == {"out"}
    assert forecast.assess(RequestedEffects(prohibited=(impossible,)), {}).satisfied
    assert forecast.assess(RequestedEffects(required=(supported,)), {}).unobserved == {"out"}
    assert forecast.assess(RequestedEffects(required=(supported,)), {"choice": 4}).satisfied


def test_effect_observation_proves_a_varying_integer_without_enumerating_values():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerProgressions
    from core.cognition.the_floor_she_stands_on import OVER, PLUS, TIMES, V

    x, y = V("x"), V("y")
    program = OpenFloorProgram.from_expression(PLUS(TIMES(x, y), OVER(x, y)), ("x", "y"))
    signature = Signature(effects=(Effect("out", "integer"),))
    axes = {"x": range(1, 10**30), "y": range(1, 10**30)}
    output = Precondition("out", "integer")
    required = RequestedEffects(required=(output,))
    prohibited = RequestedEffects(prohibited=(output,))
    forecast = EffectForecast(signature, integer_outputs=(("out", program),), input_domains=axes)
    assert forecast.assess(required, {}).satisfied
    assert forecast.assess(prohibited, {}).refuted
    assert forecast.assess(RequestedEffects(required=(Precondition("out", "integer", -1),)), {}).refuted
    assert forecast.assess(RequestedEffects(required=(Precondition("out", "integer", 2),)), {}).unobserved == {"out"}
    assert forecast.assess(RequestedEffects(required=(Precondition("out", "boolean"),)), {}).unobserved == {"out"}

    partial = EffectForecast(signature, integer_outputs=(("out", program),), input_domains=axes | {"y": range(10**30)})
    assert partial.assess(required, {}).unobserved == {"out"}
    assert partial.assess(prohibited, {}).unobserved == {"out"}
    assert partial.assess(required, {"y": 1}).satisfied

    nonzero = IntegerProgressions((range(-10**30, 0), range(1, 10**30)))
    split = EffectForecast(signature, integer_outputs=(("out", program),), input_domains=axes | {"y": nonzero})
    assert split.assess(required, {}).satisfied
    assert split.assess(prohibited, {}).refuted


def test_effect_proof_uses_only_inputs_demanded_by_the_observed_branch():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import BELOW, IF, MINUS, N, PLUS, V

    gate, unknown = V("gate"), V("missing")
    program = OpenFloorProgram.from_expression(
        IF(BELOW(gate, N(10)), PLUS(N(7), MINUS(unknown, unknown)), unknown), ("gate", "missing"),
    )
    signature = Signature(effects=(Effect("out", "integer"),))
    forecast = EffectForecast(
        signature, integer_outputs=(("out", program),), input_domains={"gate": range(10**32)},
    )
    wanted = RequestedEffects(required=(Precondition("out", "integer", 7),))
    forbidden = RequestedEffects(prohibited=(Precondition("out", "integer", 7),))
    assert forecast.assess(wanted, {"gate": 5}).satisfied
    assert forecast.assess(forbidden, {"gate": 5}).refuted
    assert forecast.assess(wanted, {"gate": 50}).unobserved == {"out"}
    assert forecast.assess(wanted, {}).unobserved == {"out"}
    assert forecast.assess(wanted, {"gate": 50, "missing": 9}).refuted

    confined = EffectForecast(
        signature, integer_outputs=(("out", program),), input_domains={"gate": range(-10**32, 10)},
    )
    assert confined.assess(wanted, {}).satisfied


def test_binder_reuses_proved_correlations_with_evidence_outside_the_effect_program():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import BELOW, IF, N, V

    extent = 10**30
    worlds = IntegerPossibilities({"level": range(extent), "confirmed": (0, 1)})
    worlds.exclude_products((({"confirmed": {1}, "level": range(5, extent)}, "measured relation"),))
    signature = Signature(effects=(Effect("out", "integer"),))
    level_reading = OpenFloorProgram.from_expression(IF(BELOW(V("level"), N(5)), N(7), N(9)), ("level",))
    valid = EffectForecast(signature, integer_outputs=(("out", level_reading),), input_possibilities=worlds)
    invalid = EffectForecast(Signature(effects=(Effect("out", "integer", 2),)))
    request = RequestedEffects(required=(Precondition("out", "integer", 7),))

    assert valid.assess(request, {}).unobserved == {"out"}
    assert valid.assess(request, {"confirmed": 1}).satisfied
    impossible = valid.assess(request, {"confirmed": 1, "level": 5})
    assert not impossible.satisfied and not impossible.input_consistent
    assert not impossible.contradicted
    assert worlds.count() == extent + 5

    first = ContextReferent("operation", "first", "Action", "procedure:first")
    second = ContextReferent("operation", "second", "Action", "procedure:second")
    context = BindingContext((first, second), {"Action": None})
    forecasts = {first.key: valid, second.key: invalid}
    result = bind_argument_options(
        context, BindingRole("operation", "effect", "Action"), (),
        {first.key: OptionArguments(), second.key: OptionArguments()},
        costs={("operation", first.key): 1.0, ("operation", second.key): 0.0},
        effects=request, before={"confirmed": 1}, forecast=lambda bindings: forecasts[dict(bindings)["operation"]],
    )
    assert result.binding.executable
    assert result.binding.bindings == (("operation", first.key),)


def test_effect_checks_reuse_a_proof_across_distinct_candidate_operations(monkeypatch):
    from core.cognition import semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import V

    source = ContextReferent("operation", "first", "Action", "procedure:first")
    alternative = ContextReferent("operation", "second", "Action", "procedure:second")
    context = BindingContext((source, alternative), {"Action": None})
    program = OpenFloorProgram.from_expression(V("choice"), ("choice",))
    request = RequestedEffects(prohibited=(Precondition("out", "integer", 4),))
    evaluate = options.classify_floor_program
    calls = []

    def classify(*args, **kwargs):
        calls.append(args)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(options, "classify_floor_program", classify)
    result = bind_argument_options(
        context, BindingRole("operation", "effect", "Action"), (),
        {source.key: OptionArguments(), alternative.key: OptionArguments()},
        costs={("operation", source.key): 1.0, ("operation", alternative.key): 0.0},
        effects=request, before={}, forecast=lambda *_: EffectForecast(
            Signature(effects=(Effect("out", "integer"),)),
            integer_outputs=(("out", program),), input_domains={"choice": (3, 5)},
        ),
    )
    assert result.binding.bindings == (("operation", alternative.key),)
    assert len(calls) == 1


def test_equal_retained_worlds_share_a_proof_but_equal_counts_do_not(monkeypatch):
    from core.cognition import semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import V

    operations = tuple(ContextReferent("operation", name, "Action", f"procedure:{name}")
                       for name in ("first", "equivalent", "different"))
    context = BindingContext(operations, {"Action": None})
    program = OpenFloorProgram.from_expression(V("choice"), ("choice",))
    forecasts = {}
    counts = []
    for operation, excluded in zip(operations, (5, 5, 3), strict=True):
        worlds = IntegerPossibilities({"choice": (3, 5), "context": range(10**30)})
        worlds.exclude_products((({"choice": {excluded}}, operation.identity),))
        counts.append(worlds.count())
        forecasts[operation.key] = EffectForecast(
            Signature(effects=(Effect("out", "integer"),)),
            integer_outputs=(("out", program),), input_possibilities=worlds,
        )
    assert counts == [10**30] * 3

    classify = options.classify_floor_program
    calls = []

    def measured(*args, **kwargs):
        calls.append(args)
        return classify(*args, **kwargs)

    monkeypatch.setattr(options, "classify_floor_program", measured)
    got = bind_argument_options(
        context, BindingRole("operation", "effect", "Action"), (),
        {operation.key: OptionArguments() for operation in operations},
        costs={("operation", operation.key): cost for operation, cost in zip(operations, (1., 2., 0.), strict=True)},
        effects=RequestedEffects(required=(Precondition("out", "integer", 3),)), before={},
        forecast=lambda bindings: forecasts[dict(bindings)["operation"]],
    )
    assert got.binding.executable and got.binding.bindings == (("operation", operations[0].key),)
    assert len(calls) == 2


def test_binding_refutes_jointly_impossible_effects_over_shared_input_worlds():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import BELOW, IF, N, V

    extent = 10**30
    worlds = IntegerPossibilities({"x": range(extent), "y": range(extent)})
    worlds.exclude_products((
        ({"x": range(5), "y": range(5)}, "a measured constraint excludes joint low readings"),
    ))
    signature = Signature(effects=(Effect("first", "integer"), Effect("second", "integer")))
    outputs = tuple(
        (key, OpenFloorProgram.from_expression(IF(BELOW(V(axis), N(5)), N(7), N(9)), (axis,)))
        for key, axis in (("first", "x"), ("second", "y"))
    )
    forecast = EffectForecast(signature, integer_outputs=outputs, input_possibilities=worlds)
    first = Precondition("first", "integer", 7)
    second = Precondition("second", "integer", 7)
    assert forecast.assess(RequestedEffects(required=(first,)), {}).unobserved == {"first"}
    assert forecast.assess(RequestedEffects(required=(second,)), {}).unobserved == {"second"}

    effects = RequestedEffects(required=(first, second))
    assessed = forecast.assess(effects, {})
    assert assessed.jointly_incompatible == {"first", "second"}
    assert not assessed.contradicted and not assessed.satisfied
    assert not forecast.assess(RequestedEffects(required=(first,), prohibited=(second,)), {}).jointly_incompatible
    assert worlds.count() == extent**2 - 25

    # Each independent input combination is possible without the measured constraint.
    independent = EffectForecast(signature, integer_outputs=outputs, input_domains=worlds.unknowns)
    assert not independent.assess(effects, {}).jointly_incompatible

    incompatible = ContextReferent("operation", "coupled", "Action", "procedure:coupled")
    compatible = ContextReferent("operation", "constant", "Action", "procedure:constant")
    context = BindingContext((incompatible, compatible), {"Action": None})
    good = EffectForecast(Signature(effects=(Effect("first", "integer", 7), Effect("second", "integer", 7))))
    forecasts = {incompatible.key: forecast, compatible.key: good}
    choice = bind_argument_options(
        context, BindingRole("operation", "effect", "Action"), (),
        {incompatible.key: OptionArguments(), compatible.key: OptionArguments()},
        costs={("operation", incompatible.key): 0.0, ("operation", compatible.key): 1.0},
        effects=effects, before={}, forecast=lambda bindings: forecasts[dict(bindings)["operation"]],
    )
    assert choice.binding.executable and choice.binding.bindings == (("operation", compatible.key),)


def test_incomplete_effect_partitions_refute_only_their_proved_classes():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import BELOW, IF, N, OVER, V

    axis = V("input")
    undefined = OVER(N(1), N(0))
    signature = Signature(effects=(Effect("first", "integer"), Effect("second", "integer")))

    def forecast(cut: int) -> EffectForecast:
        return EffectForecast(
            signature,
            integer_outputs=(
                ("first", OpenFloorProgram.from_expression(IF(BELOW(axis, N(1)), N(9), undefined), ("input",))),
                ("second", OpenFloorProgram.from_expression(IF(BELOW(axis, N(cut)), undefined, N(9)), ("input",))),
            ),
            input_domains={"input": range(3)},
        )

    first = Precondition("first", "integer", 7)
    second = Precondition("second", "integer", 7)
    effects = RequestedEffects(required=(first, second))
    # Each independently checked class disproves one requirement. Only the
    # union of those classes can establish that no world satisfies both.
    assert forecast(1).assess(RequestedEffects(required=(first,)), {}).unobserved == {"first"}
    assert forecast(1).assess(RequestedEffects(required=(second,)), {}).unobserved == {"second"}
    assert forecast(1).assess(effects, {}).jointly_incompatible == {"first", "second"}

    gap = forecast(2).assess(effects, {})
    assert gap.unobserved == {"first", "second"}
    assert not (gap.satisfied or gap.contradicted or gap.jointly_incompatible)



def test_an_input_outside_a_product_domain_does_not_refute_the_option():
    import hashlib

    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.semantic_argument_options import OperationEffectEvidence
    from core.cognition.the_floor_she_stands_on import V

    request = RequestedEffects(required=(Precondition("out", "integer", 7),))
    expected = EffectForecast(Signature(effects=(Effect("out", "integer", 7),)))
    rival = EffectForecast(
        Signature(preconditions=(Precondition("enabled", "boolean", True),), effects=(Effect("out", "integer"),)),
        integer_outputs=(("out", OpenFloorProgram.from_expression(V("setting"), ("setting",))),),
        input_domains={"setting": range(10**20)},
    )
    invalid = {"setting": 10**20, "enabled": False}
    reading = rival.assess(request, invalid)
    assert reading.inconsistent_inputs == {"setting"}
    assert not (reading.satisfied or reading.refuted or reading.input_consistent)
    assert reading.unobserved == {"out"}

    options = ("expected", "rival")
    def evidence(state):
        return OperationEffectEvidence(
            hashlib.sha256(b"use the setting").hexdigest(), "observed device", "action", request, state,
            {"expected": expected, "rival": rival},
        )

    assert evidence(invalid).unique_option(options) is None
    assert evidence({"setting": 1, "enabled": False}).unique_option(options) == "expected"


def test_an_unaffordable_correlated_precondition_remains_open_for_every_operation(monkeypatch):
    import core.cognition.semantic_argument_options as options
    from core.cognition.integer_possibilities import IntegerPossibilities

    worlds = IntegerPossibilities({"setting": range(2), "context": range(10**30)})
    worlds.exclude_products((({"setting": {1}}, "the only observed setting"),))
    forecast = EffectForecast(
        Signature(preconditions=(Precondition("setting", "integer", 0),),
                  effects=(Effect("out", "integer", 7),)),
        input_possibilities=worlds,
    )
    requested = RequestedEffects(required=(Precondition("out", "integer", 7),))
    original = IntegerPossibilities.count
    visited = []

    def count(self, /, **bindings):
        visited.append(bindings)
        return original(self, **bindings)

    monkeypatch.setattr(IntegerPossibilities, "count", count)
    monkeypatch.setattr(options, "ENOUGH_STEPS", 6)
    assessment = forecast.assess(requested, {})
    assert assessment.unobserved == {"setting"}
    assert assessment.input_consistent and not (assessment.refuted or assessment.satisfied)
    assert visited == [{}]

    assessment = forecast.assess(requested, {"setting": 0})
    assert assessment.unobserved == {"out"} and not assessment.refuted
    assert visited == [{}]

    monkeypatch.setattr(options, "ENOUGH_STEPS", 12)
    assert forecast.assess(requested, {}).satisfied
    assert visited == [{}, {}, {"setting": 0}]


def test_a_correlated_proof_specializes_only_to_the_retained_subset(monkeypatch):
    from core.cognition import semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import IF, N, SAME, V

    program = OpenFloorProgram.from_expression(
        IF(V("mode"), SAME(V("choice"), N(5)), SAME(V("choice"), N(3))), ("choice", "mode"),
    )
    extent = 10**30
    prior = IntegerPossibilities({"choice": (3, 5), "mode": (0, 1), "context": range(extent)})
    prior.exclude_products((
        ({"choice": {5}, "mode": {0}}, "first relationship"),
        ({"choice": {3}, "mode": {1}}, "second relationship"),
    ))
    subset = IntegerPossibilities({"context": range(1, extent, 2), "mode": (0,), "choice": (3,)})
    rival = IntegerPossibilities({"choice": (5,), "mode": (0,), "context": range(1, extent, 2)})
    assert subset.count() == rival.count()
    assert prior.intersection_count(subset, max_work=300)[0] == subset.count()
    assert prior.intersection_count(rival, max_work=300)[0] == 0
    assert prior.intersection_count(subset, max_work=1) == (None, 0)

    evaluate = options.classify_floor_program
    calls = []

    def measured(*args, **kwargs):
        calls.append(args)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(options, "classify_floor_program", measured)
    evaluation = options._EffectEvaluation()
    assert evaluation.evaluate(program, prior).counts == ((1, 2 * extent),)
    assert evaluation.evaluate(program, subset).counts == ((1, extent // 2),)
    assert len(calls) == 1
    assert evaluation.evaluate(program, rival).counts == ((0, extent // 2),)
    assert len(calls) == 2


def test_effect_proof_crosses_different_context_axes_by_exact_projection(monkeypatch):
    from core.cognition import semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import V

    extent = 10**30
    prior = IntegerPossibilities({"choice": (3, 5), "prior_context": range(extent)})
    prior.exclude_products((({"choice": {5}}, "previous measurements"),))
    current = IntegerPossibilities({"choice": (3,), "current_context": range(2 * extent)})
    rival = IntegerPossibilities({"choice": (5,), "current_context": range(2 * extent)})

    classify = options.classify_floor_program
    calls = []

    def measured(*args, **kwargs):
        calls.append(args)
        return classify(*args, **kwargs)

    monkeypatch.setattr(options, "classify_floor_program", measured)
    program = OpenFloorProgram.from_expression(V("choice"), ("choice",))
    evaluation = options._EffectEvaluation()
    assert evaluation.evaluate(program, prior).counts == ((3, extent),)
    assert evaluation.evaluate(program, current).counts == ((3, 2 * extent),)
    assert len(calls) == 1
    assert evaluation.evaluate(program, rival).counts == ((5, 2 * extent),)
    assert len(calls) == 2


@pytest.mark.parametrize("second", ["require", "prohibit", "preserve"])
def test_conflicting_uses_of_one_computation_are_refuted_without_expanding_worlds(monkeypatch, second):
    import core.cognition.semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import TIMES, V

    def no_partition(*args, **kwargs):
        pytest.fail("incompatible requirements on one expression do not need a partition")

    monkeypatch.setattr(options, "classify_floor_program", no_partition)
    program = OpenFloorProgram.from_expression(TIMES(V("x"), V("y")), ("x", "y"))
    same_program = OpenFloorProgram.from_expression(TIMES(V("x"), V("y")), ("x", "y"))
    forecast = EffectForecast(
        Signature(effects=(Effect("first", "integer"), Effect("second", "integer"))),
        integer_outputs=(("first", program), ("second", same_program)),
        input_domains={"x": range(10**32), "y": range(10**32)},
    )
    first = Precondition("first", "integer", 7)
    if second == "require":
        asked = RequestedEffects(required=(first, Precondition("second", "integer", 8)))
    elif second == "prohibit":
        asked = RequestedEffects(required=(first,), prohibited=(Precondition("second", "integer", 7),))
    else:
        asked = RequestedEffects(required=(first,), preserved=frozenset({"second"}))
    assessment = forecast.assess(asked, {"second": 9})
    assert assessment.refuted and assessment.jointly_incompatible == {"first", "second"}
    assert not forecast.assess(asked, {"x": -1, "second": 9}).refuted


@pytest.mark.parametrize("required, target", [(True, -11), (False, -9)])
def test_binder_refutes_requirements_on_scaled_reordered_polynomials(monkeypatch, required, target):
    import core.cognition.semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import MINUS, N, PLUS, TIMES, V

    def no_partition(*args, **kwargs):
        pytest.fail("the common polynomial proves the conflict without partitioning")

    monkeypatch.setattr(options, "classify_floor_program", no_partition)
    first = OpenFloorProgram.from_expression(TIMES(V("x"), V("y")), ("x", "y"))
    second = OpenFloorProgram.from_expression(
        MINUS(
            PLUS(N(5), MINUS(V("context"), V("context"))),
            TIMES(TIMES(N(2), V("y")), V("x")),
        ),
        ("context", "y", "x"),
    )
    forecast = EffectForecast(
        Signature(effects=(Effect("first", "integer"), Effect("second", "integer"))),
        integer_outputs=(("first", first), ("second", second)),
        input_domains={"x": range(10**32), "y": range(10**32), "context": range(10**32)},
    )
    first_effect = Precondition("first", "integer", 7)
    second_effect = Precondition("second", "integer", target)
    requested = (
        RequestedEffects(required=(first_effect, second_effect))
        if required
        else RequestedEffects(required=(first_effect,), prohibited=(second_effect,))
    )
    assert forecast.assess(requested, {}).jointly_incompatible == {"first", "second"}


def test_polynomial_effect_refutation_preserves_distinct_quantities_and_equal_targets():
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.the_floor_she_stands_on import N, PLUS, TIMES, V

    first = OpenFloorProgram.from_expression(PLUS(V("x"), V("y")), ("x", "y"))
    equivalent = OpenFloorProgram.from_expression(
        PLUS(PLUS(TIMES(N(2), V("y")), N(5)), TIMES(N(2), V("x"))), ("x", "y"),
    )
    different = OpenFloorProgram.from_expression(
        PLUS(PLUS(TIMES(N(2), V("y")), N(5)), TIMES(N(3), V("x"))), ("x", "y"),
    )

    def assess(second, target):
        forecast = EffectForecast(
            Signature(effects=(Effect("first", "integer"), Effect("second", "integer"))),
            integer_outputs=(("first", first), ("second", second)),
            input_domains={"x": (0, 1), "y": (1, 2)},
        )
        requested = RequestedEffects(required=(
            Precondition("first", "integer", 2),
            Precondition("second", "integer", target),
        ))
        return forecast.assess(requested, {})

    assert not assess(equivalent, 9).refuted
    assert not assess(different, 10).refuted
    assert assess(equivalent, 11).jointly_incompatible == {"first", "second"}


def test_operation_proof_refutes_coupled_effect_outside_its_certified_envelope():
    from core.cognition.semantic_argument_options import OperationEffectEvidence
    from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression

    extent = 10**20
    output = compile_open_integer_expression(f"12+{extent**2}-{extent}*x-{extent}*y+2*x*y", scope=("x", "y"))
    assert output is not None
    required = RequestedEffects(required=(Precondition("count", "integer", 7),))
    rival = EffectForecast(
        Signature(effects=(Effect("count", "integer"),)),
        integer_outputs=(("count", output),),
        input_domains={name: range(extent + 1) for name in output.scope},
    )
    confirmed = EffectForecast(Signature(effects=(Effect("count", "integer", 7),)))
    evidence = OperationEffectEvidence(
        hashlib.sha256(b"Find a result containing seven entries").hexdigest(),
        "observed effect contracts", "operation", required, {}, {"confirmed": confirmed, "rival": rival},
    )
    assert rival.assess(required, {}).contradicted == {"count"}
    assert evidence.unique_option(("confirmed", "rival")) == "confirmed"
    possible = RequestedEffects(required=(Precondition("count", "integer", 12),))
    assert not rival.assess(possible, {}).refuted


def test_effect_proofs_share_commutative_computation_without_moving_input_custody(monkeypatch):
    from core.cognition import semantic_argument_options as options
    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.integer_possibilities import IntegerPossibilities
    from core.cognition.the_floor_she_stands_on import MINUS, N, PLUS, QUOTE, SAME, V

    original = options.classify_floor_program
    calls = []

    def measured(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(options, "classify_floor_program", measured)
    evaluation = options._EffectEvaluation()
    extent = 10**32
    worlds = IntegerPossibilities({"a": [1, 3], "b": [1, 3], "context": range(extent)})
    worlds.exclude_products((({"a": [1], "b": [1]}, "pair ruled out"),))
    scope = ("a", "b")
    a, b = V("a"), V("b")

    def evaluate(term):
        program = OpenFloorProgram.from_expression(term, scope)
        return evaluation.evaluate(program, worlds).counts

    assert evaluate(SAME(N(4), PLUS(a, b))) == ((0, extent), (1, 2 * extent))
    assert evaluate(SAME(PLUS(b, a), N(4))) == ((0, extent), (1, 2 * extent))
    assert len(calls) == 1
    assert evaluate(SAME(MINUS(a, b), N(2))) == ((0, 2 * extent), (1, extent))
    assert evaluate(SAME(MINUS(b, a), N(2))) == ((0, 2 * extent), (1, extent))
    assert len(calls) == 3

    # The normalization applies to computation, and may never rewrite code data.
    from core.cognition.floor_classes import commutative_floor_key
    from core.cognition.the_floor_she_stands_on import _Meter, build

    quoted = [build(QUOTE(build(term, scope)), scope) for term in (PLUS(a, b), PLUS(b, a))]
    assert commutative_floor_key(quoted[0], meter=_Meter(100)) != commutative_floor_key(quoted[1], meter=_Meter(100))
