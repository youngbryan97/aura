"""She can call on any part of herself, in the middle of anything, when something she is doing calls for it.

Bryan, 29 November 2026: "Aura needs to be able to invoke herself. strategically. intelligently. thoughtfully. in an
organized way. and obviously get better at doing so"; "the ability to pause for a moment given she knows she has the
time, consult her wikipedia, the internet (if available), her own models. strategize. run calculations. use her
amplifiers ... any of her cognitive facilities ... and obviously not just for gameplay but across-the board"; "i dont
want this to just be 'do autonomous task'. aura needs to have PRESENCE"; "please dont hardcode these exact scenarios".

What something calls for is a concern: what she is thinking about or seeing, the sort of concern it is (a decision
left open, a surprise, a stall, something new), what she is doing, and how long she has for it. The task raises it
from its own signals; nothing here knows a task.

Her ways of addressing a concern are read off the build: every skill her capability engine holds, with what it says
it is for and the form its inputs take, and every way a part of her cognition registers here (``a_way_she_can``).
Which of them she turns to is itself a decision of her whole mind (core/cognition/a_decision_asked_of_her_mind.py).
Her sense of what each way is for, by meaning, speaks for one that plainly fits. The time she has counts against a way
that has more often than not taken longer. Her memory of what came of turning to each in concerns of that sort weighs
them. Left open by them all, she goes on as she is. Until 30 November 2026 her model named the way wherever they left it
open, and a skill her mind turned to was used only where her model agreed. It decides neither now.

A skill is used through her capability engine. It receives a typed argument
map from a caller or a projection declared by the skill's input schema. Effect
scope and destination authorization apply to that exact validated call.

What comes back goes to the task that raised the concern, as what she found; and the task says what came of it
(``came_of``), so she turns to what helps more, and less to what did not.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from core.cognition.what_each_input_is import InquiryScopeGap
    from core.conversation.our_shared_past import SharedPastScope
    from core.runtime.argument_types import OperationObservation
    from core.runtime.pending_arguments import PendingArguments

logger = logging.getLogger("Aura.Cognition.InvokingHerself")

_argument_schema_reads: ContextVar[dict[int, tuple[Any, Any, Any, Any]] | None] = ContextVar(
    "registered_argument_schema_reads", default=None,
)


@contextmanager
def share_registered_argument_schemas() -> Iterator[None]:
    """Share schema materialization during one pass over a user's request."""
    if _argument_schema_reads.get() is not None:
        yield
        return
    token = _argument_schema_reads.set({})
    try:
        yield
    finally:
        _argument_schema_reads.reset(token)


def registered_argument_schema(meta: Any) -> Any:
    reads = _argument_schema_reads.get()
    if reads is None:
        return getattr(meta, "schema_def", None)
    key = id(meta)
    model = getattr(meta, "input_model", None)
    override = getattr(meta, "schema_override", None)
    prior = reads.get(key)
    if prior is not None:
        previous_meta, previous_model, previous_override, schema = prior
        if previous_meta is meta and previous_model is model and previous_override is override:
            return schema
    schema = getattr(meta, "schema_def", None)
    reads[key] = (meta, model, override, schema)
    return schema


__all__ = ["KIND", "AWay", "Concern", "Invoked", "a_way_she_can", "bind_skill_arguments", "came_of", "came_to_before",
           "considered", "her_ways", "invoked"]

#: The kind of decision turning to a part of herself is, as her whole mind is asked it.
KIND = "what in her addresses what she is thinking about"
#: What a skill she turns to is asked for under: for somebody else, for her own ends or Bryan's, which his standing yes
#: is for, and for one act he confirmed. The last two are those core.executive.her_own_passes names, which a test holds
#: equal.
FOR_SOMEBODY_ELSE, WITH_HIS_YES, BY_HIS_WORD = "her_own_initiative", "her_with_his_yes", "her_with_his_word"
#: The most she does without asking him: all of it but what cannot be told.
UNASKED = "privileged_mutation"
#: The most a skill does where her mind turned to it as it turns to any way of hers: write what she makes. Past that it
#: has to be surer, and nothing it is given may be made up.
OF_HER_OWN = "read_write_artifacts"
#: Where how long each way took is kept, so the time she has can be weighed against it.
KEPT = "how-long-her-ways-take"
#: Where how likely she took a way to be done in time is kept beside whether it was, and how many of those are.
FORETOLD_KEPT, FORETOLD = "how-well-she-tells-how-long", 200


@dataclass(frozen=True)
class Concern:
    """What she is thinking about or seeing, in words; the sort of concern it is; what she is doing; where; and how many
    seconds she has for it."""

    what: str
    kind: str
    task: str = ""
    #: What is to be done, in its own words, where ``what`` holds more than that: what each way is for is held beside
    #: this. "" where it is all of ``what``.
    to_do: str = ""
    #: Which one of its sort she is doing, where there can be several at once. ``task`` is the sort, and what she learns
    #: is of the sort; what she has of this one, her plan and her place, is of this one alone.
    instance: str = ""
    situation: Mapping[str, Any] = field(default_factory=dict)
    has_s: float = 60.0
    #: Whether its words are somebody's, or hers to somebody. She thinks with them whole. Her log and her stream, which
    #: are kept and read outside the conversation, are told only what sort of concern it is.
    private: bool = False
    #: What it already holds in the form one of her engines takes, by the engine's name
    #: (core/cognition/worked_apart.py): given to it as it is, with no model asked to put it.
    problems: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: Whether it is for somebody other than Bryan. What she does for her own ends or his has his standing yes
    #: (core/executive/her_own_passes.py, HIS_YES_GRANT), and what somebody else asks of her does not.
    for_somebody_else: bool = False
    #: The most a skill turned to for it may do, by its effect scope (core/skills/action_scope.py), where it is held to
    #: less than she is. Empty, her Will and her permissions decide.
    no_more_than: str = ""
    #: Holds an act for Bryan to say yes or no to, where what raises the concern has a way to ask him: one that would go
    #: into a device or network she has not been let into (core/skills/where_it_goes.py), do more than ``no_more_than``,
    #: or do more than she does unasked. It is given the skill, every input of it, what it is for, the most this use of
    #: it does, and those places. What it gives back stands for the act, which has not been done. None where he is not
    #: asked of it, and it is refused.
    hold: Callable[[str, Mapping[str, Any], str, str, tuple[Any, ...]], Awaitable[Any]] | None = None
    #: Told of a skill as it is about to be used, by its name and the most this use of it does, so what raised the
    #: concern can keep that it was begun. Where this raises, the skill is not used.
    begins: Callable[[str, str], Awaitable[Any]] | None = None
    #: Typed inputs already held by the caller, keyed by capability identity.
    skill_arguments: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: An inquiry the caller has already identified for local lookup.
    inquiry: str = ""
    #: The admitted person's request, for native structural binding, when supplied by its owner.
    observed_request: str = ""
    #: What can be raised while a way is used that is no failing of the way's, and is for what raised the concern.
    let_out: tuple[type[Exception], ...] = ()


@dataclass(frozen=True)
class AWay:
    """A way she has of addressing a concern: what it is for, and how it is turned to. ``in_tasks``, where given, are
    the tasks it belongs to: a way of looking longer at a board is no way of hers outside one."""

    name: str
    what_for: str
    invoke: Callable[[Concern], Awaitable[Any]]
    in_tasks: frozenset[str] | None = None
    available: Callable[[Concern], bool] | None = None
    exact_input: bool = False
    input_form: type[BaseModel] | None = None
    backend: str = ""
    observed_inputs: bool = False
    of_a_whole_field: bool = False


@dataclass
class Invoked:
    """A way she turned to for a concern, what came back, how long it took, and the decision that chose it."""

    concern: Concern
    way: str
    found: Any
    took_s: float
    heard: Any
    #: Whether what it came to has been told. It is counted once.
    told: bool = field(default=False, repr=False)
    deferral: Mapping[str, Any] | None = None


_WAYS: dict[str, AWay] = {}
_UNDERTAKING_OUTCOMES: dict[tuple[str, str], dict[str, list[bool]]] = globals().get("_UNDERTAKING_OUTCOMES", {})


def outcomes_in_undertaking(task: str, instance: str) -> dict[str, list[bool]]:
    return {way: list(marks) for way, marks in _UNDERTAKING_OUTCOMES.get((task, instance), {}).items()}


def restore_undertaking_outcomes(task: str, instance: str, held: Mapping[str, Sequence[bool]]) -> None:
    if instance and held:
        _UNDERTAKING_OUTCOMES.setdefault((task, instance), {way: list(marks) for way, marks in held.items()})


def close_undertaking_outcomes(task: str, instance: str) -> None:
    _UNDERTAKING_OUTCOMES.pop((task, instance), None)


def a_way_she_can(name: str, what_for: str, *, in_tasks: tuple[str, ...] | None = None,
                  available: Callable[[Concern], bool] | None = None, exact_input: bool = False,
                  input_form: type[BaseModel] | None = None, backend: str = "", of_a_whole_field: bool = False,
                  ) -> Callable[[Callable[[Concern], Awaitable[Any]]], Callable[[Concern], Awaitable[Any]]]:
    """Register a way a part of her has of addressing a concern."""

    def register(invoke: Callable[[Concern], Awaitable[Any]]) -> Callable[[Concern], Awaitable[Any]]:
        _WAYS[name] = AWay(name, what_for, invoke, frozenset(in_tasks) if in_tasks is not None else None,
                          available, exact_input, input_form, backend, of_a_whole_field=of_a_whole_field)
        return invoke

    return register


def _engine() -> Any:
    from core.container import ServiceContainer

    return ServiceContainer.get("capability_engine", default=None)


def discoverable_skills(*, explicit: Iterable[str] = ()) -> Mapping[str, Any]:
    """Read the capability engine's discovery view; support providers with a plain skill registry."""
    engine = _engine()
    discover = getattr(engine, "discoverable_skills", None)
    if discover is not None:
        return discover(explicit=explicit)
    skills = getattr(engine, "skills", None)
    return skills if isinstance(skills, Mapping) else {}


def skills_ready_to_be_asked_for() -> dict[str, Any]:
    """Every skill a person's request can be turned to now: those she offers, that are switched on and say they can run."""
    from core.skills.catalog_policy import DESK_COMPANY_TOOLS, NOT_OFFERED_TO_A_TURN, READS_OF_HER_RUNTIME

    readiness = getattr(_engine(), "read_skill_availability", None)
    return {name: one for name, one in discoverable_skills().items()
            if name not in NOT_OFFERED_TO_A_TURN - DESK_COMPANY_TOOLS - READS_OF_HER_RUNTIME and getattr(one, "enabled", True)
            and (not callable(readiness) or readiness(name, one)[0] is True)}


def her_ways(concern: Concern, offered: tuple[AWay, ...] = ()) -> list[AWay]:
    """Every way she has of addressing ``concern``: those what she is doing offers for it, bound to what it holds now;
    those her cognition registered that belong to what she is doing; and every skill her capability engine holds and
    has enabled in the discovery view."""
    from core.cognition import her_ways_of_thinking  # noqa: F401 - read, it registers them
    from core.skills.action_scope import describe_operations

    ways = [*offered, *[w for w in _WAYS.values() if (w.in_tasks is None or concern.task in w.in_tasks)
                        and w.name not in {o.name for o in offered}]]
    known = {way.name for way in ways}
    observed_reads = []
    for name, meta in discoverable_skills(explicit=concern.skill_arguments).items():
        description = str(getattr(meta, "description", "") or "").strip()
        if (getattr(meta, "enabled", True) and description and name not in known
                and _can_stay_within(meta, _most_there_is(concern))):
            supplied = concern.skill_arguments.get(name)
            observed = None
            explanation = ""
            if supplied is None and concern.observed_request:
                observed, explanation = bind_observed_read_arguments(meta, concern.observed_request)
            actual = supplied if supplied is not None else observed
            if actual is not None:
                try:
                    schema = getattr(meta, "schema_def", None)
                    operations = describe_operations(schema) if isinstance(schema, Mapping) else {}
                    matching = [purpose for (field, value), purpose in operations.items()
                                if type(actual.get(field)) is str and actual[field] == value]
                    if matching:
                        description = " ".join(matching)
                except _UNTOLD as exc:
                    logger.info("could not read operation descriptions for %s: %s", name, exc)
            if observed is not None or explanation:
                observed_reads.append((name, meta, description, observed))
                continue
            ways.append(AWay(str(name), description, _a_skill(str(name)),
                             available=lambda query, name=str(name), meta=meta: _bound_skill(name, meta, query) is not None))
    if len(observed_reads) == 1:
        name, meta, description, params = observed_reads[0]
        if params is not None:
            ways.append(AWay(name, description, _a_skill(name), observed_inputs=True,
                             available=lambda query: _bound_skill(name, meta, query) is not None))
    return ways


def _most_there_is(concern: Concern) -> str:
    """The most a skill may do for a concern: anything, where Bryan can be asked of what is beyond it."""
    return "" if concern.hold is not None else concern.no_more_than


def _can_stay_within(meta: Any, most: str) -> bool:
    """Whether a skill has something it does that is within ``most``. One that cannot be told is not."""
    if not most:
        return True
    from core.skills.action_scope import resolve_skill_target, skill_has_action_within

    try:
        return skill_has_action_within(resolve_skill_target(meta), str(getattr(meta, "effect_scope", "") or "unknown"), most)
    except _UNTOLD as why:
        logger.info("what a skill may do could not be told, so it is not turned to: %s", type(why).__name__)
        return False


def _stays_within(meta: Any, params: Mapping[str, Any], most: str) -> bool:
    """Whether this use of a skill is within ``most``. One that cannot be told is not."""
    if not most:
        return True
    from core.skills.action_scope import action_within_scope, declared_action_name, resolve_skill_target

    try:
        target = resolve_skill_target(meta)
        return action_within_scope(target, declared_action_name(target, dict(params)),
                                   str(getattr(meta, "effect_scope", "") or "unknown"), most, arguments=params)
    except _UNTOLD as why:
        logger.info("what a use of a skill would do could not be told, so it is refused: %s", type(why).__name__)
        return False


def _does(meta: Any, params: Mapping[str, Any]) -> str:
    """The most this use of a skill does, by its effect scope; "unknown" where that cannot be told."""
    from core.skills.action_scope import action_effect_scope, declared_action_name, resolve_skill_target

    try:
        target = resolve_skill_target(meta)
        return str(action_effect_scope(target, declared_action_name(target, dict(params)),
                                       str(getattr(meta, "effect_scope", "") or "unknown"),
                                       arguments=params) or "unknown")
    except _UNTOLD:
        return "unknown"


_UNTOLD = (AttributeError, ImportError, KeyError, TypeError, ValueError)


def form_of(meta: Any, *, load_class: bool = True) -> type[BaseModel] | None:
    """Read the skill's input model, loading its implementation only when requested."""
    for owner in (meta, getattr(meta, "instance", None), getattr(meta, "skill_class", None)):
        model = getattr(owner, "input_model", None)
        if isinstance(model, type) and issubclass(model, BaseModel):
            return model
    if not load_class:
        return None
    model = getattr(_the_class(meta), "input_model", None)
    return model if isinstance(model, type) and issubclass(model, BaseModel) else None


def result_form_of(meta: Any) -> type[BaseModel] | None:
    """Find the validator behind a capability's declared result."""
    for owner, field in ((meta, "output_model"), (getattr(meta, "instance", None), "result_model"),
                         (getattr(meta, "skill_class", None), "result_model")):
        model = getattr(owner, field, None)
        if isinstance(model, type) and issubclass(model, BaseModel):
            return model
    model = getattr(_the_class(meta), "result_model", None)
    return model if isinstance(model, type) and issubclass(model, BaseModel) else None


def _bound_skill(name: str, meta: Any, concern: Concern) -> dict[str, Any] | None:
    return _inspect_skill_call(name, meta, concern)[0]


def _inspect_skill_call(name: str, meta: Any, concern: Concern) -> tuple[dict[str, Any] | None, str, str]:
    """Use the same admission evidence when offering a call and explaining a refusal."""
    read_availability = getattr(_engine(), "read_skill_availability", None)
    if callable(read_availability):
        usable, reason = read_availability(name, meta)
        if usable is not True:
            return None, "unavailable", reason or "readiness could not be established for this registration"
    supplied = concern.skill_arguments.get(name)
    if supplied is None and concern.observed_request:
        params, detail = bind_observed_read_arguments(meta, concern.observed_request)
        if params is not None or detail:
            return params, "failed" if params is None else "", detail
    params, detail = _validated_skill_arguments(meta, given=supplied, inquiry=concern.inquiry)
    if params is None:
        return None, "failed", detail
    if not _stays_within(meta, params, OF_HER_OWN) and (supplied is None or set(concern.skill_arguments) != {name}):
        return None, "unbound_effect", "The effect needs one exact capability call in the undertaking."
    return params, "", ""


def bind_skill_arguments(
    meta: Any, *, given: Mapping[str, Any] | None = None, inquiry: str = "",
) -> dict[str, Any] | None:
    """Resolve only declared arguments with a caller-owned source."""
    return _validated_skill_arguments(meta, given=given, inquiry=inquiry)[0]


def has_registered_source_inquiry(request: str) -> bool:
    """Whether the request already belongs to a registered source's read lane."""
    from core.cognition.located_arguments import names_caller_collection

    for meta in discoverable_skills().values():
        fields = registered_argument_schema(meta)
        properties = fields.get("properties") if isinstance(fields, Mapping) else None
        if not isinstance(properties, Mapping):
            continue
        if any(isinstance(field, Mapping) and {"auraRecentCollection", "auraOwnedCollectionQuery"} & field.keys()
               for field in properties.values()):
            form = form_of(meta)
            if form is not None and names_caller_collection(form, request):
                return True
        if not any(
            isinstance(field, Mapping) and ("auraInquirySource" in field or "auraOptionalInquirySource" in field)
            for field in properties.values()
        ):
            continue
        bound, detail = bind_observed_read_arguments(meta, request)
        if bound is not None or detail:
            return True
    return False


def bind_observed_read_arguments(meta: Any, request: str) -> tuple[dict[str, Any] | None, str]:
    arguments, gap = observe_read_arguments(meta, request)
    return arguments, gap if isinstance(gap, str) else gap.question


def foreground_readings(
    request: str, *, required_skill: str = "", allow_default_source: bool = True,
) -> Iterator[tuple[str, Any, dict[str, Any] | None, str | InquiryScopeGap | PendingArguments]]:
    """Read all admitted declarations, including the caller's requested registration."""
    from core.cognition.what_each_input_is import share_held_observations
    from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN

    registrations = discoverable_skills(explicit=(required_skill,)) if required_skill else discoverable_skills()
    with share_registered_argument_schemas(), share_held_observations():
        for name, registration in registrations.items():
            if name in NOT_OFFERED_TO_A_TURN:
                continue
            bound, gap = observe_read_arguments(registration, request, allow_default_source=allow_default_source)
            if bound is not None or gap:
                yield name, registration, bound, gap


def document_read_arguments(utterance: str, address: str) -> dict[str, Any] | None:
    """Keep document prefetch inside the requested HTTP operation."""
    from core.cognition.operation_observations import read_operation_observation
    from core.cognition.what_each_input_is import (
        _operation_mentions,
        bind_exact_operation_request,
        held_in,
        literals_under_denial,
    )
    from core.runtime.argument_types import ArgumentRole, operation_argument_contracts
    from core.skills.http_request import READ_METHODS, HttpRequestInput
    from core.language.what_she_is_asked_to_do import the_verbs_asked_of_her

    if address in literals_under_denial(utterance):
        return None
    property_read = read_operation_observation(
        HttpRequestInput, utterance, selector="method", eligible={method.lower() for method in READ_METHODS},
    )
    if property_read is not None:
        return None
    operations = operation_argument_contracts(HttpRequestInput, "method")
    mentioned = _operation_mentions(utterance, HttpRequestInput.model_fields["method"], operations)
    if mentioned.has_name and (mentioned.conflicted or mentioned.choice != "GET"):
        return None
    proof, gap = bind_exact_operation_request(
        HttpRequestInput, utterance, eligible={"get"}, admit_declared_default=not mentioned.has_name,
    )
    if proof is not None and proof.given.get("url") == address:
        return {"method": "GET", **proof.given}
    actions = the_verbs_asked_of_her(utterance)
    if mentioned.has_name or (actions and actions[0] == HttpRequestInput.direct_default_predicate):
        return None
    if gap:
        roles = {role.label for name, field in HttpRequestInput.model_fields.items() if name != "method"
                 for role in field.metadata if isinstance(role, ArgumentRole)}
        if any(part.role_label in roles for part in held_in(utterance)):
            return None
    return {"url": address, "method": "GET"}


def observe_read_arguments(
    meta: Any, request: str, *, include_inquiry_defaults: bool = True,
    allow_default_source: bool = True, inquiry_scope: SharedPastScope | None = None,
) -> tuple[dict[str, Any] | None, str | InquiryScopeGap | PendingArguments]:
    """Admit a declared read operation whose arguments are all owned by this request."""
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target, within_scope

    if not request or len(request) > 4096 or not getattr(meta, "enabled", True):
        return None, ""
    schema = registered_argument_schema(meta)
    source_contract = operation_contract = not isinstance(schema, Mapping)
    optional_source_contract = False
    if isinstance(schema, Mapping):
        fields = schema.get("properties")
        if not isinstance(fields, Mapping):
            return None, ""
        properties = [field for field in fields.values() if isinstance(field, Mapping)]
        source_contract = any("auraInquirySource" in field for field in properties)
        optional_source_contract = any("auraOptionalInquirySource" in field for field in properties)
        operation_contract = schema.get("auraForegroundOperationBinding") is True or any(
            "auraOperationField" in field or "auraOperationObservations" in field for field in properties
        )
        if not (source_contract or operation_contract or optional_source_contract):
            return None, ""
    # Do not reinterpret carried material as part of the command. Keep inline
    # quoted arguments intact so the binder retains their original custody.
    if markdown_fences(request) or extract_supplied_material(request).has_material:
        return None, ""
    if optional_source_contract:
        from core.cognition.what_each_input_is import inquiry_scope_gap

        if detail := inquiry_scope_gap(request):
            return None, detail
    target = resolve_skill_target(meta)
    registration_name = getattr(meta, "name", None)
    owns_inquiry = getattr(target, "inquiry_registration", registration_name) == registration_name
    if ((source_contract or optional_source_contract) and owns_inquiry
            and callable(getattr(target, "inquiry_sources", None)) and _can_stay_within(meta, "read_only")):
        from core.cognition.inquiry_sources import bind_registered_inquiry_arguments

        form = form_of(meta)
        args, detail = bind_registered_inquiry_arguments(
            target, form, request, allow_default_source=allow_default_source, scope=inquiry_scope,
        ) if form is not None else (None, "")
        if args is not None:
            return _validate_bound_read(meta, args, include_defaults=include_inquiry_defaults)
        if detail:
            return None, detail
    if not operation_contract:
        return None, ""
    scopes = frozenset(scope for scope in declared_action_scopes(target).values() if within_scope(scope, "read_only"))
    pending: list[PendingArguments] = []
    args, detail = _bind_scoped_operation_arguments(meta, target, request, scopes, on_pending=pending.append)
    return args, pending[0] if len(pending) == 1 else detail


def bind_scoped_operation_arguments(
    meta: Any, request: str, *, scopes: frozenset[str], on_pending: Callable[[PendingArguments], None] | None = None,
    on_observation: Callable[[OperationObservation], None] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Prove one invocation within the caller's admitted effect family."""
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.action_scope import resolve_skill_target

    if (not request or len(request) > 4096 or not getattr(meta, "enabled", True)
            or markdown_fences(request) or extract_supplied_material(request).has_material):
        return None, ""
    return _bind_scoped_operation_arguments(
        meta, resolve_skill_target(meta), request, scopes, on_pending=on_pending, on_observation=on_observation,
    )



def bind_registered_command(
    meta: Any, request: str, *, on_pending: Callable[[PendingArguments], None] | None = None,
) -> tuple[dict[str, Any] | None, str, str]:
    """Resolve declared commands against the capabilities' current inventories."""
    from core.cognition.what_each_input_is import bind_named_command
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.structured_input import extract_supplied_material

    if not request or len(request) > 4096 or not getattr(meta, "enabled", True):
        return None, "", ""
    schema = registered_argument_schema(meta)
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping):
        return None, "", ""
    command_declared = any(isinstance(value, Mapping) and "auraCommandOperand" in value for value in properties.values())
    identity_declared = any(isinstance(value, Mapping) and "auraNamedOperation" in value for value in properties.values())
    if not (command_declared or identity_declared):
        return None, "", ""
    if markdown_fences(request) or extract_supplied_material(request).has_material:
        return None, "", ""
    target = getattr(meta, "skill_class", None) or getattr(meta, "instance", None) or _the_class(meta)
    resolve = getattr(target, "resolve_command_operand", None)
    form = form_of(meta)
    if not callable(resolve) or form is None:
        return None, "", ""
    verify_description = getattr(target, "verify_command_operand_description", None)
    supplied, operation, gap = (bind_named_command(
        form, request, resolve, on_pending=on_pending,
        verify_description=verify_description if callable(verify_description) else None)
                                if command_declared else (None, "", ""))
    if not operation and identity_declared:
        from core.cognition.located_arguments import read_named_operation

        supplied, operation, gap = read_named_operation(form, request, resolve)
    if supplied is None:
        return None, operation, gap
    validated, detail = _validated_skill_arguments(meta, given=supplied, inquiry="")
    return validated, operation, detail



def bind_registered_located_action(
    meta: Any, request: str,
) -> tuple[dict[str, Any] | None, str, PendingArguments | None]:
    """Read explicitly scoped operands from one registered capability."""
    from core.cognition.located_arguments import read_audience_gap, read_located_action
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.argument_types import LocatedAction
    from core.runtime.structured_input import extract_supplied_material
    from core.skills.action_scope import (
        action_field_and_default,
        declared_action_name,
        resolve_skill_target,
    )

    schema = registered_argument_schema(meta)
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping) or not any(
        isinstance(field, Mapping) and {"auraLocatedAction", "auraDeliveryAudience",
                                        "auraRecentCollection", "auraOwnedCollectionQuery",
                                        "auraScheduledDelivery"} & field.keys()
        for field in properties.values()
    ):
        return None, "", None
    if markdown_fences(request) or extract_supplied_material(request).has_material:
        return None, "", None
    form = form_of(meta)
    if form is None:
        return None, "", None
    target = resolve_skill_target(meta)
    selector, _ = action_field_and_default(target)
    args, operation, pending = read_located_action(form, request)
    if args is None:
        if pending is None:
            pending = read_audience_gap(form, request)
        if pending is not None and selector and selector not in pending.missing:
            observed = {selector: pending.operation} | pending.observed
            if declared_action_name(target, observed) == pending.operation:
                pending = replace(pending, observed=observed)
        return None, operation or (pending.operation if pending is not None else ""), pending

    if selector and selector in args:
        return None, "", None
    if selector:
        args = args | {selector: operation}
    else:
        declared = {item.operation for field in form.model_fields.values() for item in field.metadata
                    if isinstance(item, LocatedAction)}
        if getattr(target, "input_model", None) is not form or declared != {operation}:
            return None, "", None
    validated, _ = _validated_skill_arguments(meta, given=args, inquiry="")
    return (validated, operation, None) if validated is not None else (None, "", None)

def bind_registered_literal_action(
    meta: Any, request: str, *, on_pending: Callable[[PendingArguments], None] | None = None,
    on_artifact_medium: Callable[[str, str, dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any] | None, str, str]:
    """Read a capability's literal delivery contract without running it."""
    from core.cognition.what_each_input_is import bind_exact_literal_action, has_argument_literal
    from core.conversation.request_coverage import markdown_fences
    from core.runtime.argument_types import ArgumentType
    from core.runtime.structured_input import extract_supplied_material

    if not request or len(request) > 4096 or not getattr(meta, "enabled", True):
        return None, "", ""
    schema = registered_argument_schema(meta)
    properties = schema.get("properties") if isinstance(schema, Mapping) else None
    if not isinstance(properties, Mapping) or not any(
        isinstance(value, Mapping) and "auraLiteralAction" in value for value in properties.values()
    ):
        return None, "", ""
    if markdown_fences(request) or extract_supplied_material(request).has_material:
        return None, "", ""
    form = form_of(meta)
    if form is None:
        return None, "", ""
    accepts_unquoted = getattr(form, "literal_content_question", "") or any(
        isinstance(value, Mapping) and "auraArtifactSubject" in value for value in properties.values()
    )
    if not accepts_unquoted and not has_argument_literal(request, ArgumentType.QUOTED_TEXT):
        return None, "", ""
    arguments, operation, gap = bind_exact_literal_action(
        form, request, on_pending=on_pending, on_artifact_medium=on_artifact_medium,
    )
    if arguments is None:
        return None, operation, gap
    result, detail = _validated_skill_arguments(meta, given=arguments, inquiry="")
    if result is not None and callable(check := getattr(form, "literal_action_gap", None)):
        detail = check(result)
        if detail:
            return None, operation, detail
    return result, operation, detail

def _bind_scoped_operation_arguments(
    meta: Any, target: Any, request: str, scopes: frozenset[str], *,
    on_pending: Callable[[PendingArguments], None] | None = None,
    on_observation: Callable[[OperationObservation], None] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    from core.cognition.operation_observations import read_operation_observation
    from core.cognition.what_each_input_is import bind_exact_operation_request
    from core.runtime.pending_arguments import PendingArguments
    from core.skills.action_scope import (
        action_field_and_default,
        declared_action_name,
        declared_action_scopes,
    )

    declared = declared_action_scopes(target)
    admitted = {operation for operation, scope in declared.items() if scope in scopes}
    if not admitted:
        return None, ""
    form = form_of(meta)
    if form is None:
        return None, ""
    selector, _ = action_field_and_default(target)
    read_operations = {action for action in admitted if declared[action] in {"read_only", "pure_compute"}}
    observation = read_operation_observation(form, request, selector=selector, eligible=read_operations) if selector else None
    detail = ""
    if observation is not None:
        rules, observed = observation
        if observed is None:
            label = rules[0].label
            return None, f"Aura could identify the requested {label} but could not establish how to observe it."
        rule, = rules
        if on_observation is not None:
            on_observation(rule)
        if isinstance(observed, PendingArguments):
            if on_pending is not None:
                on_pending(observed)
            return None, observed.question
    else:
        observed, detail = bind_exact_operation_request(
            form, request, eligible=admitted, action_selector=selector or None, on_pending=on_pending,
        )
    if observed is None:
        return None, detail
    execution_args = getattr(form, "bound_execution_arguments", None)
    args = execution_args(request, observed) if callable(execution_args) else observed.given
    if args is None:
        return None, "The observed arguments do not establish a complete execution contract"
    bound, detail = _validated_skill_arguments(meta, given=args, inquiry="")
    if bound is None:
        return None, detail
    if declared_action_name(target, bound) not in admitted:
        return None, "The validated operation exceeds the caller's admitted scope"
    return bound, ""


def _validate_bound_read(
    meta: Any, arguments: Mapping[str, Any], *, include_defaults: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    bound, detail = _validated_skill_arguments(meta, given=arguments, inquiry="")
    if bound is None or not _stays_within(meta, bound, "read_only"):
        return None, detail or "The validated operation exceeds the read scope"
    return bound if include_defaults else {key: bound[key] for key in arguments if key in bound}, ""


def _validated_skill_arguments(
    meta: Any, *, given: Mapping[str, Any] | None, inquiry: str,
) -> tuple[dict[str, Any] | None, str]:
    form = form_of(meta)
    if form is None:
        schema = getattr(meta, "schema_def", {})
        no_inputs = (
            getattr(meta, "declares_its_arguments", False)
            and schema.get("type") == "object" and schema.get("additionalProperties") is False
            and not schema.get("properties") and not schema.get("required")
            and not set(schema) - {"type", "title", "description", "properties", "required", "additionalProperties"}
        )
        return ({}, "") if no_inputs and not given else (None, "this registration has no usable input contract")
    if given is not None:
        values = dict(given)
    elif not form.model_fields:
        values = {}
    else:
        values = _project_inquiry(form, meta, inquiry)
        if values is None:
            return None, "the request has no supplied values for this input contract"
    try:
        bound = form.model_validate(values, strict=True, extra="forbid", by_alias=True, by_name=True).model_dump()
    except ValidationError as exc:
        # Record schema paths and validator codes only. Input values and custom
        # validator messages can contain private material from the request.
        entries = exc.errors(include_url=False, include_input=False, include_context=False)
        errors = ", ".join(f"{'.'.join(map(str, error['loc'])) or 'arguments'} ({error['type']})" for error in entries[:6])
        return None, f"the input contract rejected {errors}"
    if given is None and values and not _stays_within(meta, bound, "read_only"):
        return None, "which action may use these observations is outside the read-only scope"
    return bound, ""


def _project_inquiry(form: type[BaseModel], meta: Any, inquiry: str) -> dict[str, str] | None:
    if not inquiry.strip() or getattr(meta, "effect_scope", "") != "read_only":
        return None
    fields = [name for name, info in form.model_fields.items()
              if isinstance(info.json_schema_extra, dict) and info.json_schema_extra.get("aura_evidence") == "local_inquiry"]
    if len(fields) != 1:
        return None
    return {fields[0]: inquiry}


def _a_skill(name: str) -> Callable[[Concern], Awaitable[Any]]:
    async def use(concern: Concern) -> Any:
        from core.skills.where_it_goes import new_to_her, places_of

        engine = _engine()
        meta = engine.skills.get(name) if engine is not None else None
        if meta is None or not getattr(meta, "enabled", True):
            return None
        params, cause, detail = await asyncio.to_thread(_inspect_skill_call, name, meta, concern)
        if params is None:
            from core.conversation.failure_context import record_capability_failure

            record_capability_failure(name, intent=concern.to_do or concern.kind, cause=cause, detail=detail)
            logger.info("%s was not used for %s: %s", name, concern.kind, cause)
            return None
        into = await new_to_her(await places_of(_its_class(meta), params))
        if into or not _stays_within(meta, params, concern.no_more_than or (UNASKED if concern.hold is not None else "")):
            if concern.hold is not None:
                return await concern.hold(name, params, str(meta.description or ""), _does(meta, params), into)
            logger.info("%s was not used for %s: %s", name, concern.kind, "it would go into somewhere she has not been let into"
                        if into else "it would do more than it may")
            return None
        if concern.begins is not None:
            await concern.begins(name, _does(meta, params))
        return await _used(name, meta, params, origin=FOR_SOMEBODY_ELSE if concern.for_somebody_else else WITH_HIS_YES,
                           no_more_than=concern.no_more_than, toward=concern.what[:300])

    return use


async def _used(name: str, meta: Any, params: Mapping[str, Any], *, origin: str, no_more_than: str, toward: str,
                inquiry_source: str = "") -> Any:
    """One use of a skill, through her capability engine, where her Will, her permissions and the grants decide."""
    from core.skills.where_it_goes import as_found, goes_into

    engine = _engine()
    if engine is None or engine.skills.get(name) is not meta:
        logger.info("%s was not used because its registration changed", name)
        return {"ok": False, "input_dispatched": False, "error": "the capability registration changed"}
    context = {"origin": origin, "source": "invoking_herself", "objective": toward}
    if no_more_than:
        context["authorised_effect_scope"] = no_more_than
    if inquiry_source:
        from core.cognition.registered_inquiries import inquiry_publication_days

        if days := await asyncio.to_thread(inquiry_publication_days, meta, inquiry_source, params):
            context["recent_days"] = days
        context.update(evidence_only=True, supporting_evidence_read=True, required_inquiry_source=inquiry_source,
                       read_result_pages=inquiry_source == "public_web")
    with as_found(name, goes_into(_its_class(meta), params)):
        return await engine.execute(name, dict(params), context)


async def execute_work_inquiry(name: str, meta: Any, source: str, args: Mapping[str, Any], *, objective: str) -> Any:
    """Use an owner-admitted inquiry with the permission of its exact read."""
    from core.skills.where_it_goes import new_to_her, places_of

    if not getattr(meta, "enabled", True) or not _stays_within(meta, args, "read_only"):
        return {"ok": False, "error": "The source is no longer registered for this read."}
    if await new_to_her(await places_of(_its_class(meta), args)):
        return {"ok": False, "error": "The requested source needs separate destination approval."}
    return await _used(name, meta, args, origin=WITH_HIS_YES, no_more_than="read_only", toward=objective[:300],
                       inquiry_source=source)


async def do_as_held(skill: str, params: Mapping[str, Any], *, no_more_than: str, into: tuple[Any, ...] = ()) -> Any:
    """A use of a skill he confirmed, with every input as he was shown it. Refuse if the skill is unavailable,
    where this use of it would do more than he was shown, as it can where its code has changed since, or where it would
    go into somewhere he was not shown, as the same address can be on another network."""
    from core.skills.where_it_goes import by_his_word, new_to_her, places_of

    engine = _engine()
    skills = getattr(engine, "skills", None) if engine is not None else None
    meta = skills.get(skill) if isinstance(skills, Mapping) else None
    if meta is None or not getattr(meta, "enabled", True) or not no_more_than or (
            no_more_than != "unknown" and not _stays_within(meta, params, no_more_than)):
        logger.info("%s is not used as it was held: it is not hers to use now, or would do more than was shown", skill)
        return {"ok": False, "input_dispatched": False, "error": "the approved capability scope changed"}
    if set(await new_to_her(await places_of(_its_class(meta), params))) - set(into):
        logger.info("%s is not used as it was held: it would go into somewhere that was not shown", skill)
        return {"ok": False, "input_dispatched": False, "error": "the approved destination changed"}
    with by_his_word(skill):
        return await _used(skill, meta, params, origin=BY_HIS_WORD, no_more_than=no_more_than, toward="an act he confirmed")


def what_a_use_does(skill: str, params: Mapping[str, Any] | None) -> str:
    """The most a use of a skill of hers does with what it was given, by its effect scope. Where what it was given is not
    known, the most the skill does at all. "unknown" where it is none of hers or that cannot be told."""
    engine = _engine()
    skills = getattr(engine, "skills", None) if engine is not None else None
    meta = skills.get(skill) if isinstance(skills, Mapping) else None
    if meta is None:
        return "unknown"
    return str(getattr(meta, "effect_scope", "") or "unknown") if params is None else _does(meta, params)


def _its_class(meta: Any) -> Any:
    """What a skill declares of itself, by its class where that can be found."""
    from core.skills.action_scope import resolve_skill_target

    try:
        return resolve_skill_target(meta)
    except _UNTOLD as why:
        logger.info("a skill's class could not be found: %s", type(why).__name__)
        return meta


def _the_class(meta: Any) -> Any:
    """A skill's class, by the module and name it was registered under, where the registry has not loaded it yet."""
    import importlib

    module_path, class_name = str(getattr(meta, "module_path", "") or ""), str(getattr(meta, "class_name", "") or "")
    if not module_path or not class_name:
        return None
    try:
        return getattr(importlib.import_module(module_path), class_name, None)
    # not a failure: a skill whose class cannot be loaded here is used with no form, as the engine allows.
    except (ImportError, AttributeError, ValueError):
        return None


def done_by(took: Sequence[tuple[float, bool]], has_s: float) -> float:
    """The share that are done within ``has_s`` seconds, where some were cut off before they were (Kaplan and Meier).

    ``took`` is each time, and whether it was done then or only cut off. One cut off after ten seconds takes longer than
    ten, and says nothing of fifteen. Where none was cut off it is the share that were done by then.
    """
    still_going = 1.0
    for at in sorted({seconds for seconds, done in took if done and seconds <= has_s}):
        going_then = sum(seconds >= at for seconds, _done in took)
        still_going *= 1.0 - sum(done and seconds == at for seconds, done in took) / going_then
    return 1.0 - still_going


def times_taken() -> dict[str, list[tuple[float, bool]]]:
    """How long each way has taken her, in seconds, and whether it was done then or cut off, the latest last."""
    from core.runtime.what_she_learned import recall

    # Kept as its seconds alone, before whether it was done was kept with them.
    return {str(way): [(float(one[0]), bool(one[1])) if isinstance(one, (list, tuple)) else (float(one), True) for one in kept or ()]
            for way, kept in (recall(KEPT) or {}).items()}


def _chance_in_time(
    way: str, has_s: float, *, history: Mapping[str, Sequence[tuple[float, bool]]] | None = None,
) -> float | None:
    """How likely ``way`` is to be done in ``has_s`` seconds, by the times it has taken her that say anything of that:
    (the share done by then, of so many times, + 1) / (times + 2), so a few say little. One cut off sooner says nothing
    of it. None where none says anything.

    Until 29 November 2026 one cut off was counted as done when it was. A way that never came back in ten seconds was
    then taken to come back in eleven.
    """
    took = (times_taken() if history is None else history).get(way) or []
    say = sum(done or seconds >= has_s for seconds, done in took)
    return (done_by(took, has_s) * say + 1.0) / (say + 2.0) if say else None


def _note_took(way: str, seconds: float, *, done: bool) -> None:
    from core.runtime.what_she_learned import change

    def noted(record: dict[str, Any]) -> dict[str, Any]:
        record[way] = [*list(record.get(way) or [])[-19:], [round(float(seconds), 2), int(done)]]
        return record

    change(KEPT, noted)


def _note_foretold(chance: float | None, in_time: bool) -> None:
    """How likely she took a way to be done in the time she had, and whether it was."""
    if chance is None:
        return
    from core.runtime.what_she_learned import change

    def noted(record: dict[str, Any]) -> dict[str, Any]:
        record["told"] = [*list(record.get("told") or [])[-(FORETOLD - 1):], [round(chance, 4), int(in_time)]]
        return record

    change(FORETOLD_KEPT, noted)


def _note_timing(way: str, seconds: float, chance: float | None, *, done: bool) -> None:
    _note_took(way, seconds, done=done)
    _note_foretold(chance, done)


def how_far_off_she_tells_time() -> float | None:
    """How far what she took to be the chance of a way being done in time was from whether it was: the mean square (Brier)
    of the last FORETOLD. Saying one in two every time comes to 0.25. None before any was told."""
    from core.runtime.what_she_learned import recall

    told = [(float(chance), int(came)) for chance, came in ((recall(FORETOLD_KEPT) or {}).get("told") or [])]
    return sum((chance - came) ** 2 for chance, came in told) / len(told) if told else None


def _ways_that_came_to_it() -> float | None:
    """The share of the times she turned to a part of herself that it came to what was needed; None where she has not."""
    from core.runtime.what_she_learned import recall

    marks = [int(mark) for of_task in (recall(CAME_TO) or {}).values() if isinstance(of_task, Mapping)
             for kept in of_task.values() for mark in kept or ()]
    return sum(marks) / len(marks) if marks else None


def declare_what_she_does_faculties(registry: Any) -> None:
    """Declare turning to the parts of herself, and what she does on her own time, as faculties she can see and score:
    each by what came of it, and unknown where nothing has."""
    from core.agency.where_she_falls_short import expected_nearer, got_somewhere, short_in_nothing
    from core.metacognition.faculty_model import Faculty, ImprovementMetric

    registry.declare(Faculty(
        faculty_id="turning_to_herself",
        description="Turning to whichever part of herself addresses what she is thinking about, and knowing how long it takes.",
        owner="core.cognition.invoking_herself",
        gates=("reasoning",),
        metrics=(
            ImprovementMetric(metric_id="ways_that_came_to_it", unit="", direction="higher_is_better",
                              probe=_ways_that_came_to_it, floor=0.0, target=1.0, ceiling=1.0, weight=2.0,
                              description="Share of the times she turned to a part of herself that it came to what was needed."),
            ImprovementMetric(metric_id="how_far_off_she_tells_time", unit="", direction="lower_is_better",
                              probe=how_far_off_she_tells_time, floor=0.25, target=0.125, ceiling=0.0, weight=1.0,
                              description="Mean square between the chance she gave a way of being done in time and whether it "
                                          "was. Saying one in two each time comes to 0.25."),
        )))
    registry.declare(Faculty(
        faculty_id="acting_on_her_own_time",
        description="What she chooses to do on her own time: how far it gets, and how well she knows what will come of it.",
        owner="core.agency.what_she_does_next",
        metrics=(
            ImprovementMetric(metric_id="acts_that_got_somewhere", unit="", direction="higher_is_better", probe=got_somewhere,
                              floor=0.0, target=1.0, ceiling=1.0, weight=2.0,
                              description="Share of her acts that got anywhere, of those that say."),
            # As she finds them to set out to better them (core/agency/bettering_herself.py).
            ImprovementMetric(metric_id="sorts_of_act_short_in_nothing", unit="", direction="higher_is_better",
                              probe=short_in_nothing, floor=0.0, target=1.0, ceiling=1.0, weight=2.0,
                              description="Share of the sorts of act she does that fall short in no way that is measured."),
            ImprovementMetric(metric_id="expected_nearer_than_the_average", unit="", direction="higher_is_better",
                              probe=expected_nearer, floor=0.0, target=0.5, ceiling=1.0, weight=1.0,
                              description="Share of her acts whose outcome her expectation was nearer than the average of their "
                                          "sort till then. At a half, she expects no better than that average does."),
        )))


def _asked_of(concern: Concern, ways: list[AWay], purposes: Mapping[str, str] | None = None, *,
              timing_history: Mapping[str, Sequence[tuple[float, bool]]] | None = None) -> Any:
    from core.cognition.a_decision_asked_of_her_mind import Asked

    return Asked(kind=KIND, options=tuple(w.name for w in ways), key=f"{concern.task}|{concern.kind}",
                 situation={"task": concern.task, "instance": concern.instance, "concern": concern.kind, "what": concern.what,
                            "to_do": concern.to_do or concern.what,
                            "has_s": concern.has_s, "ways": dict(purposes) if purposes is not None else {w.name: w.what_for for w in ways},
                            "timing_history": timing_history,
                            "undertaking_outcomes": outcomes_in_undertaking(concern.task, concern.instance),
                            "bound_calls": tuple(w.name for w in ways if w.name in concern.skill_arguments),
                            "exact_problems": tuple(w.name for w in ways if w.exact_input),
                            "observed_calls": tuple(w.name for w in ways if w.observed_inputs)},
                 within_s=max(1.0, concern.has_s), asks_her_sources=False)


def available_ways(concern: Concern, offered: tuple[AWay, ...] = ()) -> tuple[list[AWay], dict[str, str]]:
    """Executable ways, and the full reference set for judging semantic fit."""
    catalog = her_ways(concern, offered)
    ready = []
    for way in catalog:
        try:
            if way.available is None or way.available(concern):
                ready.append(way)
        except (AttributeError, ImportError, OSError, RuntimeError, LookupError, TypeError, ValueError) as exc:
            from core.runtime.errors import record_degradation

            record_degradation(
                "invoking_herself.availability",
                exc,
                severity="warning",
                action="kept the other ways after an availability check failed",
                enforce_failure_policy=False,
                extra={"way": way.name},
            )
    return ready, {way.name: way.what_for for way in catalog}


async def considered(concern: Concern, offered: tuple[AWay, ...] = (), *,
                     leaving_out: frozenset[str] = frozenset()) -> tuple[AWay | None, Any]:
    """Which of her ways her whole mind turns to for ``concern``, and what it heard; no way where it leaves it open,
    and she goes on as she is. ``leaving_out`` are those already turned to for it, to no end."""
    from core.cognition.a_decision_asked_of_her_mind import ask_her_mind
    from core.cognition.which_way_goes_first import made_for_it

    def prepare() -> tuple[list[AWay], dict[str, str], dict[str, list[tuple[float, bool]]]]:
        ready, purposes = available_ways(concern, offered)
        ways = made_for_it([way for way in ready if way.name not in leaving_out])
        if concern.skill_arguments:
            # One undertaking step owns one call. Another ready capability
            # cannot replace it, and competing bindings need another step.
            supplied = set(concern.skill_arguments)
            ways = [way for way in ways if supplied == {way.name}]
        if not ways:
            return ways, purposes, {}
        try:
            return ways, purposes, times_taken()
        except (OSError, TypeError, ValueError, IndexError) as exc:
            logger.warning("Could not read faculty timing history: %s", type(exc).__name__)
            return ways, purposes, {}

    ways, purposes, history = await asyncio.to_thread(prepare)
    if not ways:
        return None, None
    heard = await ask_her_mind(_asked_of(concern, ways, purposes, timing_history=history))
    chosen = next((w for w in ways if w.name == heard.chosen), None)
    return chosen, heard


async def invoked(concern: Concern, *, offered: tuple[AWay, ...] = (), say: Callable[[str], Any] | None = None,
                  leaving_out: frozenset[str] = frozenset()) -> Invoked | None:
    """``concern`` considered by her whole mind, and the way it turns to used within the time she has: what came of
    it, for the task to take up and to say what it came to. None where she goes on as she is, or nothing came back."""
    from core.cognition.worked_apart import DeferredWork
    from core.runtime.tool_result_contracts import undispatched_tool_deferral

    began = time.monotonic()
    way, heard = await considered(concern, offered, leaving_out=leaving_out)
    if way is None:
        return None
    deadline = began + concern.has_s
    left = deadline - time.monotonic()
    if left <= 0:
        return None
    if say is not None:
        say(f"{concern.kind[:1].upper()}{concern.kind[1:]}, so I'm turning to {way.name}.")
    logger.info("she turns to %s for %s%s; %.0f s to spare", way.name, concern.kind,
                "" if concern.private else f" ({concern.what[:160]})", left)
    situation = getattr(getattr(heard, "asked", None), "situation", {})
    history = situation.get("timing_history")
    if history is None:
        # No snapshot came with what she heard: her kept record, read off the loop as the snapshot is (919754699), and
        # as "the time she has" reads it. An empty one left her no view of the chance, and what she foretold went
        # unrecorded.
        try:
            history = await asyncio.to_thread(times_taken)
        except (OSError, TypeError, ValueError, IndexError) as exc:
            logger.warning("Could not read faculty timing history: %s", type(exc).__name__)
            history = {}
    started = time.monotonic()
    chance = _chance_in_time(way.name, max(0.0, deadline - started), history=history)
    try:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        found = await asyncio.wait_for(way.invoke(replace(concern, has_s=left)), timeout=left)
    except TimeoutError:
        await asyncio.to_thread(_note_timing, way.name, time.monotonic() - started, chance, done=False)
        logger.info("%s did not come back in the %.0f s she had", way.name, left)
        return Invoked(concern, way.name, None, time.monotonic() - started, heard)
    # not a failure: a way that cannot be used now came to nothing, and is told so by what came of it.
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError) as why:
        if isinstance(why, concern.let_out):
            raise
        logger.info("%s could not be turned to: %s", way.name, type(why).__name__ if concern.private else str(why)[:200])
        return Invoked(concern, way.name, None, time.monotonic() - started, heard)
    took = time.monotonic() - started
    if isinstance(found, DeferredWork):
        return Invoked(concern, way.name, None, took, heard, deferral=found.admission)
    if undispatched_tool_deferral(found):
        return Invoked(concern, way.name, found, took, heard, deferral=found)
    if found is not None:
        await asyncio.to_thread(_note_timing, way.name, took, chance, done=True)
    _publish(concern, way.name, found)
    return Invoked(concern, way.name, found, took, heard)


def came_of(invocation: Invoked | None, good: bool) -> None:
    """What turning to that way came to, told by the task that turned to it: to the faculties that chose it, and to
    her record of what each of her ways has come to in that task."""
    if invocation is None or invocation.told or invocation.deferral is not None:
        return
    invocation.told = True
    if invocation.concern.instance:
        key = (invocation.concern.task, invocation.concern.instance)
        history = _UNDERTAKING_OUTCOMES.setdefault(key, {})
        history[invocation.way] = [*history.get(invocation.way, [])[-19:], bool(good)]
    _note_came(invocation.concern.task, invocation.way, good)
    if invocation.heard is None:
        return
    from core.cognition.a_decision_asked_of_her_mind import came_of_it

    came_of_it(invocation.heard, invocation.way, good)


async def record_closed_invocation(concern: Concern, way: str, found: Any, elapsed: float, *, verified: bool) -> None:
    """Publish a native result and queue its historical measurements on the resident loop."""
    publish_closed_invocation(concern, way, found, verified=verified)
    # The retained-state API already queues writes when called from this loop.
    # Awaiting a thread here would make proof delivery wait for its fsyncs.
    _note_took(way, elapsed, done=True)
    if verified:
        came_of(Invoked(concern, way, found, elapsed, heard=None), True)


def publish_closed_invocation(concern: Concern, way: str, receipt: Mapping[str, Any], *, verified: bool) -> None:
    """Offer an observed disposition to the workspace on the resident loop."""
    _publish(concern, way, receipt, verified=verified)


#: Where what each of her ways came to is kept, by the task she turned to it in.
CAME_TO = "what-her-ways-came-to"


def _note_came(task: str, way: str, good: bool) -> None:
    from core.runtime.what_she_learned import change

    def noted(record: dict[str, Any]) -> dict[str, Any]:
        of_task = dict(record.get(task) or {})
        of_task[way] = [*list(of_task.get(way) or [])[-19:], 1 if good else 0]
        record[task] = of_task
        return record

    change(CAME_TO, noted)


def what_each_came_to() -> dict[str, dict[str, tuple[int, ...]]]:
    """Of each way she has turned to, whether it came to what was needed each time, by the task it was for, the latest
    last."""
    from core.runtime.what_she_learned import recall

    came: dict[str, dict[str, tuple[int, ...]]] = {}
    for task, ways in (recall(CAME_TO) or {}).items():
        for way, marks in (ways if isinstance(ways, Mapping) else {}).items():
            if marks:
                came.setdefault(str(way), {})[str(task)] = tuple(int(mark) for mark in marks)
    return came


def came_to_before(task: str) -> dict[str, tuple[int, int]]:
    """Of the ways she turned to in ``task``, how many times each came to what it needed, and of how many."""
    from core.runtime.what_she_learned import recall

    held = dict((recall(CAME_TO) or {}).get(task) or {})
    return {str(way): (sum(int(x) for x in marks), len(marks)) for way, marks in held.items() if marks}


def _publish(concern: Concern, way: str, found: Any, *, verified: bool | None = None) -> None:
    from core.cognition.a_decision_asked_of_her_mind import _publish as into_the_stream

    packet = {"schema": "aura.invoked_herself.v1", "task": concern.task, "concern": concern.kind, "way": way,
              **({} if concern.private else {"what": concern.what[:300], "found": str(found)[:400]})}
    if verified is not None:
        packet["verified"] = verified
        if isinstance(found, Mapping):
            if isinstance(digest := found.get("receipt_sha256"), str):
                packet["receipt_sha256"] = digest
            if isinstance(status := found.get("status"), str):
                packet["outcome"] = status
    summary = f"Obtained a checked result from {way}" if verified else f"turned to {way}"
    into_the_stream("invoking_herself", packet, summary)


# ── how her whole mind weighs her ways ──────────────────────────────────────────────────────────────────────────────

def _register() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    @answers("what each way is for", kinds=(KIND,))
    def by_meaning(asked: Any) -> Answer | None:
        """For the way whose purpose fits what she is thinking about, whatever else she has, where one does
        (core/cognition/what_fits.py). Of the rest it has no view."""
        from core.cognition.what_fits import FITS, what_fits

        if asked.situation.get("bound_calls") or asked.situation.get("observed_calls") or asked.situation.get("exact_problems"):
            return None
        ways = dict(asked.situation.get("ways") or {})
        fits = what_fits(str(asked.situation.get("to_do") or asked.situation.get("what") or ""), ways)
        if fits is None or fits[0] not in asked.options:
            return None
        name, how_well = fits
        # Fitting by the bar is half her support, and by twice the bar all of it.
        return Answer("what each way is for", {name: min(1.0, how_well / (2.0 * FITS))}, because="what it is for fits")

    @answers("a call bound by the caller", kinds=(KIND,))
    def caller_bound(asked: Any) -> Answer | None:
        bound = asked.situation.get("bound_calls") or ()
        return Answer("a call bound by the caller", dict.fromkeys(bound, 1.0),
                      because="validated typed inputs on this step") if bound else None

    @answers("the request establishes a read operation", kinds=(KIND,))
    def observed_read(asked: Any) -> Answer | None:
        names = asked.situation.get("observed_calls") or ()
        return Answer("the request establishes a read operation", dict.fromkeys(names, 1.0),
                      because="a complete operation and each input were observed in the request") if names else None

    @answers("a native solver has the problem", kinds=(KIND,))
    def native_problem(asked: Any) -> Answer | None:
        names = asked.situation.get("exact_problems") or ()
        return Answer("a native solver has the problem", dict.fromkeys(names, 1.0),
                      because="the request is in this solver's input contract") if names else None

    @answers("the time she has", kinds=(KIND,))
    def in_time(asked: Any) -> Answer | None:
        """Against each way that has more often than not taken her longer than she has now, by how often it has. It was
        ruled out where its middle time was longer, and one slow time was enough to do that. How long it took before
        says what to expect and not what is possible. Being quick is no reason to turn to one, so it speaks for none."""
        has = float(asked.situation.get("has_s") or 0.0)
        history = asked.situation.get("timing_history")
        if history is None:
            history = times_taken()
        against = {o: 2.0 * chance - 1.0 for o in asked.options
                   if (chance := _chance_in_time(o, has, history=history)) is not None and chance < 0.5}
        return Answer("the time she has", against, because=f"{has:.0f} s to spare") if against else None

    @answers("what has helped in this undertaking", kinds=(KIND,))
    def recent_outcomes(asked: Any) -> Answer | None:
        held = asked.situation.get("undertaking_outcomes") or {}
        evidence = {way: (2 * sum(marks) - len(marks)) / (len(marks) + 2)
                    for way in asked.options if (marks := held.get(way))}
        return Answer("what has helped in this undertaking", evidence,
                      because="the same undertaking measured those outcomes") if evidence else None


_register()
