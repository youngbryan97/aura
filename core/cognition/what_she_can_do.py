"""One map of what she can do, made from what there is each time it is asked for.

What she can do is kept in five places, and each holds part of it: her skills (core/capability_engine.py), her ways of
thinking (invoking_herself.py), her faculties and how each is measured (core/metacognition), what is heard in a decision
of hers (a_decision_asked_of_her_mind.py), and the methods she has learned (procedure.py). None said what another needs
or gives. A review of her code by ChatGPT that Bryan passed on (29 November 2026, point 1) asked for one that is made
from them, and is not a description of her written by hand or given to her model.

- Nothing is kept here. What was added since it was last asked for is in it, and what was taken away is not.
- What is not known is None, and is never taken for nothing. A way she has never turned to has no chance of working to
  give, which is not a chance of nought. A faculty with no way to be measured is not a weak one.
- Whether something can be used now is what its own requirements say now, and why not where they say it cannot.
- How it has done is what came of it, by the sort of task it was for. How sure that is, is given with it.
- One thing that cannot be read is in the map with what could be, and hides nothing else.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.cognition.cognitive_event import EventGraph
    from core.cognition.procedure import Signature
    from core.runtime.argument_types import OperationObservation

logger = logging.getLogger("Aura.Cognition.WhatSheCanDo")

__all__ = ["FACULTY", "METHOD", "SKILL", "VIEW", "WAY", "Can", "Done", "Measured", "CapabilityConnection",
           "CapabilityCatalogue", "ObservedCapabilityConnection", "connections", "feeds", "observed_connections",
           "read_capability_catalogue", "what_she_can_do"]

SKILL, WAY, FACULTY, VIEW, METHOD = "skill", "way of thinking", "faculty", "view on decisions", "learned method"

_UNTOLD = (AttributeError, ImportError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)


@dataclass(frozen=True)
class Done:
    """How often something came to what was needed, of how many times, and each in order where that is kept."""

    good: int
    of: int
    each: tuple[int, ...] = ()

    @property
    def chance(self) -> float | None:
        """How likely it is to again, (good + 1) / (of + 2), so a few say little; None where there were none."""
        return (self.good + 1) / (self.of + 2) if self.of else None

    @property
    def give_or_take(self) -> float | None:
        """How far off that could be: the deviation of what it is drawn from, which is less the more there are."""
        return math.sqrt(self.chance * (1.0 - self.chance) / (self.of + 3)) if self.chance is not None else None


@dataclass(frozen=True)
class Measured:
    """One measure of a faculty: None where it was not, and why."""

    value: float | None
    unit: str = ""
    why_not: str = ""


@dataclass(frozen=True)
class Can:
    """One thing she can do, and what is known of it. What is not known is None, or is not there."""

    key: str
    sort: str
    name: str
    what_for: str
    #: What it takes, and what it gives, each with its type; and which of what it takes it cannot do without.
    takes: Mapping[str, str] | None = None
    needs: tuple[str, ...] = ()
    gives: Mapping[str, str] | None = None
    #: What it has been seen to give, whatever it says (core/skills/what_each_gives.py).
    gave: Mapping[str, str] = field(default_factory=dict)
    #: What has to be there for it, and what its answers come from.
    rests_on: tuple[str, ...] = ()
    #: Whether it can be used now, and why not.
    usable: bool | None = None
    why_not: tuple[str, ...] = ()
    #: The sorts of task it is only for, where it is not for all; and the most it does, and by what authority.
    only_for: tuple[str, ...] | None = None
    reaches: str | None = None
    authority: str | None = None
    #: How it did, by the sort of task it was for; and how long it took, in seconds, and whether it was done then.
    did: Mapping[str, Done] = field(default_factory=dict)
    took: tuple[tuple[float, bool], ...] = ()
    #: The measures it has, by their names, and the faculties it limits.
    measured: Mapping[str, Measured] = field(default_factory=dict)
    limits: tuple[str, ...] = ()
    #: Which version of it this is, so that how it has done can be told from how another did.
    version: str = ""
    #: What of it could not be read.
    unread: tuple[str, ...] = ()
    #: The planner's declaration, including constants and explicit absence.
    signature: Signature | None = None
    #: The backend and input gate supplied by the registered way.
    backend: str = ""
    exact_input: bool = False
    operations: Mapping[tuple[str, str], str] = field(default_factory=dict)
    operation_scopes: Mapping[tuple[str, str], str] = field(default_factory=dict)
    operation_fields: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    source_owner: str = ""
    operation_observations: Mapping[tuple[str, str], tuple[tuple[str, OperationObservation], ...]] = field(default_factory=dict)

    def how_it_does(self, task: str | None = None) -> Done:
        """How it did at ``task``, or at all of them."""
        if task is not None:
            return self.did.get(task, Done(0, 0))
        return Done(sum(one.good for one in self.did.values()), sum(one.of for one in self.did.values()))


def _read(what: str, read: Callable[[], Any], otherwise: Any, unread: list[str]) -> Any:
    try:
        return read()
    except _UNTOLD as why:
        unread.append(what)
        logger.info("%s of something she can do could not be read: %s", what, type(why).__name__)
        return otherwise


def _type(said: Mapping[str, Any]) -> str:
    """What a schema says one thing's type is."""
    for among in ("anyOf", "oneOf", "allOf"):
        if said.get(among):
            return " or ".join(sorted({_type(one) for one in said[among] if isinstance(one, Mapping) and one.get("type") != "null"})) or "any"
    if said.get("$ref"):
        return str(said["$ref"]).rsplit("/", 1)[-1]
    kind = said.get("type")
    if kind == "array" and isinstance(said.get("items"), Mapping):
        return f"array of {_type(said['items'])}"
    return " or ".join(sorted(str(one) for one in kind if one != "null")) if isinstance(kind, list) else str(kind or "any")


def _in(schema: Any) -> dict[str, str] | None:
    """Each thing a schema holds and its type; None where it says nothing of what it holds."""
    held = schema.get("properties") if isinstance(schema, Mapping) else None
    return {str(name): _type(said) for name, said in held.items() if isinstance(said, Mapping)} if isinstance(held, Mapping) else None


def _schema_of(model: Any) -> Any:
    return model.model_json_schema() if hasattr(model, "model_json_schema") else model


def _usable(name: str, meta: Any, read_availability: Any) -> tuple[bool | None, tuple[str, ...]]:
    """Whether a skill can be used now, as its own requirements say, and why not."""
    if not getattr(meta, "enabled", True):
        return False, ("it is turned off",)
    availability, reason = read_availability(name, meta) if callable(read_availability) else (
        None, "the readiness owner could not be read",
    )
    if availability is None:
        return None, (str(reason),) if reason else ()
    lacks = [str(one) for one in getattr(meta, "dependency_errors", None) or ()] if getattr(meta, "dependency_ready", True) is False else []
    met, missing = meta.requirements.check()
    lacks += [str(one) for one in missing if not met]
    if availability is False and reason:
        lacks.append(str(reason))
    if lacks:
        return False, tuple(dict.fromkeys(lacks))
    return (True, ()) if met and availability else (False, ("its requirements are not met",))


def _skill_operation_observations(
    target: Any, scopes: Mapping[str, str],
) -> dict[tuple[str, str], tuple[tuple[str, OperationObservation], ...]]:
    from core.cognition.operation_observations import declared_operation_observations
    from core.skills.action_scope import action_field_and_default

    form = getattr(target, "input_model", None)
    selector, _ = action_field_and_default(target)
    if not selector or form is None:
        return {}
    readable = {operation for operation, scope in scopes.items() if scope in {"read_only", "pure_compute"}}
    by_operation: dict[tuple[str, str], list[tuple[str, OperationObservation]]] = {}
    for operand, observation in declared_operation_observations(form, selector, readable):
        by_operation.setdefault((selector, observation.operation), []).append((operand, observation))
    return {operation: tuple(fields) for operation, fields in by_operation.items()}


def _skills(
    did: Mapping[str, Any], took: Mapping[str, Any], *, named_skills: Sequence[str] = (),
) -> list[Can]:
    from core.cognition.invoking_herself import _engine, discoverable_skills, form_of
    from core.skills.action_scope import (
        declared_action_scopes,
        describe_operations,
        resolve_skill_target,
    )
    from core.skills.catalog_policy import effect_scope_of
    from core.skills.what_each_gives import what_each_has_given

    found, gave = [], _read("what each skill has given", what_each_has_given, {}, [])
    read_availability = getattr(_engine(), "read_skill_availability", None)
    registrations = dict(discoverable_skills())
    if named_skills:
        aliases = discoverable_skills(explicit=named_skills)
        registrations.update((name, aliases[name]) for name in named_skills if name in aliases)
    for name, meta in registrations.items():
        unread: list[str] = []
        given = _read("what it takes", lambda meta=meta: (
            meta.schema_def if getattr(meta, "declares_its_arguments", False)
            else _schema_of(form_of(meta, load_class=False))
        ), None, unread)
        gives = _read("what it gives", lambda meta=meta: _in(_schema_of(getattr(meta, "output_model", None)) or meta.result_schema_def), None, unread)
        usable, why_not = _read("whether it can be used", lambda meta=meta, name=name: _usable(name, meta, read_availability), (None, ()), unread)
        requires = getattr(meta, "requirements", None)
        fields = (given.get("properties") or {}) if isinstance(given, Mapping) else {}
        implementation = getattr(meta, "skill_class", None)
        if implementation is None and (instance := getattr(meta, "instance", None)) is not None:
            implementation = type(instance)
        module = getattr(meta, "module_path", None) or getattr(implementation, "__module__", None)
        symbol = getattr(meta, "class_name", None) or getattr(implementation, "__qualname__", None)
        owner = ".".join(str(value) for value in (module, symbol) if value)
        reaches = _read("what it reaches", lambda name=name, meta=meta: effect_scope_of(str(name), meta), None, unread)
        operations = describe_operations(given) if isinstance(given, Mapping) else {}
        can_observe = any(isinstance(rule, Mapping) and rule.get("auraOperationObservations") for rule in fields.values())
        target = None
        scopes = {}
        observations = {}
        if operations or can_observe:
            target = _read("operation owner", lambda: resolve_skill_target(meta), None, unread)
            if target is not None:
                scopes = _read("operation scopes", lambda: declared_action_scopes(target), None, unread)
        if can_observe and scopes:
            observations = _read("operation observations", lambda: _skill_operation_observations(target, scopes), {}, unread)
            for key, effects in observations.items():
                operations.setdefault(key, "Observes " + ", ".join(effect.label for _, effect in effects) + ".")
        operation_scopes = {
            key: scope for key in operations if (scope := scopes.get(key[1].casefold(), reaches))
        } if scopes is not None else {}
        found.append(Can(
            key=f"{SKILL}:{name}", sort=SKILL, name=str(name), what_for=" ".join(str(getattr(meta, "description", "") or "").split()),
            takes=_in(given) if given else None, needs=tuple(str(one) for one in (given.get("required") or ()) if isinstance(given, Mapping)) if given else (),
            operations=operations,
            operation_scopes=operation_scopes,
            operation_observations=observations,
            operation_fields={field: rule["auraOperationField"] for field, rule in fields.items()
                              if isinstance(rule, Mapping) and isinstance(rule.get("auraOperationField"), Mapping)},
            source_owner=owner,
            gives=gives or None, gave=dict(gave.get(str(name)) or {}),
            rests_on=tuple(dict.fromkeys([*(f"package:{one}" for one in getattr(requires, "packages", None) or ()),
                                          *(f"command:{one}" for one in getattr(requires, "commands", None) or ()),
                                          *(f"service:{one}" for one in getattr(meta, "constructor_dependencies", None) or ())])),
            usable=usable, why_not=why_not,
            reaches=reaches,
            authority=str(getattr(meta, "authority_class", "") or "") or None,
            did=_done(did.get(str(name))), took=tuple(took.get(str(name)) or ()),
            version=str(getattr(meta, "source_sha256", "") or getattr(meta, "contract_version", "") or ""), unread=tuple(unread)))
    return found


def _done(marks: Mapping[str, Sequence[int]] | None) -> dict[str, Done]:
    return {task: Done(sum(each), len(each), tuple(each)) for task, each in (marks or {}).items()}


def _ways(did: Mapping[str, Any], took: Mapping[str, Any]) -> list[Can]:
    from core.cognition import her_ways_of_thinking  # noqa: F401 - read, it registers them
    from core.cognition.invoking_herself import _WAYS

    found = []
    for way in list(_WAYS.values()):
        unread: list[str] = []
        schema = _read("what it takes", lambda way=way: _schema_of(way.input_form), None, unread)
        found.append(Can(
            key=f"{WAY}:{way.name}", sort=WAY, name=way.name, what_for=way.what_for,
            takes=_in(schema), needs=tuple(schema.get("required", ())) if isinstance(schema, Mapping) else (),
            usable=True if way.available is None and way.in_tasks is None else None,
            only_for=tuple(sorted(way.in_tasks)) if way.in_tasks is not None else None,
            did=_done(did.get(way.name)), took=tuple(took.get(way.name) or ()), unread=tuple(unread),
            backend=way.backend, exact_input=way.exact_input,
            source_owner=".".join(value for value in (getattr(way.invoke, "__module__", ""),
                                                      getattr(way.invoke, "__qualname__", "")) if value),
        ))
    return found


def _faculties(measure: bool) -> list[Can]:
    from core.metacognition.faculty_model import get_faculty_registry

    every, found = get_faculty_registry().all(), []
    for one in every:
        unread: list[str] = []
        measured = {metric.metric_id: Measured(None, metric.unit, "it was not asked for now") for metric in one.metrics}
        if measure:
            measured = _read("how it is measured", lambda one=one: {
                r.metric_id: Measured(r.value if r.measured else None, r.unit, "" if r.measured else r.reason or "it cannot be measured")
                for r in one.assess().readings}, measured, unread)
        found.append(Can(key=f"{FACULTY}:{one.faculty_id}", sort=FACULTY, name=one.faculty_id, what_for=one.description, measured=measured,
                         source_owner=one.owner,
                         limits=tuple(f"{FACULTY}:{each}" for each in one.gates),
                         rests_on=tuple(f"{FACULTY}:{each.faculty_id}" for each in every if one.faculty_id in each.gates),
                         unread=tuple(unread)))
    return found


def _views() -> list[Can]:
    from core.cognition.a_decision_asked_of_her_mind import how_each_was_borne_out, who_answers

    borne_out = how_each_was_borne_out()
    return [Can(key=f"{VIEW}:{name}", sort=VIEW, name=name, what_for="it has a view on decisions of hers", usable=True,
                only_for=tuple(sorted(kinds)) if kinds is not None else None, rests_on=tuple(sorted(rests)),
                did={kind: Done(right, said) for kind, (right, said) in borne_out.get(name, {}).items()})
            for name, (kinds, rests) in who_answers().items()]


def _methods() -> list[Can]:
    from core.cognition.procedure import get_procedure_registry

    found = []
    for one in get_procedure_registry().procedures(refresh=True):
        found.append(Can(
            key=f"{METHOD}:{one.procedure_id}", sort=METHOD, name=one.name, what_for=f"a method she learned ({one.backend.value})",
            takes={each.key: each.kind for each in one.signature.preconditions},
            needs=tuple(each.key for each in one.signature.preconditions if not each.negated),
            gives={each.key: each.kind for each in one.signature.effects},
            rests_on=tuple(f"{METHOD}:{part}" for part in one.parts), usable=False if one.retired else None, signature=one.signature,
            backend=one.backend.value,
            why_not=(one.retired_because or "it was retired",) if one.retired else
            ("the calling procedure planner must supply the backend and observe the inputs",),
            did={"everything": Done(int(one.value.successes), int(one.value.uses))} if one.value.uses else {}))
    return found


def prepare_faculty_catalogue() -> int:
    """Materialize the owned faculty declarations before reading the live catalogue."""
    from core.metacognition.default_faculties import ensure_default_faculties

    return len(ensure_default_faculties().all())


@dataclass(frozen=True, slots=True)
class CapabilityCatalogue:
    cards: dict[str, Can]
    unread: tuple[str, ...]


def read_capability_catalogue(*, measure: bool = False, named_skills: Sequence[str] = ()) -> CapabilityCatalogue:
    """Read capability declarations and report any registries or histories that could not be read."""
    from core.cognition.invoking_herself import times_taken, what_each_came_to

    unread: list[str] = []
    did = _read("invocation outcomes", what_each_came_to, {}, unread)
    took = _read("invocation timings", times_taken, {}, unread)
    found: dict[str, Can] = {}
    for sort, read in ((SKILL, lambda: _skills(did, took, named_skills=named_skills)), (WAY, lambda: _ways(did, took)),
                       (FACULTY, lambda: _faculties(measure)),
                       (VIEW, _views), (METHOD, _methods)):
        found.update({one.key: one for one in _read(f"the {sort} registry", read, [], unread)})
    return CapabilityCatalogue(found, tuple(unread))


def what_she_can_do(*, measure: bool = False, named_skills: Sequence[str] = ()) -> dict[str, Can]:
    """Return the capabilities that could be read, including their individual readiness."""
    return read_capability_catalogue(measure=measure, named_skills=named_skills).cards


#: The types that say how something is written and nothing of what it is.
_PLAIN = frozenset({"any", "array", "boolean", "integer", "number", "object", "string"})


def _says_what_it_is(kind: str) -> bool:
    return any(one.removeprefix("array of ") not in _PLAIN for one in kind.split(" or "))


@dataclass(frozen=True, slots=True, order=True)
class CapabilityConnection:
    """One declared result that could meet a particular input or precondition."""

    producer: str
    consumer: str
    field: str
    kind: str
    absent: bool = False


def connections(can: Mapping[str, Can]) -> tuple[CapabilityConnection, ...]:
    """Expose the grounds for candidate links through the planner's compatibility rules."""
    from core.cognition.procedure import Effect, _effect_may_meet
    from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

    shared, giving = set(THE_SHARED_RESULT["properties"]), {}
    method_effects = {}
    candidates = [one for one in can.values() if one.usable is not False]
    for one in candidates:
        absent = set()
        if one.signature is not None:
            for effect in one.signature.effects:
                method_effects.setdefault(effect.key, []).append((one.key, effect))
                if effect.absent:
                    absent.add(effect.key)
        for name, kind in (one.gives or {}).items():
            if name not in absent and not (one.sort == SKILL and name in shared):
                giving.setdefault((name, kind), set()).add(one.key)
    links = set()
    for one in candidates:
        if one.signature is not None:
            for precondition in one.signature.preconditions:
                for giver, effect in method_effects.get(precondition.key, ()):
                    if giver != one.key and _effect_may_meet(effect, precondition):
                        links.add(CapabilityConnection(giver, one.key, precondition.key, precondition.kind,
                                                       precondition.negated))
                if _says_what_it_is(precondition.kind) and not precondition.negated:
                    for giver in giving.get((precondition.key, precondition.kind), ()):
                        if can[giver].signature is None and _effect_may_meet(
                            Effect(precondition.key, precondition.kind), precondition,
                        ):
                            links.add(CapabilityConnection(giver, one.key, precondition.key, precondition.kind))
            continue
        for name in one.needs:
            kind = (one.takes or {}).get(name, "any")
            if not _says_what_it_is(kind):
                continue
            for giver in giving.get((name, kind), set()) - {one.key}:
                links.add(CapabilityConnection(giver, one.key, name, kind))
    return tuple(sorted(links))


def feeds(can: Mapping[str, Can]) -> dict[str, tuple[str, ...]]:
    """List the consumer identities from the declared connections."""
    fed: dict[str, set[str]] = {}
    for link in connections(can):
        fed.setdefault(link.producer, set()).add(link.consumer)
    return {giver: tuple(sorted(keys)) for giver, keys in sorted(fed.items())}


@dataclass(frozen=True, slots=True)
class ObservedCapabilityConnection:
    """A currently declared connection also seen in scoped procedure traces."""

    connection: CapabilityConnection
    guard_reads: int
    backend_reads: int


def observed_connections(
    can: Mapping[str, Can], *, declared: Sequence[CapabilityConnection] | None = None,
    event_graph: EventGraph | None = None,
) -> tuple[ObservedCapabilityConnection, ...] | None:
    """Read observed method-to-method transfers through the capability catalogue."""
    from core.cognition.procedure_trace import retained_procedure_reads

    candidates = {
        (link.producer.removeprefix(f"{METHOD}:"), link.consumer.removeprefix(f"{METHOD}:"), link.field): link
        for link in (connections(can) if declared is None else declared)
        if can[link.producer].sort == METHOD and can[link.consumer].sort == METHOD
    }
    observed = retained_procedure_reads(candidates.keys(), graph=event_graph)
    if observed is None:
        return None
    return tuple(
        ObservedCapabilityConnection(candidates[item.producer, item.consumer, item.field],
                                     item.guard_reads, item.backend_reads)
        for item in observed
    )
