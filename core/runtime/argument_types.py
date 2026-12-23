"""Semantic input annotations for offline binding onto capability schemas.

The annotation describes what the input refers to. Pydantic still owns value
validation and the capability gateway still owns execution authority.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import Annotated, ClassVar, Literal, Self, get_args, get_origin

from pydantic import BaseModel, GetJsonSchemaHandler
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, PydanticCustomError


class ArgumentType(Enum):
    FILESYSTEM_PATH = "filesystem path"
    WEB_ADDRESS = "web address"
    MAILBOX_ADDRESS = "mailbox address"
    PYTHON_DISTRIBUTION = "Python distribution name"
    ENTITY_NAME = "entity name"
    #: An app, by its name or by where its bundle is.
    APPLICATION = "application"
    INQUIRY_SOURCE = "inquiry source"
    QUOTED_TEXT = "quoted text"


FilesystemPath = Annotated[str, ArgumentType.FILESYSTEM_PATH]
WebAddress = Annotated[str, ArgumentType.WEB_ADDRESS]
PythonDistribution = Annotated[str, ArgumentType.PYTHON_DISTRIBUTION]


@dataclass(frozen=True, slots=True)
class ArgumentRole:
    """The grammatical name of an argument when the request names its role."""

    label: str
    requires_address: bool = False
    #: A named literal can be carried separately from the action's content.
    adjunct: bool = False
    #: A name mentioned as an attribute needs a scoped identity observation.
    requires_identity: bool = False
    #: The complete direct object can also address this identity.
    direct_operand: bool = False
    designation: str | None = None

    def __post_init__(self) -> None:
        label = " ".join(self.label.casefold().split())
        if not label:
            raise ValueError("an argument role needs a label")
        if self.direct_operand and not self.requires_identity:
            raise ValueError("a direct operand role needs an observed identity")
        if self.designation is not None:
            terms = self.designation.split(" ")
            if not all(term.isalpha() and term == term.casefold() for term in terms):
                raise ValueError("a designation needs a canonical role name")
        object.__setattr__(self, "label", label)


@dataclass(frozen=True, slots=True)
class HowFarBack:
    """A stretch of time up to now, in seconds, for an ability that reads a record: "today", "in the last hour". Only words
    that name such a stretch fill it, never a number said of something else."""


@dataclass(frozen=True, slots=True)
class InquiryContent:
    """A question to submit to the capability's existing lookup source."""

    source_identity: str | None = None
    qualified_source_identity: str | None = None
    topic_particles: frozenset[tuple[str, str]] = frozenset()

    def __post_init__(self) -> None:
        identities = (self.source_identity, self.qualified_source_identity)
        if any(identity is not None and (type(identity) is not str or not identity or identity.strip() != identity)
               for identity in identities):
            raise ValueError("an inquiry source identity must be a nonempty canonical name")
        if all(identities):
            raise ValueError("a query can declare one required or optional explicit source")
        if any(type(pair) is not tuple or len(pair) != 2 or any(
            type(term) is not str or not term.isalpha() or term != term.casefold() for term in pair
        ) for pair in self.topic_particles):
            raise ValueError("a query particle needs a canonical governing verb and particle")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        result = handler(schema)
        if self.topic_particles:
            result = {**result, "auraInquiryTopicParticles": sorted(self.topic_particles)}
        if self.source_identity is not None:
            return {**result, "auraInquirySource": self.source_identity}
        if self.qualified_source_identity is not None:
            return {**result, "auraOptionalInquirySource": self.qualified_source_identity}
        return result


@dataclass(frozen=True, slots=True)
class InquiryModifier:
    """A setting supplied by an adjective on the inquiry action itself."""

    adjective: str

    def __post_init__(self) -> None:
        if not self.adjective.isalpha() or self.adjective != self.adjective.casefold():
            raise ValueError("an inquiry setting needs a canonical adjective")


@dataclass(frozen=True, slots=True)
class InquiryResultCondition:
    """A Boolean input established by a condition on the requested results."""

    predicate: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not self.predicate.isalpha() or self.predicate != self.predicate.casefold():
            raise ValueError("a result condition needs a canonical predicate")


@dataclass(frozen=True, slots=True)
class InquiryResultCount:
    """The resource unit counted by a bound inquiry result limit."""

    unit: str
    topic_relation: str
    delivery: str | None = None
    unit_aliases: frozenset[str] = frozenset()
    topic_aliases: frozenset[str] = frozenset()
    delivery_to_caller: str | None = None
    presentation: str | None = None
    addressed_delivery_aliases: frozenset[str] = frozenset()
    provides_source_link: bool = False

    def __post_init__(self) -> None:
        names = (self.unit, self.topic_relation, *self.unit_aliases, *self.topic_aliases, *self.addressed_delivery_aliases)
        names += tuple(verb for verb in (self.delivery, self.delivery_to_caller, self.presentation) if verb is not None)
        if any(not term.isalpha() or term != term.casefold() for term in names):
            raise ValueError("a result limit needs an exact unit and topic relation")

    def names_unit(self, word: str) -> bool:
        return word == self.unit or word in self.unit_aliases

    def marks_topic(self, word: str) -> bool:
        return word == self.topic_relation or word in self.topic_aliases

    def delivers(self, predicate: str) -> bool:
        return predicate in (self.delivery, self.delivery_to_caller, self.presentation) or self.addressed_to_caller(predicate)

    def addressed_to_caller(self, predicate: str) -> bool:
        return predicate == self.delivery_to_caller or predicate in self.addressed_delivery_aliases


@dataclass(frozen=True, slots=True)
class CommandOperand:
    """A one-operand command grammar exposed by a capability contract."""

    introducer: tuple[str, ...]
    module_launcher: str | None = None

    def __post_init__(self) -> None:
        if (type(self.introducer) is not tuple or len(self.introducer) < 2
                or any(type(word) is not str or not word.isidentifier() for word in self.introducer)):
            raise ValueError("a command operand needs an executable and a subcommand")
        if self.module_launcher is not None and not self.module_launcher.isidentifier():
            raise ValueError("a module launcher needs a named interpreter")

    @property
    def executable_forms(self) -> tuple[tuple[str, ...], ...]:
        if self.module_launcher is None:
            return (self.introducer,)
        return self.introducer, (self.module_launcher, "-m", *self.introducer)

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "auraCommandOperand": list(self.introducer),
                **({"auraModuleLauncher": self.module_launcher} if self.module_launcher else {})}


@dataclass(frozen=True, slots=True)
class NamedOperation:
    """An operation whose complete direct object names an inventory resource."""

    predicate: str
    role: str
    designation: str
    operand_type: ArgumentType
    selector: str
    operation: str
    #: Adpositions that may carry the named resource where it is not the direct object: "practise in the app".
    locators: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if any(not term.isalpha() or term != term.casefold()
               for term in (self.predicate, self.role, self.designation, *self.locators)):
            raise ValueError("a named operation needs canonical grammatical terms")
        if not self.selector.isidentifier() or not self.operation.isidentifier():
            raise ValueError("a named operation needs a declared selector and action")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "auraNamedOperation": self.operation}


@dataclass(frozen=True, slots=True)
class UnresolvedEndpoint:
    """A request to check a named type of endpoint requires a literal address."""

    predicate: str
    resource: str

    def __post_init__(self) -> None:
        if any(not value.isalpha() or value != value.casefold() for value in (self.predicate, self.resource)):
            raise ValueError("an endpoint request needs a canonical predicate and resource")


@dataclass(frozen=True, slots=True)
class CommandOutcome:
    """A requested result state a registered command can establish."""

    predicate: str
    particle: str
    carrier: str
    environment: tuple[str, str] | None = None
    owner_requirement: bool = False

    def __post_init__(self) -> None:
        terms = (self.predicate, self.particle or self.predicate, self.carrier, *(self.environment or ()))
        if any(not term.isalpha() or term != term.casefold() for term in terms):
            raise ValueError("a command outcome needs canonical grammatical terms")


@dataclass(frozen=True, slots=True)
class LiteralAction:
    """An imperative with a quoted content operand in a declared capability."""

    predicate: str
    particle: str = ""
    to_caller: bool = False
    requires_option: str | tuple[str, ...] | None = None
    object_kind: str | None = None
    fixed_input: tuple[str, str] | None = None
    required_inputs: tuple[str, ...] = ()
    manner: tuple[str, ...] = ()
    recipient: str | None = None
    property_assignment: bool = False
    pending_operation: str = ""

    def __post_init__(self) -> None:
        for name in (self.predicate, self.particle or self.predicate, *self.manner):
            if not name.isalpha() or name != name.casefold():
                raise ValueError("a literal action needs canonical grammatical lemmas")
        if self.requires_option is not None and (not self.option_fields or any(
            not name.isidentifier() for name in self.option_fields
        )):
            raise ValueError("a literal delivery option must name an input field")
        if self.object_kind is not None and (not self.object_kind.isalpha() or self.object_kind != self.object_kind.casefold()):
            raise ValueError("a literal artifact needs a canonical object kind")
        if self.fixed_input is not None and (
            len(self.fixed_input) != 2 or not self.fixed_input[0].isidentifier() or not self.fixed_input[1].strip()
        ):
            raise ValueError("a literal action selector needs a field and a fixed value")
        if any(not name.isidentifier() for name in self.required_inputs):
            raise ValueError("a literal action requirement must name an input field")
        if self.pending_operation and (not self.pending_operation.isidentifier() or self.fixed_input is not None):
            raise ValueError("a literal operation must have one declared identity")
        if self.recipient is not None and (not self.recipient.isidentifier() or self.to_caller):
            raise ValueError("an addressed artifact needs one declared recipient field")
        if self.property_assignment and (self.object_kind is None or self.recipient or self.particle
                                         or self.requires_option is not None or self.manner):
            raise ValueError("a property assignment needs one artifact kind and one governing predicate")

    @property
    def option_fields(self) -> tuple[str, ...]:
        if isinstance(self.requires_option, str):
            return (self.requires_option,)
        return self.requires_option or ()

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        result = handler(schema)
        forms = result.get("auraLiteralAction", [])
        return {**result, "auraLiteralAction": [*forms, {
            "predicate": self.predicate, "particle": self.particle, "to_caller": self.to_caller,
            "requiresOption": self.requires_option, "objectKind": self.object_kind, "fixedInput": self.fixed_input,
            "requiredInputs": self.required_inputs,
            **({"manner": self.manner} if self.manner else {}),
            **({"recipient": self.recipient} if self.recipient is not None else {}),
            **({"propertyAssignment": True} if self.property_assignment else {}),
            **({"pendingOperation": self.pending_operation} if self.pending_operation else {}),
        }]}


@dataclass(frozen=True, slots=True)
class ScheduledDelivery:
    """Identify a durable delivery and the input that sets its delay."""

    operation: str
    delay_field: str

    def __post_init__(self) -> None:
        if not self.operation.isidentifier() or not self.delay_field.isidentifier():
            raise ValueError("a scheduled delivery requires a declared operation and duration field")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "auraScheduledDelivery": self.operation}


@dataclass(frozen=True, slots=True)
class LocatedAction:
    """An effect with an explicit medium or destination and a literal operand."""

    predicate: str
    preposition: str
    nominal: str
    operation: str
    operand_type: ArgumentType | None = None
    locator_is_value: bool = False
    caller: bool = False
    missing: tuple[str, ...] = ()
    question: str = ""
    unresolved_nominal: str = ""
    result_format: str = ""
    unresolved_modifiers: tuple[str, ...] = ()
    delivery_medium: tuple[str, str] | None = None
    # A capability that delivers checked fields with its normal response can
    # also accept an explicit request to show one of those fields.
    presented_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.presented_fields and (self.missing or any(
            not field.isidentifier() or field != field.casefold() for field in self.presented_fields
        )):
            raise ValueError("result presentation requires named fields of a complete operation")
        if self.delivery_medium is not None and len(self.delivery_medium) != 2:
            raise ValueError("a delivery medium needs one grammatical relation and one channel")
        if any(not term.isalpha() or term != term.casefold()
               for term in (self.predicate, self.preposition, self.nominal, *(self.delivery_medium or ()))):
            raise ValueError("a located action needs canonical grammatical terms")
        if not self.operation.isidentifier() or any(not field.isidentifier() for field in self.missing):
            raise ValueError("a located action needs an operation and typed requirements")
        if bool(self.missing) != bool(self.question):
            raise ValueError("an incomplete located action needs a clarification")
        if self.caller and not self.missing:
            raise ValueError("caller-relative requests need a complete audience and delivery contract")
        if self.unresolved_nominal and (
            not self.unresolved_nominal.isalpha()
            or self.unresolved_nominal != self.unresolved_nominal.casefold()
            or not self.missing
        ):
            raise ValueError("an unresolved nominal needs a canonical noun and typed requirements")
        if self.unresolved_modifiers and (not self.unresolved_nominal or any(
            not term.isalpha() or term != term.casefold() for term in self.unresolved_modifiers
        )):
            raise ValueError("unresolved modifiers describe a declared nominal operand")
        if sum((self.caller, self.operand_type is not None, bool(self.unresolved_nominal))) != 1:
            raise ValueError("a located action needs one kind of operand")
        if self.result_format and (
            not self.result_format.isalpha() or self.result_format != self.result_format.casefold() or self.missing
        ):
            raise ValueError("a located result format describes a complete action")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {
            **handler(schema), "auraLocatedAction": self.operation,
            **({"auraPresentedResultFields": list(self.presented_fields)} if self.presented_fields else {}),
        }


@dataclass(frozen=True, slots=True)
class RecentCollection:
    """A capability that reads a bounded suffix of an ordered collection."""

    predicate: str
    collection: str
    preposition: str
    member: str
    operation: str
    maximum: int
    selection: tuple[str, str] | None = None
    restriction: str = ""
    ordered_by_default: bool = False
    order_property: str = "recent"
    delivery: str = ""
    member_aliases: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if any(not term.isalpha() or term != term.casefold()
               for term in (self.predicate, self.collection, self.preposition, self.member,
                            self.restriction or self.member, self.order_property, self.delivery or self.predicate,
                            *self.member_aliases)):
            raise ValueError("a collection read needs canonical grammatical terms")
        if not self.operation.isidentifier() or type(self.maximum) is not int or self.maximum < 1:
            raise ValueError("a collection read needs a named operation and a positive result bound")
        if type(self.ordered_by_default) is not bool:
            raise ValueError("collection order must come from the collection contract")
        if self.selection is not None and (not self.selection[0].isidentifier() or not self.selection[1]):
            raise ValueError("a collection read needs a declared selection input")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "auraRecentCollection": self.operation}

    @property
    def members(self) -> frozenset[str]:
        return self.member_aliases | {self.member}


@dataclass(frozen=True, slots=True)
class OwnedCollectionQuery:
    """A query scoped to a collection belonging to the current speaker."""

    predicate: str
    collection: str
    relation: str
    operation: str
    month: str
    year: str
    period_relations: frozenset[str]
    fixed_input: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        terms = self.predicate, self.collection, self.relation, *self.period_relations
        if any(not term.isalpha() or term.casefold() != term for term in terms):
            raise ValueError("collection query roles must be canonical grammatical terms")
        if any(not name.isidentifier() for name in (self.operation, self.month, self.year)) or self.month == self.year:
            raise ValueError("a dated collection query needs distinct calendar inputs")
        if self.fixed_input is not None:
            field, value = self.fixed_input
            if not field.isidentifier() or field in {self.month, self.year} or not value:
                raise ValueError("a collection query's fixed input must be a distinct field")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "auraOwnedCollectionQuery": {
            "operation": self.operation, "collection": self.collection, "topicRelation": self.relation,
            "predicate": self.predicate, "month": self.month, "year": self.year,
            "periodRelations": sorted(self.period_relations),
            **({"fixedInput": list(self.fixed_input)} if self.fixed_input is not None else {}),
        }}


@dataclass(frozen=True, slots=True)
class DeliveryAudience:
    """Require scope when content is addressed beyond the local caller."""

    delivery: str
    address: str
    operation: str = ""
    manners: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if any(not term.isalpha() or term != term.casefold() for term in (self.delivery, self.address)):
            raise ValueError("an audience contract needs canonical grammatical terms")
        if self.operation and not self.operation.isidentifier():
            raise ValueError("an audience contract needs a named operation")
        if any(not manner or any(not word.isalpha() or word != word.casefold() for word in manner)
               for manner in self.manners):
            raise ValueError("audience delivery manners must contain canonical grammatical terms")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        result = handler(schema)
        return {**result, "auraDeliveryAudience": [
            *result.get("auraDeliveryAudience", []),
            {"delivery": self.delivery, "address": self.address, "operation": self.operation or self.delivery,
             **({"manners": [list(manner) for manner in self.manners]} if self.manners else {})},
        ]}


@dataclass(frozen=True, slots=True)
class QuotedProperty:
    """A role expressed by a predicate and a quoted value on an artifact."""

    predicate: str
    identifies: bool = False

    def __post_init__(self) -> None:
        if not self.predicate.isalpha() or self.predicate != self.predicate.casefold():
            raise ValueError("a quoted property needs a canonical predicate")


@dataclass(frozen=True, slots=True)
class QuotedNominalProperty:
    """An artifact setting named by a noun and given by an adjacent quote."""

    preposition: str

    def __post_init__(self) -> None:
        if not self.preposition.isalpha() or self.preposition != self.preposition.casefold():
            raise ValueError("a quoted nominal property needs a canonical relation")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {**handler(schema), "auraQuotedNominalProperty": self.preposition}


@dataclass(frozen=True, slots=True)
class ArtifactSubject:
    """The content described in the request for a produced artifact."""

    relation: str
    operation: str | None = None

    def __post_init__(self) -> None:
        if not self.relation.isalpha() or self.relation != self.relation.casefold():
            raise ValueError("an artifact description needs a canonical relation")
        if self.operation is not None and (not self.operation.isidentifier()
                                           or self.operation != self.operation.casefold()):
            raise ValueError("an artifact operation needs a canonical identifier")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        result = {**handler(schema), "auraArtifactSubject": self.relation}
        if self.operation is not None:
            result["auraArtifactOperation"] = self.operation
        return result


@dataclass(frozen=True, slots=True)
class RelativeQuantity:
    """A modifier that constrains an explicit scalar relative to the capability default."""

    modifier: str
    direction: Literal["below", "above"]

    def __post_init__(self) -> None:
        if not self.modifier.isalpha() or self.modifier != self.modifier.casefold() or self.direction not in {"below", "above"}:
            raise ValueError("a relative quantity needs a canonical modifier and an order relation")


class ClauseContent(Enum):
    """An argument with a declared grammatical address in a request."""

    DIRECT_OPERAND = "direct operand"
    EXCLUSION = "exclusion"
    QUOTATION = "quotation"


@dataclass(frozen=True, slots=True)
class PrepositionalOperand:
    """A literal complement linked to a requested predicate by this adposition."""

    preposition: str
    anchor: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.preposition, str) or not self.preposition.isalpha() or not self.preposition.islower():
            raise ValueError("a prepositional operand needs one grammatical lemma")
        if self.anchor is not None and (not isinstance(self.anchor, str) or not self.anchor.isidentifier()):
            raise ValueError("the anchor must name a field in the input schema")

    @property
    def value(self) -> str:
        return f"operand of {self.preposition}"


@dataclass(frozen=True, slots=True)
class IntervalSource:
    """A fronted relation to the literal resource of a declared interval."""

    preposition: str

    def __post_init__(self) -> None:
        if not self.preposition.isalpha() or not self.preposition.islower():
            raise ValueError("an interval source needs one grammatical lemma")


@dataclass(frozen=True, slots=True)
class IntervalEndpoint:
    """A bound of an ordered integer interval named by the capability's resource unit."""

    unit: str
    side: Literal["lower", "upper"]

    def __post_init__(self) -> None:
        unit = " ".join(self.unit.casefold().split())
        if not unit or self.side not in ("lower", "upper"):
            raise ValueError("an interval endpoint needs a unit and a direction")
        object.__setattr__(self, "unit", unit)


@dataclass(frozen=True, slots=True)
class SequenceComponent:
    """One field of a schema's named, fixed-order sequence."""

    group: str
    index: int
    written_as: Literal["product"] | None = None
    adjective: str | None = None
    alternate_adjectives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.group) is not str or not self.group.strip() or type(self.index) is not int or self.index < 0:
            raise ValueError("a sequence component needs a group and a nonnegative index")
        if self.written_as not in (None, "product"):
            raise ValueError("a sequence component needs a supported notation")
        if any(not word.isalpha() or word != word.casefold() for word in self.adjectives):
            raise ValueError("a named sequence component requires its grammatical adjective")

    @property
    def adjectives(self) -> tuple[str, ...]:
        return (self.adjective, *self.alternate_adjectives) if self.adjective is not None else self.alternate_adjectives


@dataclass(frozen=True, slots=True)
class OperationDeadline:
    """An elapsed-time limit expressed as a stopping clause on an operation."""

    predicate: str
    particle: str = ""

    def __post_init__(self) -> None:
        if any(not word.isalpha() or word != word.casefold() for word in (self.predicate, self.particle or self.predicate)):
            raise ValueError("a deadline requires a canonical stopping predicate")


@dataclass(frozen=True, slots=True)
class OperationBudget:
    """A measured allowance that governs one located operation's operand."""

    predicate: str
    anchor: str

    def __post_init__(self) -> None:
        if not self.predicate.isalpha() or self.predicate != self.predicate.casefold() or not self.anchor.isidentifier():
            raise ValueError("an operation budget requires a canonical predicate and operand field")


@dataclass(frozen=True, slots=True)
class OperationObservation:
    """A property that an observation operation can establish about its operand."""

    label: str
    operation: str
    relation: str = "of"
    result_field: str = ""
    source_predicate: str = ""
    request_predicate: str = ""

    def __post_init__(self) -> None:
        if (not self.operation or not self.relation.isalpha() or not self.label
                or " ".join(self.label.split()) != self.label
                or any(not word.isalpha() or word.casefold() != word for word in self.label.split())
                or self.relation.casefold() != self.relation
                or any(word and (not word.isalpha() or word.casefold() != word)
                       for word in (self.source_predicate, self.request_predicate))
                or (self.result_field and not self.result_field.isidentifier())):
            raise ValueError("an observation requires a canonical property and operand relation")

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        result = handler(schema)
        observations = [*result.get("auraOperationObservations", ()), {
            "property": self.label, "operation": self.operation, "relation": self.relation,
            **({"sourcePredicate": self.source_predicate} if self.source_predicate else {}),
            **({"requestPredicate": self.request_predicate} if self.request_predicate else {}),
            **({"resultField": self.result_field} if self.result_field else {}),
        }]
        return {**result, "auraOperationObservations": observations}


@dataclass(frozen=True, slots=True)
class OperationPayload:
    """A structured operand introduced by a named, clause-local reference."""

    notation: Literal["JSON"]
    destination_relation: str | None = None
    envelope: str | None = None

    def __post_init__(self) -> None:
        if (self.notation != "JSON" or self.destination_relation is not None and not self.destination_relation.isalpha()
                or self.envelope is not None and not self.envelope.isalpha()):
            raise ValueError("a structured operand needs a supported notation and valid grammatical roles")


@dataclass(frozen=True, slots=True)
class OperationField:
    """When a schema field participates in a declared operation."""

    selector: str
    active: frozenset[str]
    required: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        active, required = frozenset(self.active), frozenset(self.required)
        if not self.selector or not active or required - active:
            raise ValueError("a conditional field must be active wherever it is required")
        object.__setattr__(self, "active", active)
        object.__setattr__(self, "required", required)

    def __get_pydantic_json_schema__(self, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        return {
            **handler(schema),
            "auraOperationField": {
                "selector": self.selector,
                "active": sorted(self.active),
                "required": sorted(self.required),
            },
        }


@dataclass(frozen=True, slots=True)
class OptionArguments:
    required: frozenset[str] = frozenset()
    inactive: frozenset[str] = frozenset()
    optional: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        required, inactive, optional = map(frozenset, (self.required, self.inactive, self.optional))
        if required & inactive or required & optional or inactive & optional:
            raise ValueError("an operation field must have just one participation rule")
        object.__setattr__(self, "required", required)
        object.__setattr__(self, "inactive", inactive)
        object.__setattr__(self, "optional", optional)


    def accepts_supplied(self, fields: Collection[str]) -> bool:
        """Decide participation from the declared operation contract."""
        return self.inactive.isdisjoint(fields)


@lru_cache(maxsize=128)
def operation_argument_contracts(form: type, selector: str) -> Mapping[str, OptionArguments]:
    """Compile the relationships declared on a capability's input schema."""
    fields = form.model_fields
    annotation = fields[selector].annotation
    operations = get_args(annotation)
    if get_origin(annotation) is not Literal or not operations or any(type(value) is not str for value in operations):
        raise ValueError("an operation selector needs a string Literal domain")
    allowed = frozenset(operations)
    conditions: dict[str, OperationField] = {}
    for name, info in fields.items():
        conditional = [entry for entry in info.metadata if isinstance(entry, OperationField)]
        if not conditional:
            continue
        if (len(conditional) != 1 or name == selector or conditional[0].selector != selector
                or conditional[0].active - allowed or (info.is_required() and conditional[0].active != allowed)):
            raise ValueError(f"conditional argument disagrees with its schema: {name}")
        conditions[name] = conditional[0]

    def roles(operation: str) -> OptionArguments:
        required, inactive, optional = set(), set(), set()
        for name, info in fields.items():
            if name == selector:
                continue
            condition = conditions.get(name)
            if condition is not None and operation not in condition.active:
                inactive.add(name)
            elif info.is_required() or (condition is not None and operation in condition.required):
                required.add(name)
            else:
                optional.add(name)
        return OptionArguments(frozenset(required), frozenset(inactive), frozenset(optional))

    return MappingProxyType({operation: roles(operation) for operation in operations})


class OperationInput(BaseModel):
    """Validate an instance against the operation contract used by the binder."""

    foreground_operation_binding: ClassVar[bool] = False

    @classmethod
    def __get_pydantic_json_schema__(cls, schema: CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
        result = super().__get_pydantic_json_schema__(schema, handler)
        if cls.foreground_operation_binding:
            return {**result, "auraForegroundOperationBinding": True}
        return result

    def validate_operation(self, selector: str) -> Self:
        operation = getattr(self, selector)
        contract = operation_argument_contracts(type(self), selector).get(operation)
        if contract is None:
            raise ValueError(f"Unknown {selector}")
        missing = sorted(name for name in contract.required if getattr(self, name) is None)
        inactive = sorted(name for name in contract.inactive if name in self.model_fields_set
                          and getattr(self, name) is not None)
        if missing:
            raise PydanticCustomError(
                "operation_arguments_missing", "Missing {names} for {operation} {selector}",
                {"names": ", ".join(map(repr, missing)), "operation": operation, "selector": selector},
            )
        if inactive:
            raise PydanticCustomError(
                "operation_arguments_inactive", "{operation} {selector} does not take {names}",
                {"names": ", ".join(map(repr, inactive)), "operation": operation, "selector": selector},
            )
        return self
