"""Acquire conservative input contracts from an unfamiliar capability's own documentation."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel, TypeAdapter, ValidationError

from core.cognition.coordinated_operands import coordinated_operands
from core.cognition.described_input_types import typed_input_roles
from core.cognition.documented_options import (
    CHOICE,
    TRUTH_VALUES,
    text_options,
    with_documented_options,
)
from core.cognition.explicit_role_addresses import directed_document, noun_phrase_role
from core.cognition.procedure import _same_constant
from core.cognition.values_in_words import apart, exact_in
from core.cognition.what_each_input_is import (
    Held,
    _argument_metadata,
    _could_be,
    _role_words,
    held_in,
)
from core.language.action_authority import action_source
from core.learning.paired_roles import unique_correspondence
from core.runtime.argument_types import ArgumentRole, ArgumentType
from core.runtime.pending_arguments import PendingArguments

# Separators between explicitly named arguments. Schema-specific nouns and
# values come only from the registration and the current utterance.
_JOIN = re.compile(r"^\s*(?:(?:,|\band\b|\bwith\b|\busing\b|\bfor\b)\s*)+", re.I)
_OPERAND_GROUP = re.compile(r"\s+(?:with|using)\s+", re.I)
_OPERAND_LINK = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.I)
_AFTER = re.compile(r"\s+(?:as|for)\s+", re.I)
_NEXT = re.compile(r"\s*(?:,|\band\b|\bwith\b|\busing\b)\s*", re.I)
_POLITE = re.compile(r"^(?:(?:please\b|(?:could|can|would|will) you\b)\s+)+", re.I)
_OF = re.compile(r"\s+of$", re.I)
_COUNT = re.compile(r"^(?:the )?number of (.+)$", re.I)
_WORD = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", re.UNICODE)


@dataclass(frozen=True, slots=True)
class DescriptionReading:
    arguments: dict[str, Any]
    pending: PendingArguments | None = None


def _intent(phrase: str) -> tuple[str, str] | None:
    """A complete imperative with one nominal object."""
    phrase = phrase.strip()
    if not action_source(phrase).allows(0, len(phrase)):
        return None
    # Reframe conventional polite direction as the imperative it contains.
    # The entire remaining phrase still has to pass the grammar.
    phrase = _POLITE.sub("", phrase)
    frame = directed_document(phrase.rstrip(".?!") + ".")
    if frame is None:
        return None
    document, root, _ = frame
    objects = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ == "NOUN"]
    if len(objects) != 1:
        return None
    noun, = objects
    terms = _role_words(noun)
    if any(word.dep_ not in {"compound", "amod"} for word in terms[:-1]):
        return None
    covered = {root.i, *(word.i for word in terms)}
    covered.update(word.i for word in noun.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    # Syntactic subjects and modal auxiliaries of the direct request.
    covered.update(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"} and (
        word.lower_ == "please" or word.lower_ == "you" or word.tag_ == "MD"
    ))
    if any(word.i not in covered and not (word.is_punct or word.is_space) for word in document):
        return None
    role = " ".join(word.lemma_.casefold() for word in terms)
    return root.lemma_.casefold(), role


_SCALARS = (str, int, float, bool)


def _plain(metadata: tuple[Any, ...]) -> bool:
    """A general literal reader cannot satisfy a separate semantic binding contract."""
    return not any(isinstance(item, (ArgumentType, ArgumentRole)) for item in metadata)


def _container_type(annotation: Any, *, depth: int = 0) -> type | None:
    """Read a bounded, typed JSON structure from the registered declaration."""
    if depth >= 4:
        return None
    origin = get_origin(annotation)
    arguments = get_args(annotation)
    if origin is Annotated:
        return _container_type(arguments[0], depth=depth) if _plain(arguments[1:]) else None

    def member(nested: Any) -> bool:
        if get_origin(nested) is Annotated:
            if not _plain(get_args(nested)[1:]):
                return False
            nested = get_args(nested)[0]
        return nested in _SCALARS or bool(text_options(nested)) or _container_type(nested, depth=depth + 1) is not None

    if origin is list and len(arguments) == 1 and member(arguments[0]):
        return list
    if origin is dict and len(arguments) == 2 and arguments[0] is str and member(arguments[1]):
        return dict
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        fields = annotation.model_fields
        if 1 <= len(fields) <= 12 and all(
            info.is_required() and info.alias in (None, name) and info.validation_alias in (None, name)
            and _plain(_argument_metadata(info)) and member(info.annotation) for name, info in fields.items()
        ):
            return dict
    return None


def _addressed_literals(said: str) -> tuple[Held, ...]:
    """Keep a literal JSON operand and its optional inline code delimiters whole."""
    from core.cognition.structured_operation_arguments import read_json_literal

    exact = exact_in(said, held_in(said))
    quoted = action_source(said).quoted
    literals: list[Held] = []
    for one in exact:
        if one.at is None or one.sort not in {"quoted words", "number", "data"}:
            return ()
        if one.sort == "data":
            start, end = one.at
            try:
                value = read_json_literal(said[start:end])
            except (ValueError, RecursionError):
                return ()
            one = replace(one, value=value)
            # Quotes contained in JSON belong to its values. Surrounding
            # speech quotation marks do not supply an operation argument.
            wrappers = [(left, right) for left, right in quoted
                        if left < end and start < right and not (start <= left and right <= end)]
            if wrappers:
                if len(wrappers) != 1:
                    return ()
                (left, right), = wrappers
                if said[left:start] != "`" or said[end:right] != "`":
                    return ()
                one = replace(one, at=(left, right))
        literals.append(one)
    return tuple(literals)


def _addressed_value(one: Held, info: Any) -> tuple[bool, Any]:
    container = _container_type(info.annotation)
    if (container is not None) != (one.sort == "data"):
        return False, None
    if container is not None:
        if type(one.value) is not container:
            return False, None
        try:
            adapter = TypeAdapter(info.rebuild_annotation())
            bound = adapter.validate_python(one.value, strict=True, extra="forbid")
            checked = adapter.dump_python(bound, mode="json")
        except (ValidationError, TypeError, ValueError, RecursionError):
            return False, None
        return (_same_constant(checked, one.value), checked)
    if one.sort == CHOICE:
        if info.annotation is bool and (word := one.value.casefold()) in TRUTH_VALUES:
            one = replace(one, value=TRUTH_VALUES[word])
        elif one.value not in text_options(info.annotation):
            return False, None
    return _could_be(one, info)


def _with_spoken_numbers(said: str, written: tuple[Held, ...], *, series: bool = False) -> tuple[Held, ...]:
    from core.utils.english_cardinals import spoken_integer_spans

    quoted = action_source(said).quoted
    occupied = (*quoted, *(one.at for one in written))
    spoken = [Held(str(value), "number", "number", "what was said", (start, end))
              for start, end, value in spoken_integer_spans(said, measurement_separators=series)
              if all(apart((start, end), span) for span in occupied)]
    if not spoken:
        return written
    expanded = tuple(sorted((*written, *spoken), key=lambda one: one.at))
    for left, right in pairwise(expanded):
        if left.sort == right.sort == "number" and re.fullmatch(
            r"\s*(?:point|to|or|through|over|[./])\s*", said[left.at[1]:right.at[0]], re.I,
        ):
            return written
    return expanded


_DEFINITIONS = re.compile(r"\s*[,;]\s*(?:and\s+)?|\s+and\s+", re.I)
_EQUATES = re.compile(r"\s+(?:is|are)\s+|\s*[:=]\s*", re.I)
_FIELD = re.compile(r"(?P<quote>`?)(?P<field>[A-Za-z_][A-Za-z_0-9]*)(?P=quote)")


def _defined_roles(sentence: str, fields: dict) -> dict[str, str] | None:
    """Match whole definitions to actual field identifiers in either order."""
    definitions = {}
    for clause in _DEFINITIONS.split(sentence):
        terms = _EQUATES.split(clause)
        if len(terms) != 2 or not all(terms):
            return None
        slots = [(i, parsed["field"]) for i, term in enumerate(terms)
                 if (parsed := _FIELD.fullmatch(term)) and parsed["field"] in fields]
        if len(slots) != 1:
            return None
        (i, name), = slots
        phrase = terms[1 - i]
        if name in definitions or not all(_WORD.fullmatch(word) for word in phrase.split()):
            return None
        definitions[name] = phrase
    return definitions


def _role_phrase(words: str) -> str:
    # Both catalog labels and replies can begin with a capital. Each
    # parse must still identify a single complete nominal role.
    return noun_phrase_role(words) or noun_phrase_role(words.casefold())


def _field_role(description: str, info: Any) -> str:
    counted = _COUNT.fullmatch(description.strip().rstrip("."))
    if counted and info.annotation is int:
        description = counted[1]
    return _role_phrase(description)


def _input_definitions(sentence: str, fields: dict) -> dict[str, str] | None:
    """Reserve explicitly named inputs before matching all remaining types jointly."""
    named: dict[str, str] = {}
    typed = []
    for part in re.split(r"\.\s+", sentence):
        explicit = _defined_roles(part, fields)
        if explicit is None:
            typed.append(part)
        elif named.keys() & explicit.keys():
            return None
        else:
            named.update(explicit)
    if not typed:
        return named
    remaining = {name: info for name, info in fields.items() if name not in named}
    inferred = typed_input_roles(". ".join(typed), remaining)
    return named | inferred if inferred is not None else None


def _documented_contract(form: type, description: str) -> tuple[tuple[str, str], dict[str, str]] | None:
    """The whole field description must denote one distinct nominal role."""
    fields = getattr(form, "model_fields", {})
    if not fields or len(fields) > 12 or getattr(form, "wanted", {}) or getattr(form, "one_of", {}):
        return None
    directive, boundary, sentence = description.strip().removesuffix(".").partition(".")
    definitions = _input_definitions(sentence.strip(), fields) if boundary else {}
    if definitions is None:
        return None
    roles: dict[str, str] = {}
    for name, info in fields.items():
        if (info.annotation not in _SCALARS and _container_type(info.annotation) is None
                and not text_options(info.annotation)):
            return None
        if not _plain(_argument_metadata(info)) or info.default_factory is not None:
            return None
        if info.alias not in (None, name) or info.validation_alias not in (None, name):
            return None
        role = _field_role(info.description or "", info) if info.description else ""
        if name in definitions:
            declared = _field_role(definitions[name], info)
            if not declared or (info.description and declared != role):
                return None
            role = declared
        if not role or role in roles:
            return None
        roles[role] = name
    target = _intent(directive)
    return (target, roles) if target else None


def _intent_boundary(said: str, target: tuple[str, str], first_literal: int, last_literal: int) -> tuple[int, int] | None:
    """Find the entire leading act before any named operand."""
    # Probe only word boundaries in the leading clause. Exactly one prefix
    # must express the registered imperative, including its nominal object.
    endings = [word.end() for word in _WORD.finditer(said[:first_literal])][:16]
    matches = [end for end in endings if _intent(said[:end]) == target]
    if len(matches) == 1:
        return matches[0], len(said)
    if matches:
        return None
    # A fronted group of operands can precede its complete directive.
    # Its comma is a boundary, and the full suffix must denote the act.
    front = [last_literal + mark.start() for mark in re.finditer(",", said[last_literal:])]
    after = [at for at in front if _intent(said[at+1:]) == target]
    return (0, after[0]) if len(after) == 1 and _JOIN.match(said) else None


def read_described_arguments(form: type, description: str, said: str, operation: str) -> DescriptionReading | None:
    """Read a single simple documented action and explicitly addressed literals."""
    if len(said) > 1200 or len(description) > 180 or not action_source(said).allows(0, len(said)):
        return None
    # Read only literals in the current utterance. A quote supplies data.
    written = _addressed_literals(said)
    literals = written or _with_spoken_numbers(said, written)
    contract = _documented_contract(form, description)
    if contract is None:
        return None
    target, roles = contract
    def bind(values: tuple[Held, ...], bounds: tuple[int, int] | None = None) -> dict[str, Any] | None:
        if not values:
            return None
        if bounds is None:
            bounds = _intent_boundary(said, target, values[0].at[0], values[-1].at[1])
        if bounds is None:
            return None
        addressed = _read_operands(form, said, values, roles, bounds)
        return addressed if addressed is not None else _bind_operand_group(form, said, values, bounds)

    given = bind(literals)
    if given is None and written:
        expanded = _with_spoken_numbers(said, written)
        if expanded != written:
            given = bind(expanded)
    if given is None and any(get_origin(info.annotation) is list for info in form.model_fields.values()):
        members = _with_spoken_numbers(said, written, series=True)
        grouped = coordinated_operands(said, members)
        if grouped != members:
            given = bind(grouped)
    if given is None and any(info.annotation is bool or text_options(info.annotation) for info in form.model_fields.values()):
        # First locate the directive so an option name in the name of
        # the operation does not also become an argument.
        bounds = _intent_boundary(said, target, len(said), 0)
        if bounds is not None:
            choices = with_documented_options(form, said, written, bounds=bounds)
            if choices != written:
                given = bind(_with_spoken_numbers(said, choices), bounds)
    if given is None:
        # An entire directive can choose a tool even when the person has
        # supplied none of its required inputs. Open a question in that
        # case. A capability question supplies no binding.
        if (literals or said.rstrip().endswith("?") or _intent(said) != target
                or not any(info.is_required() for info in form.model_fields.values())):
            return None
        given = {}
    missing = frozenset(name for name, info in form.model_fields.items() if info.is_required() and name not in given)
    if missing:
        questions = question_for_roles(roles, missing)
        return DescriptionReading(given, PendingArguments(operation, given, missing, questions))
    return DescriptionReading(given)


def _read_operands(
    form: type, said: str, exact: tuple[Held, ...], roles: dict[str, str], bounds: tuple[int, int],
) -> dict[str, Any] | None:
    cursor, terminal = bounds
    given: dict[str, Any] = {}
    for index, one in enumerate(exact):
        start, end = one.at
        lead = _JOIN.sub("", said[cursor:start], count=1).strip()
        cursor = end
        if lead:
            role = _role_phrase(_OF.sub("", lead.rstrip(":=").strip()))
        else:
            # With a value before its role, the designation is compulsory.
            boundary = exact[index + 1].at[0] if index + 1 < len(exact) else terminal
            tail = said[end:boundary]
            as_role = _AFTER.match(tail)
            if as_role is None and one.sort != "number":
                return None
            begin = as_role.end() if as_role is not None else 0
            next_edge = _NEXT.search(tail, begin)
            stop = next_edge.start() if next_edge else len(tail)
            role = _role_phrase(tail[begin:stop].rstrip(" .?!"))
            cursor = end + stop
        if role not in roles or (name := roles[role]) in given:
            return None
        fits, value = _addressed_value(one, form.model_fields[name])
        if not fits:
            return None
        given[name] = value
    if said[cursor:terminal].strip(" \t\n.!?"):
        return None
    return given


def _bind_operand_group(
    form: type, said: str, exact: tuple[Held, ...], bounds: tuple[int, int],
) -> dict[str, Any] | None:
    """Use a bare operand group only where the declared schema forces every assignment."""
    first, last = bounds
    fields = form.model_fields
    if (not first or not 2 <= len(exact) == len(fields) <= 12
            or any(not info.is_required() for info in fields.values())
            or not _OPERAND_GROUP.fullmatch(said[first:exact[0].at[0]])
            or said[exact[-1].at[1]:last].strip(" \t\n.!?")
            or any(not _OPERAND_LINK.fullmatch(said[left.at[1]:right.at[0]])
                   for left, right in pairwise(exact))):
        return None

    compatible: dict[str, dict[str, Any]] = {}
    for index, observed in enumerate(exact):
        candidates = {}
        for name, info in fields.items():
            accepted, value = _addressed_value(observed, info)
            if accepted:
                candidates[name] = value
        compatible[str(index)] = candidates
    mapping = unique_correspondence(set(fields), {slot: set(values) for slot, values in compatible.items()})
    if mapping is None:
        return None
    arguments = {name: compatible[slot][name] for slot, name in mapping.items()}
    try:
        checked = form.model_validate(arguments, strict=True).model_dump(mode="json")
    except (TypeError, ValueError):
        return None
    return arguments if _same_constant(checked, arguments) else None


def question_for_roles(roles: dict[str, str], missing: frozenset[str]) -> str:
    return " ".join(f"Which {role}?" for role, name in roles.items() if name in missing)


def registered_description_contract(registration: Any, operation: str) -> tuple[type, str, dict[str, str]] | None:
    """Check the current catalog identity and documentation for a simple computation."""
    from core.cognition.invoking_herself import form_of
    from core.skills.action_scope import declared_action_scopes, resolve_skill_target
    from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN, effect_scope_of

    name = getattr(registration, "name", "")
    if (not name or name.casefold() != operation.casefold() or name in NOT_OFFERED_TO_A_TURN
            or not getattr(registration, "enabled", True) or effect_scope_of(name, registration) != "pure_compute"):
        return None
    form = form_of(registration)
    if form is None or getattr(form, "foreground_operation_binding", False):
        return None
    target = resolve_skill_target(registration)
    declaration = getattr(registration, "skill_class", None) or getattr(registration, "instance", None) or target
    if (declaration is None or declared_action_scopes(target) or declared_action_scopes(declaration)
            or getattr(declaration, "input_model", None) is not form):
        return None
    description = getattr(declaration, "description", "")
    advertised = getattr(registration, "description", "")
    if (not isinstance(description, str) or (advertised and advertised != description) or len(description) > 180
            or (contract := _documented_contract(form, description)) is None):
        return None
    return form, description, contract[1]


def _read_reply(
    form: type, roles: dict[str, str], pending: PendingArguments, said: str,
    exact: tuple[Held, ...],
) -> dict[str, Any]:
    if not exact:
        return {}
    first, *rest = exact
    if not rest and len(pending.missing) == 1 and (
        not said[:first.at[0]].strip() and not said[first.at[1]:].strip(" .!\t\n")
    ):
        name, = pending.missing
        fits, value = _addressed_value(first, form.model_fields[name])
        return {name: value} if fits else {}
    if not action_source(said).allows(0, len(said)):
        return {}
    return _read_operands(form, said, exact, roles, (0, len(said))) or {}


def read_described_reply(
    form: type, roles: dict[str, str], pending: PendingArguments, said: str,
) -> dict[str, Any]:
    """Read a reply to a retained question using the same nominal roles."""
    if not said.strip() or len(said) > 1200 or said.rstrip().endswith("?"):
        return {}
    exact = _addressed_literals(said)
    written = _read_reply(form, roles, pending, said, exact)
    if written:
        return written
    expanded = _with_spoken_numbers(said, exact)
    spoken = _read_reply(form, roles, pending, said, expanded) if expanded != exact else {}
    if spoken:
        return spoken
    if any(get_origin(form.model_fields[key].annotation) is list for key in pending.missing):
        members = _with_spoken_numbers(said, exact, series=True)
        grouped = coordinated_operands(said, members)
        if grouped != members and (bound := _read_reply(form, roles, pending, said, grouped)):
            return bound
    choices = with_documented_options(form, said, exact, bounds=(0, len(said)))
    if choices == exact:
        return {}
    return _read_reply(form, roles, pending, said, _with_spoken_numbers(said, choices))
