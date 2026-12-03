"""Semantic input annotations for offline binding onto capability schemas.

The annotation describes what the input refers to. Pydantic still owns value
validation and the capability gateway still owns execution authority.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from types import MappingProxyType
from typing import Annotated, Literal, get_args, get_origin


class ArgumentType(Enum):
    FILESYSTEM_PATH = "filesystem path"
    WEB_ADDRESS = "web address"
    MAILBOX_ADDRESS = "mailbox address"
    PYTHON_DISTRIBUTION = "Python distribution name"
    ENTITY_NAME = "entity name"


FilesystemPath = Annotated[str, ArgumentType.FILESYSTEM_PATH]
WebAddress = Annotated[str, ArgumentType.WEB_ADDRESS]
PythonDistribution = Annotated[str, ArgumentType.PYTHON_DISTRIBUTION]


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
