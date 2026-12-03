"""Semantic input annotations for offline binding onto capability schemas.

The annotation describes what the input refers to. Pydantic still owns value
validation and the capability gateway still owns execution authority.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated


class ArgumentType(Enum):
    FILESYSTEM_PATH = "filesystem path"
    WEB_ADDRESS = "web address"
    MAILBOX_ADDRESS = "mailbox address"
    PYTHON_DISTRIBUTION = "Python distribution name"
    ENTITY_NAME = "entity name"


FilesystemPath = Annotated[str, ArgumentType.FILESYSTEM_PATH]
WebAddress = Annotated[str, ArgumentType.WEB_ADDRESS]
PythonDistribution = Annotated[str, ArgumentType.PYTHON_DISTRIBUTION]
