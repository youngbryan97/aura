"""Successful file-operation effects in the argument binder's proof type."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.cognition.semantic_argument_options import (
        EffectForecast,
        OperationEffectEvidence,
        RequestedEffects,
    )


class FileEffect(StrEnum):
    """The file facts a planner or a request can require independently."""

    SOURCE_PRESENT = "file.source_present"
    SOURCE_PRESERVED = "file.source_preserved"
    REMOVED_SOURCE = "file.removed_source"
    TRANSFERRED_SOURCE = "file.transferred_source"
    RETURNED = "file.returned"
    EDITED = "file.edited"


class FileResult(StrEnum):
    NONE = "none"
    TEXT = "text"
    ENTRIES = "entries"
    PRESENCE = "presence"


class FileEdit(StrEnum):
    NONE = "none"
    REPLACE = "replace"
    APPEND = "append"
    REPLACE_LINES = "replace_lines"


@dataclass(frozen=True, slots=True)
class FileOperationContract:
    result: FileResult = FileResult.NONE
    edit: FileEdit = FileEdit.NONE
    source_present: bool | None = None
    source_preserved: bool = False
    removed_source: bool = False
    transferred_source: bool = False

    def forecast(self) -> EffectForecast:
        from core.cognition.procedure import Effect, Signature
        from core.cognition.semantic_argument_options import EffectForecast

        effects = (
            Effect(FileEffect.RETURNED, "string", self.result.value),
            Effect(FileEffect.EDITED, "string", self.edit.value),
            Effect(FileEffect.SOURCE_PRESERVED, "boolean", self.source_preserved),
            Effect(FileEffect.REMOVED_SOURCE, "boolean", self.removed_source),
            Effect(FileEffect.TRANSFERRED_SOURCE, "boolean", self.transferred_source),
        )
        if self.source_present is not None:
            effects += (Effect(FileEffect.SOURCE_PRESENT, "boolean", self.source_present),)
        # A successful presence query reports the value rather than requiring
        # it to be true. Only an independent snapshot settles that value here.
        unchanged = frozenset({FileEffect.SOURCE_PRESENT}) if self.source_present is None else frozenset()
        return EffectForecast(Signature(effects=effects), unchanged=unchanged)


FILE_OPERATION_CONTRACTS: Mapping[str, FileOperationContract] = MappingProxyType({
    "read": FileOperationContract(result=FileResult.TEXT, source_present=True, source_preserved=True),
    "list": FileOperationContract(result=FileResult.ENTRIES, source_present=True, source_preserved=True),
    "exists": FileOperationContract(result=FileResult.PRESENCE, source_preserved=True),
    "write": FileOperationContract(edit=FileEdit.REPLACE, source_present=True),
    "append": FileOperationContract(edit=FileEdit.APPEND, source_present=True),
    "patch": FileOperationContract(edit=FileEdit.REPLACE_LINES, source_present=True),
    "move": FileOperationContract(source_present=False, removed_source=True, transferred_source=True),
    "copy": FileOperationContract(source_present=True, source_preserved=True, transferred_source=True),
    "delete": FileOperationContract(source_present=False, removed_source=True),
})


def file_operation_evidence(
    request: str, *, source: str, requested: RequestedEffects, observed_arguments: Mapping[str, Any],
    source_present: bool | None = None,
) -> OperationEffectEvidence:
    """Bind independently requested effects to this request and its observed arguments."""
    from core.cognition.semantic_argument_options import OperationEffectEvidence

    known = {"path", "destination", "content", "start_line", "end_line", "entry_kind"}
    if not request.strip() or not observed_arguments.get("path") or observed_arguments.keys() - known:
        raise ValueError("file operation evidence requires the request and an observed path")
    if source_present is not None and type(source_present) is not bool:
        raise ValueError("source presence must be an observed boolean")
    arguments = {name: f"file.argument.{name}" for name in observed_arguments}
    before = {arguments[name]: value for name, value in observed_arguments.items()}
    if source_present is not None:
        before[FileEffect.SOURCE_PRESENT] = source_present
    return OperationEffectEvidence(
        request_digest=hashlib.sha256(request.encode()).hexdigest(),
        source=source,
        selector="action",
        requested=requested,
        before=before,
        argument_inputs=arguments,
        required_arguments=frozenset(arguments),
        forecasts={action: contract.forecast() for action, contract in FILE_OPERATION_CONTRACTS.items()},
    )
