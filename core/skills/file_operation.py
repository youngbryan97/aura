import contextlib
import hashlib
import io
import logging
import os
import stat
import tempfile
from dataclasses import replace
from itertools import islice
from pathlib import Path
from sys import maxsize
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Dict, Literal, Optional, get_args

from pydantic import Field, ValidationError, model_validator

from core.governance.action_domain import ActionDomain
from core.runtime.action_executor import ActionExecutor
from core.runtime.argument_types import (
    ArgumentRole, ArgumentType, ClauseContent, FilesystemPath, IntervalEndpoint, IntervalSource, OperationField, OperationInput,
    PrepositionalOperand,
)
from core.runtime.errors import record_degradation
from core.runtime.file_read_gateway import open_stable_readonly_binary
from core.runtime.what_is_wanted import Wanted
from core.skills.base_skill import BaseSkill
from core.skills.file_operation_effects import FILE_OPERATION_CONTRACTS
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

if TYPE_CHECKING:
    from core.cognition.what_each_input_is import Inputs

logger = logging.getLogger(__name__)


#: The actions this skill performs. Declared once, so the schema, the
#: governance check and the code that dispatches them cannot disagree.
FILE_ACTIONS = tuple(FILE_OPERATION_CONTRACTS)

_DESTINATION_ACTIONS = frozenset({"move", "copy"})
_RANGE_ACTIONS = frozenset({"read", "patch"})
_PATCH = frozenset({"patch"})
_DirectoryEntryKind = Literal["file", "directory"]


_MAX_READ_CHARS = 60_000
_READ_CHUNK_CHARS = 64 * 1024


def _read_indexed_text(path: str, first: int | None, last: int | None) -> tuple[str, bool, dict[str, int] | None]:
    """Stream text and preserve exact line positions without allocating the entire file."""
    lower = max(1, first) if first is not None else 1
    report_range = first is not None or last is not None
    fragments: list[str] = []
    remaining = _MAX_READ_CHARS
    number, continued, truncated, final_line = 1, False, False, False
    with open_stable_readonly_binary(path, max_bytes=maxsize) as (binary, _), io.TextIOWrapper(binary, encoding="utf-8") as stream:
        while chunk := stream.read(_READ_CHUNK_CHARS):
            final_line = not chunk.endswith("\n")
            if truncated or (last is not None and number > last):
                number += chunk.count("\n")
                continue
            start = 0
            while start < len(chunk):
                newline = chunk.find("\n", start)
                ended = newline != -1
                end = newline + 1 if ended else len(chunk)
                if number >= lower and (last is None or number <= last):
                    prefix = "" if continued else f"{number:04d}: "
                    piece = prefix + chunk[start:end]
                    take = min(len(piece), remaining)
                    fragments.append(piece[:take])
                    remaining -= take
                    truncated = truncated or take < len(piece)
                number += int(ended)
                continued = not ended
                start = end
                if truncated:
                    if not report_range:
                        return "".join(fragments), True, None
                    number += chunk.count("\n", start)
                    break

    total = number - 1 + int(final_line)
    bounds = {"from": lower, "to": min(last, total) if last is not None else total, "of": total} if report_range else None
    return "".join(fragments), truncated, bounds


def _directory_entries(path: str, kind: _DirectoryEntryKind | None) -> tuple[list[str], bool]:
    """Read a bounded page from the directory and establish whether more matched."""
    limit = 50
    with os.scandir(path) as entries:
        matches = (
            entry.name for entry in entries if kind is None
            or (entry.is_file(follow_symlinks=False) if kind == "file" else entry.is_dir(follow_symlinks=False))
        )
        page = list(islice(matches, limit + 1))
    return page[:limit], len(page) > limit


class FileOpInput(OperationInput):
    wanted_by: ClassVar[str] = "action"
    wanted: ClassVar[dict[str, Wanted]] = {
        "read": Wanted("Someone wants to see what is written in a file.", ("path",), ("start_line", "end_line")),
        "list": Wanted("Someone wants the names of what is in a folder.", ("path",), ("entry_kind",)),
        "exists": Wanted("Someone wants to know whether a file is there.", ("path",)),
        "write": Wanted("Someone wants certain text put in a file, as all it holds.", ("path", "content")),
        "append": Wanted("Someone wants more text added to the end of a file.", ("path", "content")),
        "move": Wanted("Someone wants a file taken from one place and put in another.", ("path", "destination")),
        "copy": Wanted("Someone wants a second copy of a file made in another place.", ("path", "destination")),
        "delete": Wanted("Someone wants a file deleted.", ("path",)),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "path": "Which file or folder is it done to?",
        "destination": "Where is the file to be put?",
        "content": "What text goes in the file?",
        "start_line": "What is the first line wanted?",
        "end_line": "What is the last line wanted?",
    }
    one_of: ClassVar[dict[str, dict[str, str]]] = {
        "entry_kind": {"file": "Someone wants only the files in it.", "directory": "Someone wants only the folders in it."},
    }

    operation_operand_kinds: ClassVar[dict[str, str]] = {"path": "file"}
    operation_exclusion_carrier: ClassVar[str] = "leave"

    # An unenumerated required string makes the caller guess. These nine were
    # named only inside a description, so the generated tool schema carried
    # `type: string, enum: None` and the model had to invent an action name.
    action: Literal[
        "read", "list", "exists", "write", "append", "patch", "move", "copy", "delete"
    ] = Field(..., description="Action to perform.", json_schema_extra={"enumDescriptions": [
        # What each action does, in the order they are listed.
        "Gives back what a file holds, or some of its lines.",
        "Gives the names of what is in a folder.",
        "Says whether there is anything at a path.",
        "Makes a file hold the given content in place of what it held.",
        "Adds the given content after what a file holds.",
        "Changes some lines of a file and leaves the rest as they were.",
        "Takes a file from where it is and puts it somewhere else, so it is no longer where it was.",
        "Makes another file like it somewhere else, and leaves the first where it is.",
        "Removes a file or folder.",
    ]})
    path: Annotated[FilesystemPath, ClauseContent.DIRECT_OPERAND, IntervalSource("from")] = Field(
        ..., description="Target file or directory path.",
    )
    content: Annotated[Optional[str], ClauseContent.QUOTATION, ArgumentRole("word", designation="text"),
                       OperationField("action", frozenset({"write", "append", "patch"}), _PATCH)] = Field(
        None, description="Content for write, append, or patch actions.")
    destination: Annotated[
        str | None, ArgumentType.FILESYSTEM_PATH, PrepositionalOperand("to", anchor="path"),
        PrepositionalOperand("into", anchor="path"), PrepositionalOperand("as", anchor="path"),
        OperationField("action", _DESTINATION_ACTIONS, _DESTINATION_ACTIONS),
    ] = Field(None, description="Destination path for move or copy actions.")
    destination_mode: Annotated[
        str | None, ArgumentRole("destination mode", requires_address=True), OperationField("action", _DESTINATION_ACTIONS),
    ] = Field(None, pattern=r"^(?:exact|directory|endpoint)$", description="Whether the destination is an exact path, a directory, or an observed endpoint.")
    entry_kind: Annotated[
        _DirectoryEntryKind | None, ArgumentRole("entry kind", requires_address=True),
        OperationField("action", frozenset({"list"})),
    ] = Field(None, description="Restrict a directory listing to entries of this kind.")
    start_line: Annotated[Optional[int], IntervalEndpoint("line", "lower"), OperationField("action", _RANGE_ACTIONS, _PATCH)] = Field(
        None, description="Starting line number for 'read' and 'patch' actions (inclusive, 1-indexed). For 'read', bounds the lines returned.")
    end_line: Annotated[Optional[int], IntervalEndpoint("line", "upper"), OperationField("action", _RANGE_ACTIONS, _PATCH)] = Field(
        None, description="Ending line number for 'read' and 'patch' actions (inclusive, 1-indexed). For 'read', bounds the lines returned.")

    @classmethod
    def observed_argument_effect(cls, request: str):
        """Convert closed file observations into the skill's effect vocabulary."""
        from core.cognition.procedure import Precondition
        from core.cognition.semantic_argument_options import RequestedEffects
        from core.cognition.what_each_input_is import (
            addressed_text_request,
            literal_container_membership,
            literal_content_readback,
            literal_end_placement,
            literal_existence_question,
            literal_ordered_replacement,
            literal_ordered_selection,
            literal_owned_referent,
            literal_resource_revision,
            literal_transfer_disposition,
        )
        from core.skills.file_operation_effects import FILE_OPERATION_CONTRACTS, FileEdit, FileEffect, FileResult, file_operation_evidence

        presence = literal_existence_question(request, ArgumentType.FILESYSTEM_PATH, observed_kinds={"file", "directory"})
        readback = literal_content_readback(request, ArgumentType.FILESYSTEM_PATH) if presence is None else None
        for operand, result in ((presence, FileResult.PRESENCE), (readback, FileResult.TEXT)):
            if operand is not None:
                expected = RequestedEffects(required=(Precondition(FileEffect.RETURNED, "string", result.value),))
                return file_operation_evidence(request, source=operand.source, requested=expected,
                                               observed_arguments={"path": operand.value}), (operand,)
        membership = literal_container_membership(
            request, ArgumentType.FILESYSTEM_PATH, enumeration="list", locations={"in", "inside"},
            member_kinds=get_args(_DirectoryEntryKind), container_kind="directory",
        )
        if membership is not None:
            container, member = membership
            expected = RequestedEffects(required=(Precondition(FileEffect.RETURNED, "string", FileResult.ENTRIES.value),))
            arguments = {"path": container.value}
            evidence = (container,)
            if member is not None:
                arguments["entry_kind"] = member.value
                evidence += (replace(member, role_label="entry kind"),)
            return file_operation_evidence(request, source=container.source, requested=expected,
                                           observed_arguments=arguments), evidence
        selection = literal_ordered_selection(
            request, ArgumentType.FILESYSTEM_PATH, unit="line", result_kind=FileResult.TEXT.value,
        )
        if selection is not None:
            operand, start, end = selection
            expected = RequestedEffects(required=(Precondition(FileEffect.RETURNED, "string", FileResult.TEXT.value),))
            return file_operation_evidence(request, source=operand.source, requested=expected, observed_arguments={
                "path": operand.value, "start_line": int(start.value), "end_line": int(end.value),
            }), selection
        replacement = literal_ordered_replacement(request, ArgumentType.FILESYSTEM_PATH, cls.model_fields)
        if replacement is not None:
            target, payload, bounds = replacement
            expected = RequestedEffects(required=(Precondition(FileEffect.EDITED, "string", FileEdit.REPLACE_LINES.value),))
            return file_operation_evidence(request, source=target.source, requested=expected, observed_arguments={
                "path": target.value, "content": payload.value, **{name: value for name, (value, _) in bounds.items()},
            }), (target, payload)
        referred = literal_owned_referent(request, ArgumentType.FILESYSTEM_PATH, nominal_class="file")
        if referred is not None and referred[0] == "delete":
            _, target = referred
            expected = RequestedEffects(required=(
                Precondition(FileEffect.REMOVED_SOURCE, "boolean", True),
                Precondition(FileEffect.TRANSFERRED_SOURCE, "boolean", False),
            ))
            return file_operation_evidence(request, source=target.source, requested=expected,
                                           observed_arguments={"path": target.value}), (target,)
        content = cls.model_fields["content"]
        delivery = addressed_text_request(request, ArgumentType.FILESYSTEM_PATH, predicate="write", preposition="to",
                                          content_field=content)
        if delivery is not None and delivery[1] is not None:
            target, payload = delivery
            expected = RequestedEffects(required=(Precondition(FileEffect.EDITED, "string", FileEdit.REPLACE.value),))
            return file_operation_evidence(request, source=target.source, requested=expected,
                                           observed_arguments={"path": target.value, "content": payload.value}), (target, payload)
        placement = literal_end_placement(request, ArgumentType.FILESYSTEM_PATH, declared_append="append", record_unit="line")
        if placement is None:
            addressed = addressed_text_request(request, ArgumentType.FILESYSTEM_PATH, predicate="append", preposition="to",
                                               content_field=content)
            if addressed is not None and addressed[1] is not None:
                destination, payload = addressed
                placement = payload, destination
        if placement is not None:
            payload, target = placement
            expected = RequestedEffects(required=(Precondition(FileEffect.EDITED, "string", FileEdit.APPEND.value),))
            return file_operation_evidence(request, source=target.source, requested=expected,
                                           observed_arguments={"path": target.value, "content": payload.value}), placement
        transfers = {name: not contract.removed_source for name, contract in FILE_OPERATION_CONTRACTS.items()
                     if contract.transferred_source}
        transfer = literal_transfer_disposition(request, ArgumentType.FILESYSTEM_PATH, transfers=transfers)
        if transfer is not None:
            source, destination, keep = transfer
            retention = (Precondition(FileEffect.SOURCE_PRESERVED, "boolean", True) if keep
                         else Precondition(FileEffect.SOURCE_PRESENT, "boolean", False))
            expected = RequestedEffects(required=(Precondition(FileEffect.TRANSFERRED_SOURCE, "boolean", True), retention))
            return file_operation_evidence(request, source=source.source, requested=expected,
                                           observed_arguments={"path": source.value, "destination": destination.value}), (source, destination)
        revision = literal_resource_revision(request, ArgumentType.FILESYSTEM_PATH, transfers=transfers)
        if revision is not None:
            source = revision.source
            arguments = {"path": source.value}
            operands = (source,)
            if (destination := revision.destination) is not None:
                arguments["destination"] = destination.value
                operands += (destination,)
                retention = (Precondition(FileEffect.SOURCE_PRESERVED, "boolean", True) if revision.retains_source
                             else Precondition(FileEffect.SOURCE_PRESENT, "boolean", False))
                conditions = (Precondition(FileEffect.TRANSFERRED_SOURCE, "boolean", True), retention)
            elif (replacement := revision.replacement) is not None:
                arguments["content"] = replacement.value
                operands += (replacement,)
                conditions = (Precondition(FileEffect.EDITED, "string", FileEdit.REPLACE.value),)
            else:
                conditions = (Precondition(FileEffect.REMOVED_SOURCE, "boolean", True),
                              Precondition(FileEffect.TRANSFERRED_SOURCE, "boolean", False))
            return file_operation_evidence(request, source=source.source, requested=RequestedEffects(required=conditions),
                                           observed_arguments=arguments), operands
        return None

    @staticmethod
    def unresolved_operand_source_kinds(field: str) -> frozenset[str]:
        """Use installed document readers to recognize a still unnamed path."""
        from core.conversation.attachments import structured_document_kinds

        return structured_document_kinds() if field == "path" else frozenset()

    @staticmethod
    def excludes_operation_effect(positive: str, denied: str) -> bool:
        """Check the selected effect against the effect the person excluded."""
        from core.skills.file_operation_effects import FILE_OPERATION_CONTRACTS, FileEdit, FileResult

        selected = FILE_OPERATION_CONTRACTS[positive]
        excluded = FILE_OPERATION_CONTRACTS[denied]
        if excluded.removed_source:
            return not selected.removed_source
        if excluded.transferred_source:
            return not selected.transferred_source or selected.removed_source
        if excluded.edit is not FileEdit.NONE:
            return selected.edit is FileEdit.NONE and not selected.transferred_source
        if excluded.result is not FileResult.NONE:
            return selected.result is FileResult.NONE
        return False

    @classmethod
    def bound_execution_arguments(cls, request: str, observed: "Inputs") -> dict[str, Any] | None:
        """Preserve the destination relation proved from the original request."""
        from core.cognition.what_each_input_is import literal_resource_revision

        given = dict(observed.given)
        if given.get("action") in {"write", "append", "patch"} and "content" not in given:
            return None
        if "destination" not in given:
            return given
        destination = observed.came_from["destination"]
        revision = literal_resource_revision(request, ArgumentType.FILESYSTEM_PATH)
        if revision is not None and revision.destination_mode is not None:
            if (revision.destination is None or revision.source.at != observed.came_from["path"].at
                    or revision.destination.at != destination.at or revision.destination.value != given["destination"]):
                return None
            mode = revision.destination_mode
        elif isinstance(relation := destination.clause_content, PrepositionalOperand):
            # A name and a containing directory are different effects. An
            # endpoint leaves the choice to the executor's filesystem observation.
            if relation.preposition == "as":
                mode = "exact"
            elif relation.preposition == "into":
                requires_container = given["action"] == "move" or destination.value.endswith("/")
                mode = "directory" if requires_container else "endpoint"
            elif relation.preposition == "to":
                mode = "directory" if destination.value.endswith("/") else "endpoint"
            else:
                return None
        else:
            return None
        stated = given.get("destination_mode")
        if stated is not None and mode != "endpoint" and stated != mode:
            return None
        given["destination_mode"] = stated or mode
        return given

    @model_validator(mode="after")
    def _requirements_for_operation(self) -> "FileOpInput":
        return self.validate_operation("action")

#: Actions that observe and change nothing.
_READING_ACTIONS = frozenset({"read", "list", "exists", "stat", "head", "tail"})


def _the_person_named_this_path(path: str) -> bool:
    """Whether this exact path appears in what the person said this turn.

    The authorisation is theirs and it is literal: the path has to be in their
    own words, not derived, expanded or guessed at by anything downstream.
    """
    wanted = str(path or "").strip()
    if not wanted:
        return False
    try:
        from core.conversation.session_scope import the_persons_own_words

        said = str(the_persons_own_words("") or "")
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug(
            "%s unavailable (%s: %s); the person's own words are unavailable, so no path is matched against them",
            "the_persons_own_words",
            type(exc).__name__,
            exc,
        )
        return False
    if not said:
        return False
    # Identity or containment, never substring.
    #
    # Testing whether the text appears in the sentence authorised every PARENT
    # of a named path, because a parent is a prefix of it — so naming anything
    # at all authorised "/". What a person authorises by naming a place is that
    # place and what is inside it.
    try:
        from core.language.named_paths import named_paths

        target = Path(os.path.realpath(wanted))
        for candidate in named_paths(said):
            named = Path(os.path.realpath(candidate))
            if target == named or target.is_relative_to(named):
                return True
    except (OSError, ValueError, ImportError) as exc:
        logger.debug(
            "%s unavailable (%s: %s); named paths could not be compared, so this path is not one the person named",
            "named_paths",
            type(exc).__name__,
            exc,
        )
        return False
    return False


class FileOperationSkill(BaseSkill):
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT

    name = "file_operation"
    description = "Read, write, append, or list files in the allowed workspace."

    #: What each action actually does.
    #:
    #: The skill's own effect_scope is state_mutation, because it CAN delete.
    #: Scoping the whole skill by its worst action meant reading a file
    #: required permission to destroy one — and every real task begins by
    #: reading something, so the cheapest safe step in computing sat behind
    #: the most dangerous grant in the system.
    ACTION_EFFECT_SCOPES = {
        "read": "read_only",
        "list": "read_only",
        "exists": "read_only",
        "write": "state_mutation",
        "append": "state_mutation",
        "patch": "state_mutation",
        "move": "state_mutation",
        "copy": "state_mutation",
        "delete": "state_mutation",
    }
    input_model = FileOpInput

    def __init__(self):
        self.logger = logging.getLogger(f"Skills.{self.name}")
        # Define allowable root (e.g. scratch dir or current dir)
        self.root_dir = os.path.realpath(os.getcwd())

    def _is_within_root(self, full_path: str) -> bool:
        root = os.path.realpath(self.root_dir)
        target = os.path.realpath(full_path)
        try:
            return os.path.commonpath([root, target]) == root
        # not a failure: a path outside the root, or one that will not resolve, is the
        # question being asked and False is the answer.
        except ValueError:
            return False

    def _safe_resolve(self, path: str, *, for_reading: bool = False) -> str:
        """Resolve path and enforce it stays within root_dir.

        Prevents path traversal via ../ or absolute paths to unauthorized areas.

        One exception, and only for reading: a path the PERSON typed in their
        own message this turn. They named it, which is the authorisation, and
        it is the same reason `diagnose_repo` may be aimed at any directory
        somebody names — a capability this tree gained precisely because
        nothing could look at a project a person pointed at.

        LIVE, 2026-08-27: "docs and source are at <path>. Read it, then
        actually use it" was refused with "resolves outside workspace" for a
        directory in the person's own sentence. Writing outside the workspace
        stays refused, because naming a place to read is not asking for it to
        be changed.
        """
        if not path:
            return os.path.realpath(self.root_dir)
        # Join relative to root and resolve symlinks
        if os.path.isabs(path):
            full = os.path.realpath(path)
        else:
            full = os.path.realpath(os.path.join(self.root_dir, path))

        # Check containment
        if not self._is_within_root(full):
            if for_reading and _the_person_named_this_path(path):
                self.logger.info(
                    "Reading %s: outside the workspace, and the person named it.", path
                )
                return full
            raise PermissionError(f"Access denied: path '{path}' resolves outside workspace")
        return full

    @staticmethod
    def _sha256_text(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _file_sha256(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    async def _file_effect(cls, full_path: str, *, expected_sha256: str = "") -> dict[str, Any]:
        import asyncio

        exists = await asyncio.to_thread(os.path.exists, full_path)
        is_file = await asyncio.to_thread(os.path.isfile, full_path) if exists else False
        evidence: dict[str, Any] = {
            "exists": exists,
            "is_file": is_file,
            "effect_verified": exists,
        }
        if is_file:
            sha256 = await asyncio.to_thread(cls._file_sha256, full_path)
            size = await asyncio.to_thread(os.path.getsize, full_path)
            evidence.update({"sha256": sha256, "bytes": size})
            if expected_sha256:
                evidence["expected_sha256"] = expected_sha256
                evidence["effect_verified"] = sha256 == expected_sha256
        elif expected_sha256:
            evidence["expected_sha256"] = expected_sha256
            evidence["effect_verified"] = False
        return evidence

    def match(self, goal: Dict[str, Any]) -> bool:
        obj = goal.get("objective", "").lower()
        return "file" in obj or "read" in obj or "write" in obj or "save" in obj or "log" in obj

    async def execute(self, params: FileOpInput, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Standard execution entry point."""
        import asyncio
        try:
            params = FileOpInput.model_validate(params)
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_input=False)
            if len(errors) == 1 and errors[0]["type"] in {"operation_arguments_missing", "operation_arguments_inactive"}:
                return {"ok": False, "error": errors[0]["msg"]}
            record_degradation("file_operation", exc)
            return {"ok": False, "error": f"Invalid input: {exc}"}
        
        action = params.action
        path = params.path
        content = params.content or ""

        # Only the actions that change nothing may reach outside the
        # workspace, and only for a path the person typed themselves.
        reading = str(action).strip().lower() in _READING_ACTIONS
        try:
            full_path = self._safe_resolve(path, for_reading=reading)
        except PermissionError as e:
            self.logger.warning("Path traversal blocked: %s", e)
            return {"ok": False, "error": str(e)}
        
        # [CONSENT INTEGRATION] Check for sensitive operations
        try:
            from core.consent import get_consent_workflow
            workflow = get_consent_workflow()
            
            # Classify operation sensitivity
            if action == "delete":
                operation_type = "delete_file"
            elif action == "write" and ("/System" in full_path or "/etc" in full_path):
                operation_type = "write_system_file"
            elif action == "write":
                operation_type = "write_file_downloads" if "Downloads" in full_path else "write_file_home"
            elif action == "read" and ("/System" in full_path or "/etc" in full_path):
                operation_type = "read_system_file"
            else:
                operation_type = None
            
            # Check consent if operation is sensitive
            if operation_type:
                has_consent = await workflow.check_consent(
                    operation_type,
                    {"path": path, "action": action}
                )
                if not has_consent:
                    return {
                        "ok": False,
                        "error": f"Operation {action} blocked: requires user approval for {path}",
                        "status": "consent_denied"
                    }
        except (ImportError, AttributeError) as exc:
            self.logger.debug("Consent workflow unavailable for file operation: %s", exc)
            
        try:
            if action == "read":
                if not await asyncio.to_thread(os.path.exists, full_path):
                    return {"ok": False, "error": f"File not found: {path}", "path": path}
                
                # A range, when one is asked for. The parameters were declared
                # for 'patch' and silently ignored here, so a model that asked
                # for lines 7-14 to get past a truncated whole-file read got the
                # same truncated whole file back, twice, and concluded the
                # section was empty (LIVE 2026-09-21).
                try:
                    data, truncated, bounds = await asyncio.to_thread(_read_indexed_text, full_path, params.start_line, params.end_line)
                except UnicodeDecodeError:
                    return {"ok": False, "error": "The requested file is not valid UTF-8 text.", "path": path}
                except OSError as exc:
                    return {"ok": False, "error": f"The requested file could not be read as a stable file ({type(exc).__name__}).",
                            "path": path}
                result = {"ok": True, "verification": "observed", "content": data, "truncated": truncated, "path": path}
                if bounds is not None:
                    result["lines"] = bounds
                    if bounds["from"] > bounds["to"]:
                        result["note"] = f"no lines in that range: the file has {bounds['of']} line(s)"
                return result
                
            elif action == "write":
                result = await ActionExecutor.execute(
                    domain=ActionDomain.FILE_WRITE,
                    action_name="file_operation.write",
                    params={"path": full_path, "text": content},
                    source="file_operation",
                )
                if not result.get("ok"):
                    return {"ok": False, "error": result.get("error", "write failed"), "path": path}
                expected_sha256 = self._sha256_text(content)
                effect = await self._file_effect(full_path, expected_sha256=expected_sha256)
                return {
                    "ok": bool(effect.get("effect_verified")),
                    "summary": f"Wrote {len(content)} bytes to {path}",
                    "path": path,
                    "criteria_results": {"file written": bool(effect.get("effect_verified"))},
                    **effect,
                }

            elif action == "append":
                result = await ActionExecutor.execute(
                    domain=ActionDomain.FILE_WRITE,
                    action_name="file_operation.append",
                    params={"path": full_path, "op": "append_line", "text": content},
                    source="file_operation",
                )
                verified = result.get("effect_verified") is True
                return {
                    **result,
                    "ok": verified,
                    "path": path,
                    **({"summary": f"Appended to {path}"} if verified else {}),
                    "criteria_results": {"file appended": verified},
                }

            elif action == "list":
                try:
                    entries, truncated = await asyncio.to_thread(_directory_entries, full_path, params.entry_kind)
                except (FileNotFoundError, NotADirectoryError):
                    return {"ok": False, "error": "Path is not a directory", "path": path}
                except OSError as exc:
                    return {"ok": False, "error": str(exc), "path": path}
                return {"ok": True, "verification": "observed", "files": entries, "truncated": truncated, "path": path}

            elif action == "exists":
                try:
                    metadata = await asyncio.to_thread(os.stat, full_path)
                except (FileNotFoundError, NotADirectoryError):
                    metadata = None
                exists = metadata is not None
                kind = None
                summary = f"{path} does not exist."
                if metadata is not None:
                    if stat.S_ISDIR(metadata.st_mode):
                        kind = "directory"
                    elif stat.S_ISREG(metadata.st_mode):
                        kind = "file"
                    else:
                        kind = "other"
                    summary = f"{path} exists." if kind == "other" else f"{path} is a {kind}."
                return {
                    "ok": True,
                    "verification": "observed",
                    "path": path,
                    "exists": exists,
                    "kind": kind,
                    "state": "present" if exists else "missing",
                    "summary": summary,
                }

            elif action == "delete":
                if await asyncio.to_thread(os.path.exists, full_path):
                    # Double-check containment before destructive ops
                    if not self._is_within_root(full_path):
                        return {"ok": False, "error": "Delete blocked: path outside workspace"}

                    is_dir = await asyncio.to_thread(os.path.isdir, full_path)
                    real_target = await asyncio.to_thread(os.path.realpath, full_path)
                    if is_dir and real_target == self.root_dir:
                        # Safety: refuse to delete root or top-level dirs
                        return {"ok": False, "error": "Cannot delete workspace root", "path": path}
                    result = await ActionExecutor.execute(
                        domain=ActionDomain.FILE_WRITE,
                        action_name="file_operation.delete",
                        params={"op": "delete", "path": full_path, "recursive": is_dir},
                        source="file_operation",
                    )
                    if not result.get("ok"):
                        return {"ok": False, "error": result.get("error", "delete failed"), "path": path}
                    exists_after = await asyncio.to_thread(os.path.exists, full_path)
                    effect_verified = not exists_after
                    return {
                        "ok": effect_verified,
                        "summary": f"Deleted {path}",
                        "path": path,
                        "exists": exists_after,
                        "effect_verified": effect_verified,
                        "criteria_results": {"path deleted": effect_verified},
                    }
                return {"ok": False, "error": "File not found", "path": path}

            elif action in _DESTINATION_ACTIONS:
                dest_path = params.destination
                if not dest_path:
                    return {"ok": False, "error": f"Missing 'destination' for {action} action"}
                try:
                    if params.destination_mode and await asyncio.to_thread((Path(self.root_dir) / dest_path).is_symlink):
                        return {"ok": False, "error": "The destination is occupied by a symlink"}
                    full_dest = self._safe_resolve(dest_path)
                except PermissionError as e:
                    return {"ok": False, "error": str(e)}

                result = await ActionExecutor.execute(
                    domain=ActionDomain.FILE_WRITE,
                    action_name=f"file_operation.{action}",
                    params={"op": action, "path": full_path, "destination": full_dest,
                            **({"destination_mode": params.destination_mode} if params.destination_mode else {})},
                    source="file_operation",
                )
                evidence = result.get("verification_evidence") or {}
                observed = evidence.get("observation") or {}
                target = observed.get("destination_state") or {}
                verified = (result.get("ok") is True and result.get("effect_verified") is True
                            and observed.get("effect_verified") is True)
                verb = "Moved" if action == "move" else "Copied"
                criterion = f"path {verb.lower()}"
                metadata = {"exists": target.get("exists"), "is_file": target.get("kind") == "file"}
                if target.get("sha256"):
                    metadata.update({"sha256": target["sha256"], "bytes": target["size"]})
                if "source_absent" in observed:
                    metadata["source_exists"] = not observed["source_absent"]
                if action == "copy":
                    metadata["source_sha256"] = target.get("sha256", "") if verified else ""
                return {
                    "ok": verified,
                    **({"summary": f"{verb} {path} to {observed['destination']}"} if verified else {
                        "error": result.get("error") or observed.get("reason") or f"Could not verify the {action} effect",
                    }),
                    "path": path,
                    "destination": dest_path,
                    "actual_destination": observed.get("destination"),
                    "criteria_results": {criterion: verified},
                    "effect_verified": verified,
                    **{key: result[key] for key in (
                        "transport_succeeded", "retry_safe", "manual_reconciliation_required", "post_action_receipt_id",
                    ) if key in result},
                    **metadata,
                }

            elif action == "patch":
                start_line = params.start_line
                end_line = params.end_line
                replacement = params.content
                
                def _patch():
                    with open(full_path, "r", encoding='utf-8', errors='ignore') as f:
                        lines = f.readlines()
                    
                    if start_line < 1 or end_line > len(lines) or start_line > end_line:
                        raise ValueError(f"Invalid line range [{start_line}, {end_line}] for file with {len(lines)} lines")
                    
                    new_lines = replacement.splitlines(keepends=True)
                    # Ensure last line has a newline if original had one
                    if new_lines and not new_lines[-1].endswith("\n"):
                        new_lines[-1] += "\n"
                        
                    lines[start_line - 1 : end_line] = new_lines
                    new_data = "".join(lines)
                    
                    # Syntax validation pre-commit
                    if full_path.endswith(".py"):
                        import py_compile
                        tmp_path = ""
                        try:
                            fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="aura_patch_")
                            os.close(fd)
                            from core.runtime.atomic_writer import atomic_write_text

                            atomic_write_text(tmp_path, new_data, encoding="utf-8")
                            py_compile.compile(tmp_path, doraise=True)
                        except py_compile.PyCompileError as e:
                            raise ValueError(f"Syntax Error introduced by patch: {e}")
                        finally:
                            if tmp_path:
                                with contextlib.suppress(OSError):
                                    os.remove(tmp_path)
                    elif full_path.endswith(".json"):
                        import json
                        try:
                            json.loads(new_data)
                        except json.JSONDecodeError as e:
                            raise ValueError(f"JSON Syntax Error introduced by patch: {e}")
                    return new_data

                try:
                    new_content = await asyncio.to_thread(_patch)
                    result = await ActionExecutor.execute(
                        domain=ActionDomain.FILE_WRITE,
                        action_name="file_operation.patch",
                        params={"path": full_path, "text": new_content},
                        source="file_operation",
                    )
                    if not result.get("ok"):
                        return {"ok": False, "error": result.get("error", "patch write failed"), "path": path}
                    expected_sha256 = self._sha256_text(new_content)
                    effect = await self._file_effect(full_path, expected_sha256=expected_sha256)
                    return {
                        "ok": bool(effect.get("effect_verified")),
                        "summary": f"Patched {path}: Replaced lines {start_line}-{end_line}",
                        "path": path,
                        "criteria_results": {"file patched": bool(effect.get("effect_verified"))},
                        **effect,
                    }
                except ValueError as ve:
                    return {"ok": False, "error": str(ve), "path": path}

        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('file_operation', e)
            self.logger.error("File Op failed: %s", e)
            return {"ok": False, "error": str(e), "path": path}
