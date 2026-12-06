"""core/capabilities/file_broker.py — Sandboxed File Operations
================================================================
All file operations go through this broker.

Enforces allowlist: ~/Documents/Aura, ~/Desktop/Aura, ~/Downloads,
system temporary Aura paths, ~/.aura/data. Handles special characters, versioning,
rollback, and produces receipts for every operation.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Iterator, List, Optional, Tuple

from core.container import ServiceContainer
from core.governance_context import local_internal_governed_scope
from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.file_observation import FileObservation, observe_regular_file
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.subprocess_gateway import get_subprocess_gateway
from core.runtime.task_ownership import drain_owned_awaitable

logger = logging.getLogger("Aura.FileBroker")

# Resource bounds so a read/hash/list cannot load an arbitrarily large file or
# directory into memory.
_MAX_READ_BYTES = 32 * 1024 * 1024      # 32 MB text/binary read + hash ceiling
_MAX_LIST_ENTRIES = 5000
_MAX_ROLLBACK_BYTES = _MAX_READ_BYTES

# Filesystem errors raised by pathlib/shutil AND the governed gateway
# (RuntimeError / policy exceptions) — the write methods previously caught only
# OSError and let governance failures escape the result contract.
_FS_ERRORS = (OSError, shutil.Error, RuntimeError, ValueError)


@dataclass
class FileOperation:
    """Record of a file operation for rollback."""
    operation: str       # "create", "move", "copy", "delete", "write"
    source: str
    destination: str = ""
    backup: BinaryIO | None = None
    replaced: FileObservation | None = None
    published: FileObservation | None = None
    timestamp: float = field(default_factory=lambda: time.time())


class SandboxedFileBroker:
    """All file operations go through this broker.

    Features:
    - Allowlist enforcement (only approved directories)
    - Path sanitization (special chars, traversal prevention)
    - Rollback support (undo last N operations)
    - File versioning (auto-version if file exists)
    - Receipt generation for audit
    """

    # Allowed root directories (expanded at runtime)
    ALLOWED_ROOTS = [
        "~/Documents/Aura",
        "~/Desktop/Aura",
        "~/Downloads",
        "~/.aura/data",
    ]
    TEMP_PREFIX = "aura_"

    def __init__(self) -> None:
        self._operations: List[FileOperation] = []
        self._max_operations = 200
        self._rollback_bytes = 0
        self._expanded_roots: List[Path] = []
        self._started = False
        self._read_health = ComponentHealth(None, "no complete broker file read has been observed yet")
        # Serializes version selection + the rollback journal against
        # concurrent writers/rollbacks.
        self._lock = threading.RLock()

    async def start(self) -> None:
        if self._started:
            return
        self._expanded_roots = [
            Path(os.path.expanduser(r)) for r in self.ALLOWED_ROOTS
        ]
        ServiceContainer.register_instance("file_broker", self, required=False)
        self._started = True
        logger.info(
            "SandboxedFileBroker ONLINE — allowed roots: %s",
            [str(r) for r in self._expanded_roots],
        )

    def _is_allowed(self, path: Path) -> bool:
        """Check if a path is within an allowed root."""
        return self._resolve_allowed(path) is not None

    def _resolve_allowed(self, path: Path) -> Optional[Path]:
        """Resolve a path and return it ONLY if it is within an allowed root.

        Returning the RESOLVED path (and using it for the subsequent operation)
        closes the check-vs-use gap: authorization and mutation act on the same
        canonicalized path instead of re-deriving an unresolved one.
        """
        try:
            resolved = path.resolve()
        # not a failure: a path that will not resolve cannot be authorized, and None
        # refuses rather than acting on an unresolved one.
        except (OSError, RuntimeError, ValueError):
            return None
        roots = self._expanded_roots or [Path(os.path.expanduser(r)) for r in self.ALLOWED_ROOTS]
        for root in roots:
            try:
                resolved.relative_to(root.resolve())
                return resolved
            except (ValueError, OSError):
                continue
        try:
            relative_to_temp = resolved.relative_to(Path(tempfile.gettempdir()).resolve())
            if relative_to_temp.parts and relative_to_temp.parts[0].startswith(self.TEMP_PREFIX):
                return resolved
        # not a failure: a path that is not there, or outside what was asked about, is
        # the answer rather than a fault.
        except ValueError:
            return None
        return None

    @staticmethod
    def sanitize_name(name: str) -> str:
        """Sanitize a filename for safe filesystem use.

        Handles apostrophes, special chars, and length limits.
        """
        # Replace problematic chars but keep common ones
        sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name)
        # Keep apostrophes but escape them for shell safety
        sanitized = sanitized.strip(". ")
        # Truncate to reasonable length
        if len(sanitized) > 200:
            sanitized = sanitized[:200]
        return sanitized or "unnamed"

    def _record_op(self, op: FileOperation) -> None:
        with self._lock:
            self._operations.append(op)
            if op.replaced is not None:
                self._rollback_bytes += op.replaced.size
            while len(self._operations) > self._max_operations or self._rollback_bytes > _MAX_ROLLBACK_BYTES:
                self._release_backup(self._operations.pop(0))

    def _release_backup(self, op: FileOperation) -> None:
        if op.backup is not None and op.replaced is not None:
            self._rollback_bytes -= op.replaced.size
            op.backup.close()

    async def _mutate(
        self, operation: str, apply: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        def run() -> Dict[str, Any]:
            with self._lock:
                try:
                    return apply()
                except _FS_ERRORS as exc:
                    return {"success": False, "error": str(exc)}

        drained = await drain_owned_awaitable(
            asyncio.to_thread(run), name=operation, owner="file_broker",
        )
        result = drained.task.result()
        if drained.cancellation is not None:
            raise drained.cancellation
        return result

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    async def create_folder(self, path: str) -> Dict[str, Any]:
        """Create a folder, including parent directories."""
        p = self._resolve_allowed(Path(path).expanduser())
        if p is None:
            return {"success": False, "error": f"Path not in allowlist: {path}"}

        try:
            already_existed = await asyncio.to_thread(p.exists)
            with local_internal_governed_scope("capabilities.file_broker.create_folder", domain="file_write"):
                await asyncio.to_thread(lambda: p.mkdir(parents=True, exist_ok=True))
            # Only record ownership (for rollback) when THIS call created the
            # directory — a pre-existing folder must not be deletable by a later
            # rollback of an operation that did not create it.
            if not already_existed:
                self._record_op(FileOperation("create", str(p)))
            return {"success": True, "path": str(p), "created": not already_existed}
        except _FS_ERRORS as e:
            return {"success": False, "error": str(e)}

    async def write_file(self, path: str, content: str, overwrite: bool = False) -> Dict[str, Any]:
        """Write UTF-8 text through the same publication path as other bytes."""
        return await self._write(path, content.encode("utf-8"), overwrite, source="file_broker.write_file")

    async def write_bytes(self, path: str, data: bytes, overwrite: bool = False) -> Dict[str, Any]:
        """Publish bytes and return the observed version."""
        return await self._write(path, data, overwrite, source="file_broker.write_bytes")

    async def _write(self, path: str, data: bytes, overwrite: bool, *, source: str) -> Dict[str, Any]:
        target = self._resolve_allowed(Path(path).expanduser())
        if target is None:
            return {"success": False, "error": f"Path not in allowlist: {path}"}
        if len(data) > _MAX_READ_BYTES:
            return {"success": False, "error": f"Content exceeds write limit ({len(data)} bytes)"}
        payload = bytes(data)
        return await self._mutate(source, functools.partial(self._publish, target, payload, overwrite, source=source))

    def _publish(self, target: Path, payload: bytes, overwrite: bool, *, source: str) -> Dict[str, Any]:
        gateway = get_file_write_gateway()
        backup: BinaryIO | None = None
        replaced = None
        try:
            if overwrite:
                backup = tempfile.TemporaryFile(mode="w+b")
                try:
                    replaced = observe_regular_file(
                        target, max_bytes=min(_MAX_READ_BYTES, _MAX_ROLLBACK_BYTES), consume=backup.write,
                    )
                except FileNotFoundError:
                    # An overwrite with no previous version uses no-clobber publication.
                    pass

            if replaced is not None:
                if not replaced.matches_current_version(target):
                    raise OSError("original changed before overwrite")
                gateway.write_bytes(target, payload, source=source)
            elif overwrite:
                if not gateway.write_bytes_if_absent(target, payload, source=source):
                    raise FileExistsError("another writer published the file before this write")
            else:
                target = self._publish_new_version(target, payload, source=source)

            observed = self._observe_written_bytes(target, payload)
            self._record_op(FileOperation(
                "write", str(target), backup=backup if replaced is not None else None,
                replaced=replaced, published=observed,
            ))
            if replaced is not None:
                backup = None  # The journal owns this snapshot now.
            return {"success": True, "path": str(target), "size": observed.size, "hash": observed.sha256}
        finally:
            if backup is not None:
                backup.close()

    def _observe_written_bytes(self, path: Path, payload: bytes) -> FileObservation:
        observed = observe_regular_file(path, max_bytes=len(payload))
        if observed.size != len(payload) or observed.sha256 != hashlib.sha256(payload).hexdigest():
            raise OSError("published file differs from the requested bytes")
        return observed

    def _publish_new_version(self, target: Path, payload: bytes, *, source: str) -> Path:
        gateway = get_file_write_gateway()
        for candidate in self._version_candidates(target):
            if gateway.write_bytes_if_absent(candidate, payload, source=source):
                return candidate
        raise FileExistsError("all version names were taken during publication")

    @staticmethod
    def _version_candidates(target: Path) -> Iterator[Path]:
        if not os.path.lexists(target):
            yield target
        for version in range(2, 100):
            candidate = target.with_name(f"{target.stem}_v{version}{target.suffix}")
            if not os.path.lexists(candidate):
                yield candidate
        yield target.with_name(f"{target.stem}_{uuid.uuid4().hex}{target.suffix}")

    async def move_file(self, source: str, destination: str) -> Dict[str, Any]:
        """Move a file, with rollback support. BOTH ends must be allowlisted."""
        # The SOURCE must be allowlisted too — validating only the destination
        # let move_file remove arbitrary host files (and copy_file exfiltrate
        # them into an allowed location).
        src = self._resolve_allowed(Path(source).expanduser())
        if src is None:
            return {"success": False, "error": f"Source not in allowlist: {source}"}
        dst = self._resolve_allowed(Path(destination).expanduser())
        if dst is None:
            return {"success": False, "error": f"Destination not in allowlist: {destination}"}
        if not await asyncio.to_thread(src.exists):
            return {"success": False, "error": f"Source not found: {source}"}

        try:
            with self._lock:
                if dst.exists():
                    dst = self._version_path(dst)
            with local_internal_governed_scope("capabilities.file_broker.move", domain="file_write"):
                await asyncio.to_thread(lambda: dst.parent.mkdir(parents=True, exist_ok=True))
                await asyncio.to_thread(shutil.move, str(src), str(dst))
            self._record_op(FileOperation("move", str(src), str(dst)))
            return {"success": True, "source": str(src), "destination": str(dst)}
        except _FS_ERRORS as e:
            return {"success": False, "error": str(e)}

    async def copy_file(self, source: str, destination: str) -> Dict[str, Any]:
        """Copy a file. BOTH ends must be allowlisted."""
        src = self._resolve_allowed(Path(source).expanduser())
        if src is None:
            return {"success": False, "error": f"Source not in allowlist: {source}"}
        dst = self._resolve_allowed(Path(destination).expanduser())
        if dst is None:
            return {"success": False, "error": f"Destination not in allowlist: {destination}"}
        if not await asyncio.to_thread(src.exists):
            return {"success": False, "error": f"Source not found: {source}"}

        try:
            with self._lock:
                if dst.exists():
                    dst = self._version_path(dst)
            with local_internal_governed_scope("capabilities.file_broker.copy", domain="file_write"):
                await asyncio.to_thread(lambda: dst.parent.mkdir(parents=True, exist_ok=True))
                await asyncio.to_thread(shutil.copy2, str(src), str(dst))
            self._record_op(FileOperation("copy", str(src), str(dst)))
            return {"success": True, "source": str(src), "destination": str(dst)}
        except _FS_ERRORS as e:
            return {"success": False, "error": str(e)}

    async def read_file(self, path: str) -> Dict[str, Any]:
        """Read a text file — allowlist-enforced and size-bounded."""
        p = self._resolve_allowed(Path(path).expanduser())
        if p is None:
            return {"success": False, "error": f"Path not in allowlist: {path}"}

        def _read() -> Dict[str, Any]:
            data = bytearray()
            self._observe_file(p, data.extend)
            content = data.decode("utf-8", errors="replace")
            return {"success": True, "content": content, "size": len(data)}

        try:
            return await asyncio.to_thread(_read)
        except FileNotFoundError:
            return {"success": False, "error": f"File not found: {path}"}
        except _FS_ERRORS as e:
            if isinstance(e, OSError):
                self._read_health = ComponentHealth(None, "the latest broker file read could not be verified").at_sample()
            return {"success": False, "error": str(e)}

    async def file_exists(self, path: str) -> bool:
        p = self._resolve_allowed(Path(path).expanduser())
        if p is None:
            return False
        return await asyncio.to_thread(p.exists)

    async def file_hash(self, path: str) -> str:
        """Compute the full SHA256 hash of an allowlisted file."""
        p = self._resolve_allowed(Path(path).expanduser())
        if p is None:
            return ""

        try:
            observed = await asyncio.to_thread(self._observe_file, p)
            return observed.sha256
        except FileNotFoundError:
            return ""
        except _FS_ERRORS as exc:
            if isinstance(exc, OSError):
                self._read_health = ComponentHealth(None, "the latest broker file hash could not be verified").at_sample()
            return ""

    def _observe_file(self, path: Path, consume: Callable[[bytes], None] | None = None) -> FileObservation:
        observed = observe_regular_file(path, max_bytes=_MAX_READ_BYTES, consume=consume)
        self._read_health = ComponentHealth(1.0, "the broker completed a bounded read of a stable file").at_sample()
        return observed

    async def list_dir(self, path: str) -> Dict[str, Any]:
        """List directory contents — allowlist-enforced and entry-bounded."""
        p = self._resolve_allowed(Path(path).expanduser())
        if p is None:
            return {"success": False, "error": f"Path not in allowlist: {path}"}

        def _list() -> Dict[str, Any]:
            if not p.exists():
                return {"success": False, "error": f"Directory not found: {path}"}
            if not p.is_dir():
                return {"success": False, "error": f"Not a directory: {path}"}
            entries = []
            truncated = False
            for entry in sorted(p.iterdir()):
                if len(entries) >= _MAX_LIST_ENTRIES:
                    truncated = True
                    break
                try:
                    is_dir = entry.is_dir()
                    entries.append({
                        "name": entry.name,
                        "is_dir": is_dir,
                        "size": entry.stat().st_size if entry.is_file() else 0,
                    })
                except OSError:
                    continue
            return {"success": True, "entries": entries, "count": len(entries), "truncated": truncated}

        try:
            return await asyncio.to_thread(_list)
        except _FS_ERRORS as e:
            return {"success": False, "error": str(e)}

    async def reveal_in_finder(self, path: str) -> bool:
        """Open Finder and highlight the file — allowlist-enforced."""
        p = self._resolve_allowed(Path(path).expanduser())
        if p is None:
            logger.warning("reveal_in_finder refused non-allowlisted path: %s", path)
            return False
        proc = None
        try:
            proc = await get_subprocess_gateway().spawn_async(
                ["open", "-R", str(p)],
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                source="file_broker.reveal_in_finder",
                accelerator_capability="none",
            )
            await asyncio.wait_for(proc.wait(), timeout=5.0)
            return proc.returncode == 0
        # not a failure: the reveal did not run, or did not finish; the child is reaped
        # below and False says it did not happen.
        except (OSError, asyncio.TimeoutError):
            # Terminate + reap the child on timeout so it is not orphaned.
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                # not a failure: a process already gone is the state this is reaching.
                except (OSError, asyncio.TimeoutError, ProcessLookupError):
                    pass
            return False

    # ------------------------------------------------------------------
    # Rollback
    # ------------------------------------------------------------------

    async def rollback_last(self) -> Dict[str, Any]:
        """Undo the last file operation."""
        return await self._mutate("file_broker.rollback_last", self._rollback_newest)

    def _rollback_newest(self) -> Dict[str, Any]:
        """Undo the newest operation, run under the broker's lock off the loop."""
        if not self._operations:
            return {"success": False, "error": "No operations to rollback"}
        op = self._operations[-1]
        result = self._apply_rollback(op)
        if result.get("success"):
            self._release_backup(self._operations.pop())
        return result

    def _apply_rollback(self, op: FileOperation) -> Dict[str, Any]:
        if op.operation == "move":
            if Path(op.destination).exists() and not Path(op.source).exists():
                shutil.move(op.destination, op.source)
                return {"success": True, "rolled_back": f"move {op.destination} → {op.source}"}
            return {"success": False, "error": "move rollback preconditions not met"}
        if op.operation == "copy":
            if Path(op.destination).exists():
                os.remove(op.destination)
                return {"success": True, "rolled_back": f"removed copy {op.destination}"}
            return {"success": False, "error": "copy destination missing"}
        if op.operation == "create":
            if Path(op.source).exists() and Path(op.source).is_dir():
                try:
                    Path(op.source).rmdir()  # only removes if empty
                    return {"success": True, "rolled_back": f"removed folder {op.source}"}
                # not a failure: a folder that will not rmdir is not empty, which is what this
                # reports to the caller.
                except OSError:
                    return {"success": False, "error": "Folder not empty"}
            return {"success": False, "error": "folder missing"}
        if op.operation == "write":
            target = Path(op.source)
            if self._resolve_allowed(target) != target:
                return {"success": False, "error": "write target is no longer in the allowlist"}
            if op.published is None or not op.published.matches_current_version(target):
                return {"success": False, "error": "write target changed after publication"}
            if op.backup is None or op.replaced is None:
                if not get_file_write_gateway().delete_file(target, source="file_broker.rollback_last"):
                    return {"success": False, "error": "written file disappeared before rollback"}
                return {"success": True, "rolled_back": f"removed {target}"}

            op.backup.seek(0)
            original = op.backup.read(op.replaced.size + 1)
            if len(original) != op.replaced.size or hashlib.sha256(original).hexdigest() != op.replaced.sha256:
                raise OSError("rollback snapshot does not match the original version")
            if not op.published.matches_current_version(target):
                raise OSError("write target changed while preparing the restore")
            get_file_write_gateway().write_bytes(target, original, source="file_broker.rollback_last")
            restored = self._observe_written_bytes(target, original)
            for previous in reversed(self._operations[:-1]):
                if previous.operation == "write" and previous.source == op.source:
                    if previous.published == op.replaced:
                        previous.published = restored
                    break
            return {"success": True, "rolled_back": f"restored original {target}"}
        return {"success": False, "error": f"Cannot rollback {op.operation}"}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _version_path(self, path: Path) -> Path:
        """Add version suffix to avoid overwriting."""
        stem = path.stem
        suffix = path.suffix
        parent = path.parent
        for v in range(2, 100):
            candidate = parent / f"{stem}_v{v}{suffix}"
            if not candidate.exists():
                return candidate
        return parent / f"{stem}_{int(time.time())}{suffix}"

    def get_status(self) -> Dict[str, Any]:
        return {
            "operations": len(self._operations),
            "rollback_bytes": self._rollback_bytes,
            "allowed_roots": [str(r) for r in self._expanded_roots],
        }

    def observe_health(self) -> ComponentHealth:
        """The last directly observed read of an allowed file, with its sample time."""
        return self._read_health


_instance: Optional[SandboxedFileBroker] = None


def get_file_broker() -> SandboxedFileBroker:
    global _instance
    if _instance is None:
        _instance = SandboxedFileBroker()
    return _instance


__all__ = ["SandboxedFileBroker", "get_file_broker"]
