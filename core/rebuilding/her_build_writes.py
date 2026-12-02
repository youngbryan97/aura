"""Her build's writes, through the file gateway in a governed scope of their own (Master Todo Q06).

The pages she builds, the records beside them, their folders and her scratch files are hers to keep, in her state
(core/runtime/her_writes.py).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Any

from core.runtime.her_writes import governed as _governed

__all__ = ["a_folder_for", "governed"]


_bounded_writes = Lock()
_build_storage_check: ContextVar[Callable[[Path, int], None] | None] = ContextVar("build_storage_check", default=None)


@contextmanager
def bounded_build_storage(check: Callable[[Path, int], None]) -> Iterator[None]:
    token = _build_storage_check.set(check)
    try:
        yield
    finally:
        _build_storage_check.reset(token)


def governed(operation: str, path: Path, *args: Any, **kwargs: Any) -> Any:
    check = _build_storage_check.get()
    if check is not None and operation in {"write_text", "write_bytes", "ensure_directory"}:
        payload = args[0] if args else b""
        size = len(payload.encode("utf-8")) if isinstance(payload, str) else len(payload)
        with _bounded_writes:
            check(Path(path), size)
            return _governed(operation, path, *args, **kwargs)
    return _governed(operation, path, *args, **kwargs)


def a_folder_for(path: Path, *, source: str = "rebuilding_a_program") -> None:
    """Make the folder ``path`` goes in when it is not there. A folder that is there is left as it is: the gateway
    makes a folder private, and a page may be written beside other files, in a folder that is not hers alone."""
    if not path.parent.is_dir():
        governed("ensure_directory", path.parent, source=source)
