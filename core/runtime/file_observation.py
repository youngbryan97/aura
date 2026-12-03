"""Bounded readback of one stable regular-file version."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class FileObservation:
    size: int
    sha256: str
    prefix: bytes
    suffix: bytes
    version: tuple[int, int, int, int, int]

    def matches_current_version(self, path: Path) -> bool:
        return _version(path.stat(follow_symlinks=False)) == self.version


def _version(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def observe_regular_file(
    path: Path, *, max_bytes: int | None = None, consume: Callable[[bytes], None] | None = None,
) -> FileObservation:
    """Measure a file once, capping the read at its admitted size and byte limit."""
    digest = hashlib.sha256()
    prefix = suffix = b""
    total = 0
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb", buffering=0) as handle:
        original = os.fstat(handle.fileno())
        if not stat.S_ISREG(original.st_mode):
            raise ValueError("the requested path does not name a regular file")
        size = original.st_size
        if max_bytes is not None and size > max_bytes:
            raise ValueError(f"File exceeds read limit ({size} > {max_bytes} bytes)")
        while chunk := handle.read(min(1024 * 1024, size - total + 1)):
            total += len(chunk)
            if total > size:
                if max_bytes is not None and total > max_bytes:
                    raise ValueError("file exceeded the read limit during the observation")
                raise OSError("file grew during the observation")
            digest.update(chunk)
            if len(prefix) < 16:
                prefix += chunk[:16 - len(prefix)]
            suffix = chunk[-1024:] if len(chunk) >= 1024 else (suffix + chunk)[-1024:]
            if consume is not None:
                consume(chunk)
        version = _version(original)
        try:
            named_version = _version(path.stat(follow_symlinks=False))
        except FileNotFoundError as exc:
            raise OSError("file disappeared during the observation") from exc
        if (total != size or _version(os.fstat(handle.fileno())) != version
                or named_version != version):
            raise OSError("file changed during the observation")
    return FileObservation(total, digest.hexdigest(), prefix, suffix, version)
