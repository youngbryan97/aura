"""Read the durable record and its exact publication evidence together."""
from __future__ import annotations

import hashlib
import json
import stat
import uuid
from pathlib import Path
from typing import Any

from core.runtime.file_read_gateway import StableFileIdentity, open_stable_readonly_binary

MEMORY_RECORD_SCHEMA_VERSION = 2


def memory_record_identity(path: Path) -> StableFileIdentity | None:
    """Identify a regular record in its actual family directory."""
    try:
        if not stat.S_ISDIR(path.parent.lstat().st_mode):
            return None
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return StableFileIdentity.from_stat(info) if stat.S_ISREG(info.st_mode) else None


def read_committed_memory_payload(
    path: Path, *, expected: StableFileIdentity | None = None,
) -> dict[str, Any] | None:
    """Return the payload whose exact envelope was acknowledged by the gateway."""
    revision = memory_record_identity(path)
    if revision is None or (expected is not None and revision != expected):
        return None
    try:
        with open_stable_readonly_binary(path, max_bytes=revision.size) as (record, opened):
            if opened != revision:
                return None
            raw = record.read(revision.size + 1)
    except FileNotFoundError:
        return None
    if len(raw) != revision.size or revision != memory_record_identity(path):
        return None
    envelope = json.loads(raw)
    if not isinstance(envelope, dict) or not isinstance(payload := envelope.get("payload"), dict):
        return None
    schema_version = envelope.get("schema_version", 1)
    if schema_version == 1 and "memory_write_receipt_id" not in payload:
        # Records written before the receipt-bound schema retain their existing
        # recall behavior. The gateway never writes a new record in that schema.
        return payload
    if schema_version != MEMORY_RECORD_SCHEMA_VERSION:
        return None
    receipt_id = payload.get("memory_write_receipt_id")
    if not isinstance(receipt_id, str) or not receipt_id.startswith("memwr-"):
        return None
    try:
        if str(uuid.UUID(receipt_id[6:])) != receipt_id[6:]:
            return None
    except ValueError:
        return None

    from core.runtime.receipts import MemoryWriteReceipt, get_receipt_store

    receipt = get_receipt_store().get(receipt_id)
    if (isinstance(receipt, MemoryWriteReceipt) and receipt.receipt_id == receipt_id
            and receipt.family == path.parent.name and receipt.record_id == path.stem
            and receipt.schema_version == schema_version and receipt.bytes_written == len(raw)
            and receipt.metadata.get("record_sha256") == hashlib.sha256(raw).hexdigest()):
        return payload
    return None
