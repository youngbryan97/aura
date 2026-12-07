"""Read the durable record and its exact publication evidence together."""
from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

MEMORY_RECORD_SCHEMA_VERSION = 2


def read_committed_memory_payload(path: Path) -> dict[str, Any] | None:
    """Return the payload whose exact envelope was acknowledged by the gateway."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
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
