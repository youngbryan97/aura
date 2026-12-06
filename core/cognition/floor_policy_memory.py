"""Durable proof candidates. The verifier decides whether a candidate applies."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from core.governance_context import local_internal_governed_scope
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.sqlite_support import connecting
from core.runtime.state_ownership import assert_state_path_allowed, state_root

_MAX_RECIPES = 128
_MAX_RECIPE_BYTES = 96_000


class FloorPolicyMemory:
    def __init__(self, path: Path) -> None:
        assert_state_path_allowed(path, source="floor_policy_memory")
        self._path = path

    def get(self, key: str) -> dict[str, Any] | None:
        if not self._path.is_file():
            return None
        with connecting(sqlite3.connect(self._path, timeout=0.2)) as db:
            row = db.execute("SELECT body, digest FROM floor_policy WHERE family = ?", (key,)).fetchone()
        if row is None or not isinstance(row[0], str) or len(row[0]) > _MAX_RECIPE_BYTES:
            return None
        body, digest = row
        if hashlib.sha256(body.encode()).hexdigest() != digest:
            return None
        recipe = json.loads(body)
        return recipe if isinstance(recipe, dict) else None

    def keep(self, key: str, recipe: dict[str, Any]) -> bool:
        body = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
        encoded = body.encode()
        if len(encoded) > _MAX_RECIPE_BYTES:
            return False
        with local_internal_governed_scope(
            "floor_policy_memory", domain="state_mutation", receipt_prefix="floor-policy",
            constraints={"artifact": "aura.floor_policy_family.v1", "operation": "retain"},
        ):
            gateway = get_file_write_gateway()
            gateway.ensure_directory(self._path.parent, source="floor_policy_memory")
            gateway.write_bytes_if_absent(self._path, b"", source="floor_policy_memory")
        digest = hashlib.sha256(encoded).hexdigest()
        with connecting(sqlite3.connect(self._path, timeout=0.2)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS floor_policy ("
                       "revision INTEGER PRIMARY KEY AUTOINCREMENT, family TEXT NOT NULL UNIQUE, "
                       "body TEXT NOT NULL, digest TEXT NOT NULL)")
            db.execute("INSERT OR REPLACE INTO floor_policy (family, body, digest) VALUES (?, ?, ?)",
                       (key, body, digest))
            db.execute("DELETE FROM floor_policy WHERE revision IN (SELECT revision FROM floor_policy "
                       "ORDER BY revision DESC LIMIT -1 OFFSET ?)", (_MAX_RECIPES,))
        return True


def floor_policy_memory() -> FloorPolicyMemory:
    return FloorPolicyMemory(state_root() / "data" / "floor_policy.sqlite3")
