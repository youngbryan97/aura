"""Durable proof candidates. The verifier decides whether a candidate applies."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from itertools import chain, islice
from pathlib import Path
from typing import Any

from core.governance_context import local_internal_governed_scope
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.sqlite_support import connecting
from core.runtime.state_ownership import assert_state_path_allowed, state_root

_MAX_RECIPES = 128
_MAX_PER_FAMILY = 4
_MAX_RECIPE_BYTES = 96_000


class FloorPolicyMemory:
    def __init__(self, path: Path) -> None:
        assert_state_path_allowed(path, source="floor_policy_memory")
        self._path = path

    def get(self, key: str) -> dict[str, Any] | None:
        return next(iter(self.candidates(key)), None)

    @staticmethod
    def _tables(db: sqlite3.Connection) -> set[str]:
        return {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}

    def candidates(self, key: str) -> tuple[dict[str, Any], ...]:
        """Read recent distinct recipes, including stores written by an earlier worker."""
        if not self._path.is_file():
            return ()
        with connecting(sqlite3.connect(self._path, timeout=0.2)) as db:
            tables = self._tables(db)
            if "floor_policy_candidates" in tables:
                rows = db.execute(
                    "SELECT body, digest FROM floor_policy_candidates WHERE family = ? ORDER BY revision DESC LIMIT ?",
                    (key, _MAX_PER_FAMILY),
                ).fetchall()
            elif "floor_policy" in tables:
                rows = db.execute("SELECT body, digest FROM floor_policy WHERE family = ?", (key,)).fetchall()
            else:
                return ()
        return tuple(recipe for body, digest in rows if (recipe := self._valid_recipe(body, digest)) is not None)

    @staticmethod
    def _valid_recipe(body: str, digest: str) -> dict[str, Any] | None:
        if not isinstance(body, str) or len(body) > _MAX_RECIPE_BYTES:
            return None
        encoded = body.encode()
        if len(encoded) > _MAX_RECIPE_BYTES or hashlib.sha256(encoded).hexdigest() != digest:
            return None
        try:
            recipe = json.loads(body)
        except (ValueError, RecursionError):
            return None
        return recipe if isinstance(recipe, dict) else None

    def recent(
        self, admits: Callable[[str, dict[str, Any]], bool], *, limit: int = _MAX_PER_FAMILY,
    ) -> tuple[dict[str, Any], ...]:
        """Return only admitted families, at most one current recipe per family."""
        if limit <= 0 or not self._path.is_file():
            return ()
        selected = []
        seen = set()
        with connecting(sqlite3.connect(self._path, timeout=0.2)) as db:
            if "floor_policy_candidates" not in self._tables(db):
                return ()
            rows = db.execute(
                "SELECT family, body, digest FROM floor_policy_candidates "
                "WHERE length(CAST(body AS BLOB)) <= ? ORDER BY revision DESC LIMIT ?",
                (_MAX_RECIPE_BYTES, _MAX_RECIPES),
            )
            for family, body, digest in rows:
                if family in seen:
                    continue
                seen.add(family)
                recipe = self._valid_recipe(body, digest)
                if recipe is not None and admits(family, recipe):
                    selected.append(recipe)
                    if len(selected) == limit:
                        break
        return tuple(selected)

    def analogues(
        self, key: str, structure: str, *, limit: int = _MAX_PER_FAMILY,
        compatible: Callable[[dict[str, Any]], bool] | None = None,
        accepts_unindexed: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Filter candidates, including admitted older rows, before spending the limit."""
        if not self._path.is_file():
            return ()
        limit = min(_MAX_RECIPES, max(1, limit))
        ranks: list[list[dict[str, Any]]] = [[] for _ in range(_MAX_PER_FAMILY)]
        family_sizes: dict[str, int] = {}
        with connecting(sqlite3.connect(self._path, timeout=0.2)) as db:
            columns = {column[1] for column in db.execute("PRAGMA table_info(floor_policy_candidates)")}
            if "structure" not in columns:
                return ()
            condition = "structure = ?" if accepts_unindexed is None else "(structure = ? OR structure IS NULL)"
            rows = db.execute(
                f"SELECT family, body, digest, structure FROM floor_policy_candidates WHERE {condition} AND family <> ? "
                "AND length(CAST(body AS BLOB)) <= ? ORDER BY revision DESC LIMIT ?",
                (structure, key, _MAX_RECIPE_BYTES, _MAX_RECIPES),
            )
            for family, body, digest, indexed_as in rows:
                recipe = self._valid_recipe(body, digest)
                if recipe is None or (compatible is not None and not compatible(recipe)):
                    continue
                if indexed_as is None and (accepts_unindexed is None or not accepts_unindexed(family, recipe)):
                    continue
                rank = family_sizes.get(family, 0)
                if rank >= _MAX_PER_FAMILY:
                    continue
                ranks[rank].append(recipe)
                family_sizes[family] = rank + 1
                if len(ranks[0]) == limit:
                    return tuple(ranks[0])
        return tuple(islice(chain.from_iterable(ranks), limit))

    def keep(self, key: str, recipe: dict[str, Any], *, structure: str | None = None) -> bool:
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
            db.execute("BEGIN IMMEDIATE")
            tables = self._tables(db)
            db.execute("CREATE TABLE IF NOT EXISTS floor_policy_candidates ("
                       "revision INTEGER PRIMARY KEY AUTOINCREMENT, family TEXT NOT NULL, "
                       "body TEXT NOT NULL, digest TEXT NOT NULL, structure TEXT, UNIQUE (family, digest))")
            columns = {column[1] for column in db.execute("PRAGMA table_info(floor_policy_candidates)")}
            if "structure" not in columns:
                db.execute("ALTER TABLE floor_policy_candidates ADD COLUMN structure TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS floor_policy_structure ON floor_policy_candidates (structure, revision)")
            if "floor_policy" in tables and "floor_policy_candidates" not in tables:
                db.execute("INSERT INTO floor_policy_candidates (family, body, digest) "
                           "SELECT family, body, digest FROM floor_policy ORDER BY revision")
            db.execute("INSERT OR REPLACE INTO floor_policy_candidates (family, body, digest, structure) VALUES (?, ?, ?, ?)",
                       (key, body, digest, structure))
            db.execute("DELETE FROM floor_policy_candidates WHERE revision IN (SELECT revision FROM floor_policy_candidates "
                       "WHERE family = ? ORDER BY revision DESC LIMIT -1 OFFSET ?)", (key, _MAX_PER_FAMILY))
            db.execute("DELETE FROM floor_policy_candidates WHERE revision IN (SELECT revision FROM floor_policy_candidates "
                       "ORDER BY revision DESC LIMIT -1 OFFSET ?)", (_MAX_RECIPES,))
        return True


def floor_policy_memory() -> FloorPolicyMemory:
    return FloorPolicyMemory(state_root() / "data" / "floor_policy.sqlite3")
