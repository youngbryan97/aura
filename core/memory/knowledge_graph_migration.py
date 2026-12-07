"""Reconcile the legacy graph file with the registered graph's SQLite schema."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

_GRAPH_TABLES = ("knowledge", "people", "skills", "learning_goals", "questions", "relationships")


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _layout(connection: sqlite3.Connection, schema: str, table: str) -> dict[str, int]:
    return dict(connection.execute("SELECT name, pk FROM pragma_table_info(?, ?)", (table, schema)))


def _restore_table(connection: sqlite3.Connection, table: str) -> dict[str, int] | None:
    source = _layout(connection, "legacy", table)
    if not source:
        return None
    target = _layout(connection, "main", table)
    name = _identifier(table)
    source_count = connection.execute(f"SELECT COUNT(*) FROM legacy.{name}").fetchone()[0]
    keys = {column: order for column, order in target.items() if order}
    if not keys or not target.keys() <= source.keys() or keys != {column: order for column, order in source.items() if order}:
        return {"schema_unresolved": source_count}

    columns = tuple(_identifier(column) for column in target)
    primary = tuple(_identifier(key) for key in keys)
    same_key = " AND ".join(f"current.{key} = prior.{key}" for key in primary)
    valid_key = " AND ".join(f"prior.{key} IS NOT NULL" for key in primary)
    changed = " OR ".join(f"current.{column} IS NOT prior.{column}" for column in columns)
    overlap = connection.execute(
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {changed}) "
        f"FROM legacy.{name} AS prior JOIN main.{name} AS current ON {same_key}"
    ).fetchone()
    inserted = connection.execute(
        f"INSERT INTO main.{name} ({', '.join(columns)}) "
        f"SELECT {', '.join('prior.' + column for column in columns)} FROM legacy.{name} AS prior "
        f"WHERE {valid_key} AND NOT EXISTS (SELECT 1 FROM main.{name} AS current WHERE {same_key})"
    ).rowcount
    return {"imported": inserted, "retained_overlap": overlap[0], "conflicts": overlap[1],
            "invalid_identity": source_count - overlap[0] - inserted}


def reconcile_legacy_graph(destination: Path, legacy: Path) -> dict[str, dict[str, int]] | None:
    """Import compatible rows once, preserving current values and the original file."""
    if not legacy.is_file():
        return None
    if legacy.is_symlink() or destination.samefile(legacy):
        raise ValueError("the legacy graph must be a separate regular database")
    with closing(sqlite3.connect(destination.absolute().as_uri() + "?mode=rw", uri=True, timeout=5)) as connection:
        connection.execute("ATTACH DATABASE ? AS legacy", (legacy.absolute().as_uri() + "?mode=ro",))
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS main.legacy_graph_reconciliation ("
                "source TEXT PRIMARY KEY, report TEXT NOT NULL, completed_at REAL NOT NULL)"
            )
            if connection.execute(
                "SELECT 1 FROM main.legacy_graph_reconciliation WHERE source = ?", (legacy.name,),
            ).fetchone():
                return None
            report = {
                table: result for table in _GRAPH_TABLES
                if (result := _restore_table(connection, table)) is not None
            }
            connection.execute(
                "INSERT INTO main.legacy_graph_reconciliation VALUES (?, ?, unixepoch())",
                (legacy.name, json.dumps(report, sort_keys=True)),
            )
            return report
