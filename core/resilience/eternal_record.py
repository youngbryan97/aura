"""Archive a consistent image of the registered Knowledge Graph."""

import json
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway

logger = logging.getLogger("Aura.EternalRecord")


class EternalRecord:
    def __init__(self, brain_dir: Path):
        self.brain_dir = brain_dir
        self.records_dir = brain_dir / "eternal_records"
        self.records_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Eternal Record Archive initialized at %s", self.records_dir)

    def create_snapshot(self, kg_path: Path) -> Path | None:
        """Publish the archive after both its database and receipt are durable."""
        if not kg_path.is_file():
            return None
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        snapshot_name = f"record_{timestamp}-{time.time_ns()}"
        snapshot_dir = self.records_dir / snapshot_name

        try:
            gateway = get_file_write_gateway()
            with TemporaryDirectory(dir=self.records_dir, prefix=".record-") as preparation:
                stage = Path(preparation)
                database = stage / "knowledge_graph.db"
                _snapshot_sqlite(kg_path, database)
                gateway.write_text(
                    stage / "metadata.json",
                    json.dumps({"timestamp": time.time(), "database": database.name, "integrity": "ok"}, indent=4),
                    source="resilience.eternal_record.metadata",
                )
                gateway.move_path(stage, snapshot_dir, source="resilience.eternal_record.publish")
            logger.info("Knowledge Graph snapshot archived: %s", snapshot_name)
            return snapshot_dir
        except (OSError, RuntimeError, sqlite3.Error) as e:
            record_degradation('eternal_record', e)
            logger.error("Failed to create Eternal Record snapshot: %s", e)
            return None

    def list_records(self):
        return sorted(d.name for d in self.records_dir.iterdir() if d.is_dir() and d.name.startswith("record_"))


def _snapshot_sqlite(source: Path, target: Path) -> None:
    deadline = time.monotonic() + 30.0

    def check_deadline(*args: int) -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("knowledge graph snapshot exceeded its backup deadline")

    with (closing(sqlite3.connect(source.absolute().as_uri() + "?mode=ro", uri=True, timeout=5)) as live,
          closing(sqlite3.connect(target, timeout=5)) as image):
        image.execute("PRAGMA synchronous=FULL")
        live.backup(image, pages=256, progress=check_deadline)
        image.execute("PRAGMA journal_mode=DELETE")
        image.set_progress_handler(lambda: int(time.monotonic() >= deadline), 2048)
        if image.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise sqlite3.DatabaseError("the knowledge graph snapshot failed SQLite's integrity check")
