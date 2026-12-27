"""What a person can do to one of her memories: correct it, delete it, keep it, dispute it, call it false.

The memory panel has had these buttons for months. They were written for
another class (core/brain/semantic_memory.py) that the running system never
builds, so each of them came back with an error, and three of them did not
even show it. An outside review found that by reading the wiring (Agent Memory
Atlas, 16 November 2026). The vault is what holds her memories, so the vault
answers now.

A mark is kept in the record's metadata, by name for the readers that already
look for it (the panel, and the check in front of her latent reasoning) and in
``marked_by_a_person``. The second one matters for ``contested``. Her own
welfare check also writes ``contested`` on what it stores under strain, and she
goes on recalling those. What a person disputes she stops recalling.
"""
from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from core.governance_context import (
    get_active_governance,
    governance_runtime_active,
    require_governance,
)
from core.memory import embedding_model
from core.memory.marks_by_a_person import MARKS, marks_of, out_of_recall
from core.memory.rag import compute_term_freq, tokenize

logger = logging.getLogger("Aura.BlackHoleVault")

_CONTROL_DOMAINS = ("memory_write", "state_mutation")


class _AnswersToAPerson:
    """The verbs behind the memory panel. Lives on BlackHoleVault; see black_hole_vault.py."""

    def recallable(self) -> list[dict[str, Any]]:
        """Her memories without the ones a person has disputed or called false."""
        return [memory for memory in self._snapshot() if not out_of_recall(memory.get("metadata"))]

    def shown_on_the_panel(self, limit: int) -> dict[str, Any]:
        """The newest memories with their marks, so that a mark can be taken off again."""
        return self._as_collection(self._snapshot()[-limit:] if limit > 0 else [])

    def edit_memory(self, record_id: str, new_text: str) -> bool:
        """Put other words in place of a memory's own. Text too long for one record goes on in the next."""
        chunks = [chunk for chunk in embedding_model.chunk_for_embedding(str(new_text or "").strip()) if chunk.strip()]
        if not chunks:
            return False
        words = [{"text": chunk, "vec": compute_term_freq(tokenize(chunk))} for chunk in chunks]

        def rewrite(record: dict[str, Any]) -> list[dict[str, Any]]:
            return [{**record, **words[0]}] + [
                {**record, "metadata": deepcopy(record["metadata"]), "id": f"bhv-{uuid.uuid4().hex}", **more}
                for more in words[1:]
            ]

        return self._control(record_id, "edit", rewrite)

    def delete_memory(self, record_id: str) -> bool:
        """Take the record out of the vault. MEMORY_CARD.md and DATA_CARD.md promise that, so no copy stays behind."""
        return self._control(record_id, "delete", lambda _record: [])

    def freeze_memory(self, record_id: str, frozen: bool = True) -> bool:
        """Keep a memory as it is: not edited, merged, or pruned until it is let go again."""
        return self._mark(record_id, "freeze", "frozen", frozen)

    def contest_memory(self, record_id: str, contested: bool = True) -> bool:
        return self._mark(record_id, "contest", "contested", contested)

    def mark_false(self, record_id: str, is_false: bool = True) -> bool:
        return self._mark(record_id, "mark_false", "false", is_false)

    def get_provenance(self, record_id: str) -> dict[str, Any]:
        """Where a memory came from: the decision that let it be stored, and what was recorded of that act."""
        with self._mutation_guard():
            index = self._where_it_is(str(record_id or "").strip())
            record = None if index is None else self.memories[index]
        if record is None:
            return {}
        tags = deepcopy(dict(record.get("metadata") or {}))
        will_receipt_id = tags.get("will_receipt_id") or tags.get("receipt_id")
        receipts: list[dict[str, Any]] = []
        if will_receipt_id:
            from core.runtime.post_action_receipt import get_post_action_receipt_store

            receipts = [
                {
                    "type": "post_action",
                    "receipt_id": receipt.receipt_id,
                    "executor": receipt.executor_name,
                    "outcome": receipt.actual_outcome,
                    "welfare_transaction_id": receipt.welfare_transaction_id,
                    "body_delta": receipt.body_delta,
                    "timestamp": receipt.timestamp,
                }
                for receipt in get_post_action_receipt_store().get_by_will_id(will_receipt_id)
            ]
        return {**self._as_shown(record, tags), "will_receipt_id": will_receipt_id, "receipts": receipts}

    def list_memory_records(self) -> list[dict[str, Any]]:
        """Everything the vault holds, with its marks, for the panel's export."""
        return [self._as_shown(record, deepcopy(dict(record.get("metadata") or {}))) for record in self._snapshot()]

    # ── How a change is made ────────────────────────────────────────

    def _as_shown(self, record: Mapping[str, Any], tags: dict[str, Any]) -> dict[str, Any]:
        created = record.get("created")
        return {
            "id": self._memory_id(record),
            "text": record.get("text"),
            "timestamp": created / 1000.0 if isinstance(created, (int, float)) else None,
            "tags": tags,
        }

    def _where_it_is(self, record_id: str) -> int | None:
        """The record at this address, or none where two of the old timestamp addresses are the same."""
        if not record_id:
            return None
        for name in ("id", "created"):
            found = [index for index, memory in enumerate(self.memories) if str(memory.get(name) or "") == record_id]
            if found:
                return found[0] if len(found) == 1 else None
        return None

    def _mark(self, record_id: str, operation: str, mark: str, on: bool) -> bool:
        def put(record: dict[str, Any]) -> list[dict[str, Any]]:
            metadata = record["metadata"]
            metadata[mark] = bool(on)
            metadata[MARKS] = sorted(marks_of(metadata) | {mark} if on else marks_of(metadata) - {mark})
            return [record]

        return self._control(record_id, operation, put)

    def _control(
        self, record_id: str, operation: str, change: Callable[[dict[str, Any]], list[dict[str, Any]]],
    ) -> bool:
        if governance_runtime_active():
            require_governance(f"black_hole_vault.{operation}", strict=True, allowed_domains=_CONTROL_DOMAINS)
        if not self._ensure_ready():
            raise RuntimeError("black hole vault has no admitted key")
        decision = get_active_governance()
        with self._mutation_guard():
            index = self._where_it_is(str(record_id or "").strip())
            if index is None:
                return False
            # Readers hold on to records they were given, so a change makes a new one.
            record = {**self.memories[index], "metadata": deepcopy(dict(self.memories[index].get("metadata") or {}))}
            if operation != "freeze" and "frozen" in marks_of(record["metadata"]):
                logger.warning("BlackHoleVault: %s refused, the memory is frozen.", operation)
                return False
            record["metadata"].update(last_control_operation=operation, last_control_timestamp=time.time())
            if decision is not None:
                record["metadata"].update(last_control_receipt_id=decision.receipt_id, last_control_source=decision.source)
            self.memories[index:index + 1] = change(record)
            self._dirty = True
        self._save_vault()
        logger.info("BlackHoleVault: %s applied to one memory.", operation)
        return True
