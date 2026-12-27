"""Pressing a button on the memory panel changes the memory she has.

The buttons were wired to a class the running system never builds. Edit,
Delete, Freeze, Contest, Mark False, Provenance and Export all came back with
an error. These tests go through the same routes the panel calls, to the same
vault the provider registers.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.container import ServiceContainer
from core.memory.black_hole_vault import BlackHoleVault
from core.memory.marks_by_a_person import marks_of
from core.memory.semantic_defrag import SemanticDefragmenter
from interface.routes import memory as routes

PANEL = Path(__file__).resolve().parents[1] / "interface" / "static" / "memory_panel.html"
KETTLE = "The kettle is kept on the top shelf of the pantry."


@pytest.fixture
def vault(tmp_path):
    vault = BlackHoleVault(str(tmp_path / "vault"))
    vault.add_memory(KETTLE, {"source": "a visit"})
    vault.add_memory("The spare bicycle tire hangs in the garage.", {})
    ServiceContainer.register_instance("semantic_memory", vault)
    return vault


@pytest.fixture
def panel(vault):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api")
    app.dependency_overrides[routes._require_internal] = lambda: None
    return TestClient(app)


def shown(panel) -> dict[str, dict]:
    return {item["content"]: item for item in panel.get("/api/memory/semantic?limit=100").json()["items"]}


def press(panel, button: str, record_id: str, **more):
    return panel.post(f"/api/memory/{button}", json={"id": record_id, **more}).json()


def recalled(vault, about: str = "kettle pantry shelf") -> list[str]:
    return [found["content"] for found in vault.search_similar(about, limit=5)]


def reopened(vault) -> BlackHoleVault:
    return BlackHoleVault(vault.data_dir)


def test_every_verb_the_routes_call_is_one_the_vault_has(vault):
    source = Path(routes.__file__).read_text(encoding="utf-8")
    verbs = set(re.findall(r'method_name="(\w+)"', source)) | {"get_provenance", "list_memory_records"}
    assert len(verbs) == 7
    assert [verb for verb in sorted(verbs) if not callable(getattr(vault, verb, None))] == []


@pytest.mark.parametrize("button, off, mark", [
    ("contest?contested=true", "contest?contested=false", "contested"),
    ("mark_false?is_false=true", "mark_false?is_false=false", "false"),
])
def test_what_a_person_disputes_leaves_recall_and_comes_back(panel, vault, button, off, mark):
    record_id = shown(panel)[KETTLE]["id"]
    assert recalled(vault)[0] == KETTLE
    answer = press(panel, button, record_id)
    assert answer["ok"], answer
    assert shown(panel)[KETTLE]["metadata"][mark] is True, "the panel has to show it, or nobody could take the mark off"
    for held in (vault, reopened(vault)):
        assert KETTLE not in recalled(held)
        assert KETTLE not in held.get()["documents"]
    assert press(panel, off, record_id)["ok"]
    assert recalled(reopened(vault))[0] == KETTLE


def test_an_edit_changes_what_she_finds(panel, vault):
    record_id = shown(panel)[KETTLE]["id"]
    assert press(panel, "edit", record_id, text="The kettle moved to the cellar stairs.")["ok"]
    held = reopened(vault)
    assert recalled(held, "cellar stairs")[0] == "The kettle moved to the cellar stairs."
    assert KETTLE not in recalled(held)
    assert "pantry" not in held.get_memory(record_id)["vec"]
    assert not press(panel, "edit", record_id, text="   ")["ok"]


def test_a_long_edit_keeps_all_of_its_words(panel, vault):
    record_id = shown(panel)[KETTLE]["id"]
    text = " ".join(f"Shelf {n} holds jar number {n}." for n in range(4000))
    assert press(panel, "edit", record_id, text=text)["ok"]
    records = [record for record in vault.list_memory_records() if "jar number" in record["text"]]
    assert len(records) > 1 and len({record["id"] for record in records}) == len(records)
    assert any("jar number 3999." in record["text"] for record in records)
    assert all(record["tags"]["source"] == "a visit" for record in records)


def test_a_deleted_memory_is_gone(panel, vault):
    """DATA_CARD.md and MEMORY_CARD.md say that this button removes the memory."""
    record_id = shown(panel)[KETTLE]["id"]
    assert press(panel, "delete", record_id)["ok"]
    assert KETTLE not in shown(panel)
    for held in (vault, reopened(vault)):
        assert KETTLE not in recalled(held)
        assert [record["text"] for record in held.list_memory_records()] == ["The spare bicycle tire hangs in the garage."]
    assert not press(panel, "delete", record_id)["ok"], "there is nothing left at that address"


def test_a_frozen_memory_is_kept_as_it_is(panel, vault):
    record_id = shown(panel)[KETTLE]["id"]
    assert press(panel, "freeze?frozen=true", record_id)["ok"]
    assert not press(panel, "edit", record_id, text="Something else.")["ok"]
    assert not press(panel, "delete", record_id)["ok"]
    assert vault.delete_memories([record_id]) == 0
    assert vault._select_semantically_important(vault.memories, 1)[0]["text"] == KETTLE
    assert recalled(vault)[0] == KETTLE, "keeping a memory is no reason to stop recalling it"
    assert press(panel, "freeze?frozen=false", record_id)["ok"]
    assert press(panel, "delete", record_id)["ok"]


def test_neither_merger_takes_in_a_marked_memory(panel, vault):
    from core.brain.cognitive.memory_management import ConsolidationReport, MemoryConsolidator

    record_id = shown(panel)[KETTLE]["id"]
    assert press(panel, "freeze?frozen=true", record_id)["ok"]
    assert record_id not in {item["id"] for item in SemanticDefragmenter()._fetch_batch(vault)}
    report = ConsolidationReport()
    assert record_id not in {item.id for item in MemoryConsolidator(vault)._fetch_memories(report)}
    assert report.skipped_reasons == {"governance_hold": 1}


def test_a_mark_of_her_own_does_not_hide_a_memory(vault):
    """Her welfare check writes `contested` on what it stores under strain. She goes on recalling those."""
    vault.add_memory("The blue ladder is behind the shed.", {"contested": True})
    assert recalled(vault, "blue ladder shed")[0] == "The blue ladder is behind the shed."


def test_provenance_and_export_answer(panel):
    record_id = shown(panel)[KETTLE]["id"]
    press(panel, "contest?contested=true", record_id)
    came_from = panel.get(f"/api/memory/provenance?id={record_id}").json()
    assert came_from["text"] == KETTLE and came_from["receipts"] == []
    assert came_from["tags"]["last_control_receipt_id"]
    exported = {row["id"]: row for row in panel.get("/api/memory/export").json()["memories"]}
    assert len(exported) == 2 and marks_of(exported[record_id]["tags"]) == {"contested"}


def test_an_address_nobody_has_changes_nothing(panel, vault):
    before = vault.list_memory_records()
    assert not press(panel, "delete", "no-such-memory")["ok"]
    assert vault.list_memory_records() == before


def test_the_panel_says_so_when_a_change_is_not_made():
    source = PANEL.read_text(encoding="utf-8")
    for name in ("toggleFreeze", "toggleContest", "toggleMarkFalse", "deleteMemory"):
        body = source.split(f"async function {name}(", 1)[1].split("async function", 1)[0]
        assert "alert(result.error" in body, name
