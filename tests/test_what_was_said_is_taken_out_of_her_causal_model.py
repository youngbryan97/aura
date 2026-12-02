"""The links her mind tick made of what was said are taken out of her causal world model when it is next read, and no
others are. Bryan, 30 November 2026: "You can delete them." Everything here is made up."""
from __future__ import annotations

import asyncio
import json
import logging
import threading

import pytest

from core.brain import causal_world_model as module
from core.brain.causal_world_model import WHAT_WAS_SAID, CausalWorldModel

pytestmark = pytest.mark.unit


def _kept_at(tmp_path, links):
    """A graph on disk, as her model keeps one."""
    path = tmp_path / "causal.json"
    names = sorted({name for source, target, _by in links for name in (source, target)} | {"a name with no link"})
    path.write_text(json.dumps({
        "schema_version": module.SCHEMA_VERSION,
        "nodes": {name: {"name": name, "activation": 0.0, "variance": 0.1} for name in names},
        "edges": [{"source": source, "target": target, "weight": 0.5, "confidence": 0.1, "observations": 1,
                   "sources_seen": by} for source, target, by in links]}))
    return path


LINKS = [
    ("guess one", "reply one", [WHAT_WAS_SAID]),
    ("guess two", "rain", [WHAT_WAS_SAID, WHAT_WAS_SAID]),
    ("rain", "wet grass", ["a weather station"]),
    ("guess three", "seen twice", [WHAT_WAS_SAID, "a weather station"]),
    ("nobody said", "who saw it", []),
]


def test_only_links_that_came_from_nothing_else_are_taken_out_with_the_names_only_they_had(tmp_path) -> None:
    path = _kept_at(tmp_path, LINKS)
    model = CausalWorldModel(data_path=path)
    assert {(edge.source, edge.target) for edge in model.edges} == {
        ("rain", "wet grass"), ("guess three", "seen twice"), ("nobody said", "who saw it")}
    assert "rain" in model.nodes, "another link has it"
    assert "a name with no link" in model.nodes, "it was never one of theirs"
    assert not {"guess one", "reply one", "guess two"} & set(model.nodes)


def test_they_are_gone_from_her_disk_and_reading_it_again_takes_out_nothing_more(tmp_path, monkeypatch) -> None:
    path = _kept_at(tmp_path, LINKS)
    CausalWorldModel(data_path=path)
    on_disk = path.read_text()
    assert not any(words in on_disk for words in ("guess one", "reply one", "guess two"))
    assert "wet grass" in on_disk and "who saw it" in on_disk
    assert [one.name for one in tmp_path.iterdir()] == [path.name], "and no copy of it is left beside it"
    saves: list[int] = []
    monkeypatch.setattr(CausalWorldModel, "_save", lambda self: saves.append(1) or True)
    again = CausalWorldModel(data_path=path)
    assert saves == [] and len(again.edges) == 3


def test_a_graph_with_none_of_them_is_not_written(tmp_path, monkeypatch) -> None:
    path = _kept_at(tmp_path, LINKS[2:])
    monkeypatch.setattr(CausalWorldModel, "_save", lambda self: pytest.fail("there was nothing to take out"))
    assert len(CausalWorldModel(data_path=path).edges) == 3


def test_what_they_say_is_in_no_log(tmp_path, caplog) -> None:
    with caplog.at_level(logging.DEBUG):
        CausalWorldModel(data_path=_kept_at(tmp_path, LINKS))
    said = "\n".join(record.getMessage() for record in caplog.records)
    assert "2 link(s)" in said and "3 name(s)" in said and "1 link(s) say nothing" in said
    assert not any(name in said for source, target, _by in LINKS for name in (source, target))


def test_one_let_go_for_room_is_not_named_in_her_log(tmp_path, caplog) -> None:
    model = CausalWorldModel(data_path=_kept_at(tmp_path, LINKS[2:]))
    with caplog.at_level(logging.DEBUG):
        model._evict_weakest()
    said = "\n".join(record.getMessage() for record in caplog.records)
    assert len(model.edges) == 2 and "was let go" in said
    assert not any(name in said for source, target, _by in LINKS for name in (source, target))


def test_where_it_cannot_be_written_they_are_taken_out_again_the_next_time(tmp_path, monkeypatch) -> None:
    path = _kept_at(tmp_path, LINKS)
    with monkeypatch.context() as failing:
        failing.setattr(CausalWorldModel, "_save", lambda self: False)
        assert len(CausalWorldModel(data_path=path).edges) == 3
    assert "guess one" in path.read_text()
    CausalWorldModel(data_path=path)
    assert "guess one" not in path.read_text()


def test_it_is_not_written_on_her_event_loop(tmp_path, monkeypatch) -> None:
    wrote: list[int] = []
    monkeypatch.setattr(CausalWorldModel, "_save", lambda self: wrote.append(threading.get_ident()) or True)
    path = _kept_at(tmp_path, LINKS)

    async def starts() -> int:
        CausalWorldModel(data_path=path)
        for _ in range(200):
            if wrote:
                break
            await asyncio.sleep(0.01)
        return threading.get_ident()

    loop_thread = asyncio.run(starts())
    assert len(wrote) == 1 and wrote[0] != loop_thread
