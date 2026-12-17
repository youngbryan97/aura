"""Her own source as a part she imagines from (core/agency/what_she_imagines.py, F26), read off her code graph
(core/introspection/code_graph.py), which is built again as a program of its own."""
from __future__ import annotations

import ast
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.agency import what_she_imagines as imagining
from core.introspection.code_graph import CodeGraph, _imported_from

WINDOW = ((1_000.0, 2_000.0),)
TREE = {
    "pkg/__init__.py": "",
    "pkg/a.py": "import json\nfrom .b import thing\nfrom pkg.c import other\n",
    "pkg/b.py": "thing = 1\n",
    "pkg/c.py": "from . import b\nother = b.thing\n",
    "pkg/deep/__init__.py": "from ..b import thing\n",
}


def _tree(root: Path, *, kept_at: dict[str, float] | None = None) -> None:
    for name, text in TREE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        at = (kept_at or {}).get(name, 5_000.0)
        os.utime(path, (at, at))


def _built(root: Path) -> Path:
    graph = CodeGraph(root=root)
    try:
        asyncio.run(graph.build())
    finally:
        graph.close()
    return Path(graph.db_path)


@pytest.fixture
def graph_of(monkeypatch):
    def made(root: Path, **kw) -> Path:
        _tree(root, **kw)
        db = _built(root)
        monkeypatch.setattr(imagining, "_code_graph_db", lambda: db)
        monkeypatch.setattr(imagining, "_build_again_where_behind", lambda path: None)
        return db
    return made


@pytest.mark.parametrize("module,line,named", [
    ("pkg.a", "from .b import thing", "pkg.b"), ("pkg.c", "from . import b", "pkg"),
    ("pkg.deep.__init__", "from ..b import thing", "pkg.b"), ("pkg.a", "from pkg.c import other", "pkg.c"),
    ("pkg.a", "from ....far import x", "far")])
def test_an_import_relative_to_its_package_is_named_from_the_top(module, line, named):
    assert _imported_from(module, ast.parse(line).body[0]) == named


def test_each_module_of_hers_is_read_with_what_it_imports(tmp_path, graph_of):
    graph_of(tmp_path)
    read = {e.key: e for e in imagining.source(())}
    assert read["pkg.a"].links == {("imports", "json"), ("imports", "pkg.b"), ("imports", "pkg.c")}
    assert read["pkg.c"].links == {("imports", "pkg.b")}
    assert read["pkg.deep"].links == {("imports", "pkg.b")}
    assert all(e.part == "source" and e.about == "module" for e in read.values())


def test_a_module_changed_in_a_time_not_to_be_read_is_not_read(tmp_path, graph_of):
    graph_of(tmp_path, kept_at={"pkg/c.py": 1_500.0})
    read = {e.key: e for e in imagining.source(WINDOW)}
    assert "pkg.c" not in read
    # What imports it is read, and imports it as an outside thing would be: it is not one of hers that can be read.
    assert ("imports", "pkg") in read["pkg.a"].links and ("imports", "pkg.c") not in read["pkg.a"].links


def test_her_graph_is_built_again_where_her_source_has_changed_and_not_while_it_is_being_built(tmp_path, monkeypatch):
    _tree(tmp_path)
    db = _built(tmp_path)
    started: list[list[str]] = []

    class Building:
        def __init__(self, args, **kw):
            assert kw["source"] == "what_she_imagines.code_graph" and kw["cwd"] == tmp_path
            started.append(list(args))
            self.done = None

        def poll(self):
            return self.done

    from core.runtime import subprocess_gateway

    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", lambda: type("Gateway", (), {
        "spawn": staticmethod(lambda args, **kw: Building(args, **kw))})())
    monkeypatch.setattr(imagining, "_BUILDING", {})
    os.utime(db, (6_000.0, 6_000.0))
    imagining._build_again_where_behind(db)
    assert started == []
    os.utime(tmp_path / "pkg" / "b.py", (7_000.0, 7_000.0))
    imagining._build_again_where_behind(db)
    imagining._build_again_where_behind(db)
    assert started == [[sys.executable, "-m", "core.introspection.code_graph", "--root", str(tmp_path)]]
    imagining._BUILDING[str(db)].done = 0
    imagining._build_again_where_behind(db)
    assert len(started) == 2


def test_the_graph_is_built_by_a_program_of_its_own(tmp_path):
    _tree(tmp_path)
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-m", "core.introspection.code_graph", "--root", str(tmp_path)],
                          cwd=root, timeout=120, capture_output=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert (tmp_path / "data" / "code_graph.db").exists()


def test_a_relative_import_a_graph_kept_before_it_named_them_in_full_is_read_from_its_package():
    modules = {"core.goals.goal_engine": 1, "core.goals": 1, "core": 1}
    assert imagining._imported("goal_engine.ACTIVE", "core.goals.goal_engine_reconciliation", modules) == \
        "core.goals.goal_engine"
    # Never the package itself where nothing in it is named, and an outside module is named by its top.
    assert imagining._imported("json.loads", "core.goals.goal_engine_reconciliation", modules) == "json"
    assert imagining._imported("core.goals.goal_engine.X", "core.goals.goal_engine_reconciliation", modules) == \
        "core.goals.goal_engine"
