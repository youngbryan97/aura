"""CI compares each push with the commit before it (Bryan, 12 December 2026), not the whole tree with one fixed day."""

from __future__ import annotations

import subprocess
from pathlib import Path

from tools.closeout.architecture_of_the_change import compare, modules_of

ROOTS = ("core",)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path: Path) -> Path:
    """A repository whose first commit has a cycle (a and b) and a module apart from it (c)."""
    root = tmp_path / "repo"
    _write(root / "core" / "__init__.py", "")
    _write(root / "core" / "a.py", "import core.b\nVALUE = 1\n")
    _write(root / "core" / "b.py", "from core import a\nVALUE = a.VALUE\n")
    _write(root / "core" / "c.py", "VALUE = 3\n")
    _git(root.parent, "init", "-q", str(root))
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "first")
    return root


def test_a_change_that_adds_nothing_holds(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    compared = compare(root, "HEAD", ROOTS)
    assert compared["passed"], compared["reasons"]
    assert compared["joined"] == [] and compared["new_cycles"] == []


def test_a_cycle_among_modules_that_were_apart_is_new(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _write(root / "core" / "c.py", "import core.d\nVALUE = 3\n")
    _write(root / "core" / "d.py", "from core import c\nVALUE = c.VALUE\n")
    compared = compare(root, "HEAD", ROOTS)
    assert not compared["passed"]
    assert ["core.c", "core.d"] in compared["new_cycles"]


def test_a_new_module_that_joins_a_cycle_the_commit_had_is_named_and_does_not_block(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    _write(root / "core" / "e.py", "import core.a\nVALUE = 5\n")
    _write(root / "core" / "a.py", "import core.b\nimport core.e\nVALUE = 1\n")
    compared = compare(root, "HEAD", ROOTS)
    assert compared["joined"] == [["core.e"]]
    assert compared["new_cycles"] == []
    assert compared["passed"], compared["reasons"]


def test_modules_are_named_by_their_dotted_path(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert modules_of(root) == {"core", "core.a", "core.b", "core.c"}
