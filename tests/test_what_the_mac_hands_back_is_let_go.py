"""What the Mac's libraries hand back to a thread of Python's is let go when the call is done
(core/utils/handed_back_by_the_mac.py)."""
from __future__ import annotations

import ast
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.utils.handed_back_by_the_mac import let_go_when_done

pytestmark = pytest.mark.unit

CORE = Path(__file__).resolve().parent.parent / "core"


def test_a_call_has_a_pool_of_its_own_emptied_however_it_ends(monkeypatch) -> None:
    pools: list[str] = []

    @contextlib.contextmanager
    def pool():
        pools.append("filled")
        try:
            yield
        finally:
            pools.append("emptied")

    monkeypatch.setitem(sys.modules, "objc", SimpleNamespace(autorelease_pool=pool))

    @let_go_when_done
    def read(words: str, *, times: int) -> str:
        assert pools[-1] == "filled"
        if times < 0:
            raise ValueError("no such reading")
        return words * times

    assert read("ab", times=2) == "abab" and pools == ["filled", "emptied"]
    with pytest.raises(ValueError, match="no such reading"):
        read("ab", times=-1)
    assert pools == ["filled", "emptied"] * 2 and read.__name__ == "read"


def test_where_there_are_no_mac_libraries_the_call_is_made_as_it_is(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "objc", None)
    assert let_go_when_done(lambda n: n + 1)(1) == 2


def test_every_call_that_has_the_mac_read_a_picture_empties_its_pool() -> None:
    """Of five such calls on 12 December 2026, one did; her process held 165,656 readings 23 minutes after a start."""
    found, kept = 0, []
    for path in CORE.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "performRequests_error_" not in text:
            continue
        tree = ast.parse(text)
        # A function is clear where it, or one in its file that calls it inside a pool, empties one.
        pooled = {call.func.id for block in ast.walk(tree) if isinstance(block, ast.With)
                  and any("autorelease_pool" in ast.unparse(item.context_expr) for item in block.items)
                  for call in ast.walk(block) if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)}
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef) or "performRequests_error_" not in ast.unparse(function):
                continue
            found += 1
            if function.name not in pooled and "let_go_when_done" not in {ast.unparse(d) for d in function.decorator_list}:
                kept.append(f"{path.relative_to(CORE.parent)}:{function.name}")
    assert found >= 5 and not kept, kept
