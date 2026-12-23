"""The chat route is one function with steps inside it, and a step can be used before a value it reads has been set.

LIVE 23 December 2026: a tool's quick answer was judged no good, the turn went on to think the message out, and the step
that does so read ``effective_user_message``, which was set 1,500 lines later. The person got nothing (NameError).
"""
from __future__ import annotations

import ast
import symtable
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parent.parent
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _own(node: ast.AST) -> Iterator[ast.AST]:
    """What a function holds itself, stopping at the functions inside it."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, (*_FUNCTIONS, ast.Lambda, ast.ClassDef)):
            yield from _own(child)


def _table(table: symtable.SymbolTable, name: str, line: int) -> symtable.SymbolTable | None:
    for child in table.get_children():
        found = child if (child.get_name(), child.get_lineno()) == (name, line) else _table(child, name, line)
        if found is not None:
            return found
    return None


def read_before_set(source: str, function: str) -> set[tuple[str, str]]:
    """Each (value, step) where a step inside ``function`` can be used on a line above the value's first setting."""
    tree = ast.parse(source)
    outer = next(n for n in ast.walk(tree) if isinstance(n, _FUNCTIONS) and n.name == function)
    steps = {n.name: n for n in _own(outer) if isinstance(n, _FUNCTIONS)}
    table = _table(symtable.symtable(source, function, "exec"), function, outer.lineno)
    assert table is not None
    reads: dict[str, set[str]] = {}
    for name, node in steps.items():
        inside = _table(table, name, node.lineno)
        assert isinstance(inside, symtable.Function)
        reads[name] = set(inside.get_frees())
    set_at: dict[str, int] = {}
    used_at: dict[str, int] = {}
    for node in _own(outer):
        if isinstance(node, ast.Name):
            at = set_at if isinstance(node.ctx, ast.Store) else used_at
            at[node.id] = min(at.get(node.id, node.lineno), node.lineno)
    late: set[tuple[str, str]] = set()
    for first_used, line in used_at.items():
        to_see, seen = [first_used] if first_used in steps else [], set()
        while to_see:
            step = to_see.pop()
            seen.add(step)
            late |= {(value, step) for value in reads[step] if set_at.get(value, 0) > line}
            to_see += [other for other in reads[step] & steps.keys() if other not in seen]
    return late


def test_no_step_of_the_chat_turn_reads_a_value_set_after_it_is_used() -> None:
    source = (ROOT / "interface/routes/chat.py").read_text(encoding="utf-8")
    assert read_before_set(source, "_api_chat_turn") == set()


@pytest.mark.parametrize(("body", "late"), [
    ("def a(): return x\n    a()\n    x = 1", {("x", "a")}),
    ("def a(): return x\n    x = 1\n    a()", set()),
    # Through another step: ``b`` is what is used, and ``a`` is what reads the value.
    ("def a(): return x\n    def b(): return a()\n    b()\n    x = 1", {("x", "a")}),
    ("def a(x): return x\n    a(1)\n    x = 1", set()),
])
def test_the_reading_tells_a_late_value_from_one_in_time(body: str, late: set[tuple[str, str]]) -> None:
    assert read_before_set(f"def turn():\n    {body}\n", "turn") == late
