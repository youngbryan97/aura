"""A saved moment carries what a class or a function of hers holds, and a restore puts it back.

Only the names a module holds itself used to be read. The one instance a class keeps of itself and the last thing a
function saw were left as the arm before had them, so the first replay of a moment could differ from the rest.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from core.subject import snapshot
from core.subject.holders import ABSENT, held_at, put_at

NAME = "core.a_module_made_up_for_this_test"

SOURCE = '''
import enum

class Ledger:
    def __init__(self):
        self.turns = 0

class Keeper:
    _instance = None
    _rows = []

class Colour(enum.Enum):
    RED = 1

def read(what):
    return what

read.seen = []
'''


@pytest.fixture
def made_up(monkeypatch, tmp_path):
    written = tmp_path / "made_up.py"
    written.write_text(SOURCE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(NAME, written)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, NAME, module)
    spec.loader.exec_module(module)
    return module


def _ours(keys):
    return {key.partition(":")[2] for key in keys if key.startswith(NAME + ":")}


def test_what_a_class_and_a_function_hold_is_found(made_up):
    made_up.Keeper._instance = made_up.Ledger()
    assert _ours(snapshot._module_holdings()) == {"Keeper._instance", "Keeper._rows", "read.seen"}


def test_a_restore_puts_it_back(made_up):
    ledger = made_up.Keeper._instance = made_up.Ledger()
    ledger.turns, made_up.Keeper._rows[:], made_up.read.seen[:] = 3, ["one"], ["hello"]
    saved = snapshot._module_state({key for key in snapshot._module_holdings() if key.startswith(NAME)})
    ledger.turns = 9
    made_up.Keeper._rows.append("two")
    made_up.read.seen = ["something else"]
    made_up.Keeper._instance = made_up.Ledger()
    snapshot._restore_module_state(saved)
    assert made_up.Keeper._instance is ledger and ledger.turns == 3
    assert made_up.Keeper._rows == ["one"] and made_up.read.seen == ["hello"]


def test_an_instance_made_after_the_moment_is_unmade(made_up):
    empty = {key for key in snapshot._empty_module_slots() if key.startswith(NAME)}
    assert _ours(empty) == {"Keeper._instance"}
    made_up.Keeper._instance = made_up.Ledger()
    snapshot._empty_again(empty)
    assert made_up.Keeper._instance is None


def test_a_key_that_leads_nowhere_is_absent_and_takes_nothing(made_up):
    for key in (f"{NAME}:Nobody._instance", "core.no_such_module:thing", f"{NAME}:nothing"):
        assert held_at(key) is ABSENT
    assert not put_at(f"{NAME}:Nobody._instance", 1)
    assert not put_at("core.no_such_module:thing", 1)


def test_the_exchange_handed_over_last_is_carried():
    from core.phases import learning_phase

    assert "core.phases.learning_phase:_HANDED_OVER" in snapshot._module_holdings()
    assert not vars(learning_phase._said_this_turn)


#: Set once, at start, and never by a turn.
AT_START = {("core/service_registration.py", "register_all_services._full_run")}


def _kept_on_functions(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    out: set[str] = set()
    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if not isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)) or isinstance(getattr(node, "value", None), (ast.Name, ast.Attribute)):
            continue
        out |= {
            ast.unparse(target) for target in targets
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id in functions
        }
    return out


def test_nothing_of_hers_is_kept_on_a_function(tmp_path):
    """A number or a pair kept on a function is not carried by a saved moment. Keep it in the module, in a container."""
    planted = tmp_path / "planted.py"
    planted.write_text("def read(x):\n    read.last = (x, 1)\n", encoding="utf-8")
    assert _kept_on_functions(planted) == {"read.last"}
    root = Path(__file__).resolve().parents[1]
    found = {
        (str(path.relative_to(root)), name) for path in (root / "core").rglob("*.py") for name in _kept_on_functions(path)
    }
    assert found - AT_START == set()
