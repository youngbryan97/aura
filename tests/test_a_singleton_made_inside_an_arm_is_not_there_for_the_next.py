"""A module global that was empty when the snapshot was taken is empty again after the restore.

The fork carries every object the organism keeps at module scope, and it found
them by what they held. A slot still holding None when the snapshot was taken
held nothing, so nothing was carried, and a ledger or engine made on first use
inside one arm was there, with that arm's history in it, when the next arm
began. The frisson ledger and the scientific engine's cache did exactly that
whenever an earlier test had emptied their slots.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

import core
from core.subject import as_imported
from core.subject.snapshot import _empty_again, _empty_module_slots, _module_state

PROBE = "core._fork_probe_empty_slots"


class _Ledger:
    def __init__(self) -> None:
        self.seen = ["first arm"]


_Ledger.__module__ = PROBE


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    module = types.ModuleType(PROBE)
    module._LEDGER = None
    module._optional_import = None
    module.PUBLIC = None
    monkeypatch.setitem(sys.modules, PROBE, module)
    return module


def test_an_empty_private_slot_is_recorded(probe) -> None:
    slots = _empty_module_slots()
    assert f"{PROBE}:_LEDGER" in slots
    assert f"{PROBE}:PUBLIC" not in slots


def test_a_singleton_an_arm_made_is_emptied_again(probe) -> None:
    slots = _empty_module_slots()
    probe._LEDGER = _Ledger()
    emptied = _empty_again(slots)
    assert probe._LEDGER is None
    assert f"{PROBE}:_LEDGER" in emptied


def test_a_module_imported_into_an_empty_slot_is_left_alone(probe) -> None:
    slots = _empty_module_slots()
    probe._optional_import = types.ModuleType("json_lookalike")
    _empty_again(slots)
    assert probe._optional_import is not None


def test_only_the_keys_asked_about_are_checked(probe) -> None:
    probe._LEDGER = _Ledger()
    assert _empty_module_slots([f"{PROBE}:_LEDGER"]) == frozenset()
    probe._LEDGER = None
    assert _empty_module_slots([f"{PROBE}:_LEDGER"]) == frozenset({f"{PROBE}:_LEDGER"})


LATE = "core._fork_probe_imported_late"
LATE_SOURCE = """
class Ledger:
    def __init__(self):
        self.seen = []

_LEDGER = None
_COUNTS = {}
_MADE_AT_IMPORT = Ledger()

def note(what):
    global _LEDGER
    if _LEDGER is None:
        _LEDGER = Ledger()
    _LEDGER.seen.append(what)
    _MADE_AT_IMPORT.seen.append(what)
    _COUNTS[what] = _COUNTS.get(what, 0) + 1
"""


@pytest.fixture
def late(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """A module of hers on disk that nothing has imported yet, and a watch of this test's own."""
    (tmp_path / "_fork_probe_imported_late.py").write_text(LATE_SOURCE)
    monkeypatch.setattr(core, "__path__", [*core.__path__, str(tmp_path)])
    watch = as_imported._ReadsAsImported()
    monkeypatch.setattr(as_imported, "_WATCH", watch)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    as_imported.watch_imports()
    as_imported.watch_imports()
    assert sys.meta_path.count(watch) == 1
    yield lambda: importlib.import_module(LATE)
    sys.modules.pop(LATE, None)


def _is_as_new(module) -> bool:
    return module._LEDGER is None and module._COUNTS == {} and module._MADE_AT_IMPORT.seen == []


def test_a_module_first_imported_inside_an_arm_is_as_new_for_the_next(late) -> None:
    saved, empty = _module_state(), _empty_module_slots() | as_imported.empty_slots_of_late_modules()
    module = late()
    made_at_import = module._MADE_AT_IMPORT
    for _arm in range(2):
        module.note("a tie")
        assert not _is_as_new(module)
        as_imported.restore_modules(saved, empty)
        assert _is_as_new(module) and module._MADE_AT_IMPORT is made_at_import


def test_a_module_imported_late_but_before_the_snapshot_goes_back_to_the_snapshot(late) -> None:
    module = late()
    assert f"{LATE}:_LEDGER" in as_imported.empty_slots_of_late_modules()
    module.note("before")
    saved, empty = _module_state(), _empty_module_slots() | as_imported.empty_slots_of_late_modules()
    module.note("inside the arm")
    as_imported.restore_modules(saved, empty)
    assert module._LEDGER.seen == module._MADE_AT_IMPORT.seen == ["before"] and module._COUNTS == {"before": 1}


def test_the_loader_of_a_module_read_as_imported_is_left_as_it_was(late) -> None:
    module = late()
    assert "exec_module" not in vars(module.__spec__.loader)
    assert "def note" in module.__spec__.loader.get_source(LATE)
