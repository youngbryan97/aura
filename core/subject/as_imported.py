"""What a module of hers held when it was imported, for one first imported inside an arm.

A fork puts back what her modules hold by a list made when the snapshot was
taken. A module that something rare imports for the first time inside an arm is
on no list. The impasse bus and the event graph are two: the first tie in her
workspace brings them in, and on 22 December 2026 every later arm of that run
began with the first arm's impasse on record.

So from calibration on, each module of hers is read as its import ends, before
anything has used it. A restore puts it back to that if the snapshot does not
mention it, and to what the snapshot says if it does.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec, SourceFileLoader
from types import ModuleType
from typing import Any

from core.subject.holders import names_kept_by
from core.subject.snapshot import (
    _MACHINERY_PACKAGES,
    _ORGANISM_PACKAGES,
    _empty_again,
    _empty_module_slots,
    _in_packages,
    _module_holdings,
    _module_state,
    _restore_module_state,
)

__all__ = ["empty_slots_of_late_modules", "imported_late", "restore_modules", "watch_imports"]


class _ReadsAsImported(MetaPathFinder):
    """Finds a module the way the others do, and reads it once when its own code has run."""

    def __init__(self) -> None:
        #: By module: the slots it left empty, and what it held.
        self.born: dict[str, tuple[frozenset[str], dict[str, tuple[Any, Any]]]] = {}

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if not _in_packages(fullname, _ORGANISM_PACKAGES) or _in_packages(fullname, _MACHINERY_PACKAGES):
            return None
        found = (f.find_spec(fullname, path, target) for f in sys.meta_path if f is not self)
        spec = next((spec for spec in found if spec is not None), None)
        if spec is None or type(spec.loader) is not SourceFileLoader:
            return spec
        loader: Any = spec.loader

        def exec_module(module: ModuleType) -> None:
            # The loader belongs to this one module, so it is its own again before the code runs.
            del loader.exec_module
            loader.exec_module(module)
            self.born[fullname] = self._as_it_stands(fullname, module)

        loader.exec_module = exec_module
        return spec

    @staticmethod
    def _as_it_stands(name: str, module: ModuleType) -> tuple[frozenset[str], dict[str, tuple[Any, Any]]]:
        private = [key for key, slot, _value in names_kept_by(name, module) if slot.startswith("_")]
        held = {key for key in _module_holdings() if key.partition(":")[0] == name}
        return _empty_module_slots(private), _module_state(held)


_WATCH = _ReadsAsImported()


def watch_imports() -> None:
    """Read each module of hers as it is imported from here on. Asking twice changes nothing."""
    if _WATCH not in sys.meta_path:
        sys.meta_path.insert(0, _WATCH)


def empty_slots_of_late_modules() -> frozenset[str]:
    """The slots, in modules imported since the watch began, that were empty then and still are."""
    return _empty_module_slots([key for empty, _held in _WATCH.born.values() for key in empty])


def imported_late(key: str) -> bool:
    """Whether the module that keeps this was first imported after the watch began."""
    return key.partition(":")[0] in _WATCH.born


def restore_modules(saved: Mapping[str, tuple[Any, Any]] | None, empty: frozenset[str]) -> None:
    """Put every module back to the snapshot, and one the snapshot does not mention to its import."""
    _restore_module_state(saved)
    _empty_again(empty)
    known = {key.partition(":")[0] for key in (*(saved or ()), *empty)}
    for name, (was_empty, was_held) in list(_WATCH.born.items()):
        if name not in known:
            _restore_module_state(was_held)
            _empty_again(was_empty)
