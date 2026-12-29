"""One short name for everything a part of Aura holds, so that no change inside it goes unseen.

The closure test reads the parts K* holds as numbers: a few levels down, with wide arrays sketched and a history of
objects read through its last one. On seed 71 (28 December) 379 fields of those parts changed between saved moments, and
46 of them changed without any of those numbers changing: records kept in a dict, a history of plain objects, a random
state. Here a part is read to its end and every bit of it goes into one digest.

Numbers and words get a digest each. An identifier made at random is a word, and it differs between two untouched
replays, so a part that holds one can still be judged by its numbers. Moments in time are left out, as they are from
every other reading, and so is what has no state to carry: locks, handles, functions.
"""

from __future__ import annotations

import enum
import hashlib
import inspect
import itertools
import random
import struct
import sys
import time
import types
from collections import deque
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

from core.runtime.file_read_gateway import StableFileIdentity
from core.subject.carrier_reads import HELD, WHOLE, _module_held_ids, _units, organs_of
from core.subject.copies import _furniture
from core.subject.monotonic_instants import HORIZON_S, PROCESS_START, MonotonicInstant
from core.subject.snapshot import _EPOCH_CEILING, _EPOCH_FLOOR, _built_services

#: What the name of a digest of words ends with.
TEXT = "#text"

__all__ = ["TEXT", "held_state", "inside_held", "state_digests"]

_WORDS = (str, bytes, bytearray)

#: A moment may be kept in thousandths, millionths or billionths of a second.
_FINER = (1e3, 1e6, 1e9)

#: How far from now, in seconds, a moment kept that finely can lie. The whole span from 2001 to 2100 would take in one
#: random 64-bit number in six.
_NEAR_NOW: float = 365 * 86400.0


def _is_instant(value: float) -> bool:
    """A moment in time by its size: a date from 2001 to 2100, or a reading of this process's own clock."""
    if _EPOCH_FLOOR < value < _EPOCH_CEILING or type(value) is MonotonicInstant:
        return True
    if isinstance(value, float) and not value.is_integer():
        return PROCESS_START < value <= time.monotonic() + HORIZON_S
    return any(abs(value / finer - time.time()) < _NEAR_NOW for finer in _FINER if value < _EPOCH_CEILING * finer)


def _slots_of(value: Any) -> Iterator[tuple[str, Any]]:
    """What the slots of an object hold, read from the slots themselves: asking for the name can run the object's code."""
    for base in type(value).__mro__[:-1]:
        for name, slot in list(vars(base).items()):
            if isinstance(slot, types.MemberDescriptorType) and name != "__dict__":
                try:
                    yield name, slot.__get__(value, type(value))
                except AttributeError:
                    # not a failure: a slot nothing was put in yet.
                    continue


def _fields_of(value: Any) -> dict[str, Any]:
    try:
        fields = object.__getattribute__(value, "__dict__")
    except AttributeError:
        # not a failure: an object made of slots alone.
        return {}
    return fields if isinstance(fields, dict) else {}


class _Reader:
    """Feeds a value's numbers to one hash and its words to another, in an order that does not depend on the process."""

    def __init__(self, others: frozenset[int]) -> None:
        self.others = others
        self.seen: set[int] = set()
        self.kept: list[Any] = []
        self.numbers = hashlib.blake2b(digest_size=10)
        self.words = hashlib.blake2b(digest_size=10)
        self.any_word = False

    def number(self, data: bytes) -> None:
        self.numbers.update(data)

    def word(self, value: Any) -> None:
        self.any_word = True
        data = bytes(value) if isinstance(value, (bytes, bytearray)) else str(value).encode("utf-8", "surrogatepass")
        self.words.update(struct.pack("<q", len(data)) + data)

    def read(self, value: Any) -> None:
        if value is None:
            self.numbers.update(b"-")
        elif isinstance(value, enum.Enum):
            self.word(value.name)
        elif isinstance(value, bool):
            self.number(b"\1" if value else b"\0")
        elif isinstance(value, (int, float)):
            if _is_instant(value):
                self.numbers.update(b"t")
            else:
                self.number(b"i%d;" % value if isinstance(value, int) else b"f" + struct.pack("<d", value))
        elif isinstance(value, _WORDS):
            self.word(value)
        elif id(value) in self.others or callable(value) or inspect.ismodule(value) or isinstance(value, _furniture()):
            return
        elif id(value) in self.seen:
            self.numbers.update(b"@")
        else:
            self.seen.add(id(value))
            # A value made while reading must live as long as its id is remembered.
            self.kept.append(value)
            self.numbers.update(type(value).__name__.encode())
            self._inside(value)

    def _inside(self, value: Any) -> None:
        if isinstance(value, np.ndarray):
            self._array(value)
        elif isinstance(value, np.generic):
            self.number(value.tobytes())
        elif isinstance(value, StableFileIdentity):
            # Which file this is goes by its number on this disk, and a file written anew has another.
            self.number(b"%d" % value.size)
        elif not self._library_type(value):
            if isinstance(value, (dict, types.MappingProxyType)):
                self._items(item for pair in list(value.items()) for item in pair)
            elif isinstance(value, (list, tuple, deque)):
                self._items(list(value))
            elif isinstance(value, (set, frozenset)):
                # A set of words comes in another order in another process, and in this one after a restore.
                self._items(sorted(value, key=lambda member: (type(member).__name__, repr(member))))
            self._fields(value)

    def _items(self, items: Iterable[Any]) -> None:
        for item in items:
            self.numbers.update(b",")
            self.read(item)
        self.numbers.update(b"]")

    def _array(self, value: np.ndarray) -> None:
        self.numbers.update(repr((value.shape, value.dtype.str)).encode())
        if value.dtype.hasobject:
            for item in value.ravel().tolist():
                self.read(item)
        elif value.dtype.kind in "SU":
            self.word(value.tobytes())
        else:
            self.number(value.tobytes())

    def _library_type(self, value: Any) -> bool:
        """What keeps its content out of its attributes: random streams, tensors and sparse matrices."""
        if isinstance(value, random.Random):
            self.number(repr(value.getstate()).encode())
        elif isinstance(value, np.random.Generator):
            self.read(value.bit_generator.state)
        elif isinstance(value, np.random.RandomState):
            self.read(value.get_state(legacy=False))
        elif isinstance(value, np.random.BitGenerator):
            self.read(value.state)
        elif isinstance(value, itertools.count):
            self.number(repr(value).encode())
        else:
            torch, sparse = sys.modules.get("torch"), sys.modules.get("scipy.sparse")
            if torch is not None and isinstance(value, torch.Tensor):
                held = value.detach().cpu()
                self._array((held.float() if held.dtype == torch.bfloat16 else held).numpy())
            elif torch is not None and isinstance(value, torch.Generator):
                self._array(value.get_state().numpy())
            elif sparse is not None and sparse.issparse(value):
                rows = value.tocsr(copy=True)
                rows.sort_indices()
                for piece in (rows.indptr, rows.indices, rows.data):
                    self._array(piece)
            else:
                return False
        return True

    def _fields(self, value: Any) -> None:
        for name, item in (*_slots_of(value), *sorted(_fields_of(value).items(), key=lambda field: str(field[0]))):
            self.numbers.update(str(name).encode())
            self.read(item)


def state_digests(value: Any, others: frozenset[int] = frozenset()) -> dict[str, str]:
    """The digest of a value's numbers and make-up under "", and of its words under `TEXT` where it holds any.

    Something empty has a digest too, so that the first thing put into it shows.
    """
    reader = _Reader(others)
    reader.read(value)
    out = {} if isinstance(value, (*_WORDS, enum.Enum)) else {"": reader.numbers.hexdigest()}
    return {**out, TEXT: reader.words.hexdigest()} if reader.any_word else out


def every_part(kernel: Any, organs: Any = None) -> frozenset[int]:
    """The ids of everything that is a part under a name of its own, and of the kernel that holds them all."""
    phases = getattr(kernel, "_phases", []) or []
    named = (*_built_services().values(), *phases, *organs_of(organs).values(), kernel)
    return frozenset(id(part) for part in named if part is not None) | _module_held_ids()


def _held_parts(kernel: Any, organs: Any) -> list[tuple[str, str, Any]]:
    units = _units(kernel, organs)
    held = [(entry.unit, entry.attribute, units.get(entry.unit)) for entry in HELD]
    held += [(f"organ:{name}", WHOLE, organ) for name, organ in organs_of(organs).items()]
    return [one for one in held if one[2] is not None]


def inside_held(kernel: Any, organs: Any = None) -> frozenset[int]:
    """The ids of the objects that K*'s parts keep and that have no name of their own. They are K*'s wherever else they are kept.

    The stand-in for the orchestrator is one: the consciousness service keeps it as a field, and so do the heartbeat, which
    K* holds, and the dreaming process.
    """
    others = every_part(kernel, organs)
    found: set[int] = set()
    for _unit, attribute, part in _held_parts(kernel, organs):
        value = part if attribute == WHOLE else getattr(part, attribute, None)
        reader = _Reader(others - {id(value)})
        reader.read(value)
        found.update(id(kept) for kept in reader.kept if _fields_of(kept))
    return frozenset(found)


def held_state(kernel: Any, organs: Any = None) -> dict[str, str]:
    """The digests of all that K* holds, field by field: `state.<unit>.<field>`, and the same with `TEXT` for words."""
    others = every_part(kernel, organs)
    out: dict[str, str] = {}
    for unit, attribute, part in _held_parts(kernel, organs):
        fields = _fields_of(part)
        if attribute != WHOLE:
            # A held field can be a part under a name of its own, as the unity state is. It is held all the same.
            value = getattr(part, attribute, None)
            read = {f"state.{unit}.{attribute}": state_digests(value, others - {id(value)})}
        elif fields:
            read = {f"state.{unit}.{name}": state_digests(value, others) for name, value in list(fields.items())}
        else:
            read = {f"state.{unit}": state_digests(part, others - {id(part)})}
        if attribute == WHOLE and fields:
            read[f"state.{unit}"] = state_digests(tuple(sorted(map(str, fields))))
        out.update({f"{name}{kind}": digest for name, kinds in read.items() for kind, digest in kinds.items()})
    return out
