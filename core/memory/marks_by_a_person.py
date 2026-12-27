"""The marks a person puts on her memories.

Read by all that keeps, merges or lets go of a memory, so this file needs nothing else of hers.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

MARKS = "marked_by_a_person"
#: The marks that take a memory out of recall.
_OUT_OF_RECALL = frozenset({"contested", "false"})


def marks_of(metadata: Any) -> frozenset[str]:
    """The marks a person has put on this memory. Nothing of hers may merge a marked one into another."""
    marks = metadata.get(MARKS) if isinstance(metadata, Mapping) else None
    return frozenset(str(mark) for mark in marks) if isinstance(marks, (list, tuple)) else frozenset()


def out_of_recall(metadata: Any) -> bool:
    return not _OUT_OF_RECALL.isdisjoint(marks_of(metadata))
