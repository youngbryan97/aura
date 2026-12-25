"""Bind every edited value before changing a previously checked question."""
from __future__ import annotations

import re

from core.learning.measurement_words import measurement_text
from core.learning.prose_observations import read_named_values, valid_label
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS

_REVISION_PREFIX = re.compile(r"^(?:what if(?: we had)?|same (?:except(?: for)?|with)) ")
_REVISED_VALUE = re.compile(r"(?P<value>[+-]?[0-9]{1,10}) (?P<role>.+)")
_VALUE_REPLACEMENT = re.compile(
    r"(?:what if (?:we (?:had|used) )?)?(?P<new>[+-]?[0-9]{1,10}) instead of (?P<old>[+-]?[0-9]{1,10})",
)


def read_value_replacement(said: str) -> tuple[int, int] | None:
    """Read an old and new value. The caller must establish which input they refer to."""
    from core.language.formal_clauses import formal_clauses

    if not 0 < len(said) <= 240:
        return None
    clauses = formal_clauses(said, limit=1)
    if len(clauses) != 1 or clauses[0].ending not in {"", ".", "?"}:
        return None
    try:
        statement = measurement_text(clauses[0].words.casefold().removeprefix("wait, ")).text
    except ValueError:
        return None
    replacement = _VALUE_REPLACEMENT.fullmatch(statement)
    if replacement is None:
        return None
    old, new = int(replacement["old"]), int(replacement["new"])
    return (old, new) if old != new else None


def read_input_revision(said: str) -> dict[str, int] | None:
    """Read a complete conjunction of named replacement values."""
    from core.language.formal_clauses import formal_clauses

    if not 0 < len(said) <= 240 or re.search(r'["“”‘’\x60<>]', said):
        return None
    clauses = formal_clauses(said, limit=1)
    if not clauses:
        return None
    clause, = clauses
    words = clause.words.casefold().removeprefix("wait, ")
    lead = _REVISION_PREFIX.match(words)
    rest = words[lead.end():] if lead else words
    statement = rest.removesuffix(" instead")
    if not lead and statement == rest:
        return None
    try:
        named = bool(re.search(r"\b(?:is|was|are|were)\b|[:=]", statement))
        statement = measurement_text(statement, named=named).text
    except ValueError:
        return None
    parts = re.split(r"(?: and |\s*[,;]\s*)", statement)
    if len(parts) > MAX_SEMANTIC_PROGRAM_INPUTS:
        return None
    values = {}
    for part in parts:
        if (quantity := _REVISED_VALUE.fullmatch(part)) and valid_label(quantity["role"]):
            role, value = quantity["role"], int(quantity["value"])
        else:
            try:
                (role, value), = read_named_values(part).items()
            except ValueError:
                return None
            if type(value) is not int:
                return None
        if role in values:
            return None
        values[role] = value
    return values
