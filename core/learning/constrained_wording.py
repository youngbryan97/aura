"""Learn the fields of recurring records from independent finite constraints."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from itertools import permutations

from core.learning.paired_wording import LearnedWording, _parts, _reading


def infer_record_fields(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str],
) -> LearnedWording:
    """Infer a single field order from the first two records, then try to falsify it.

    Each name occupies an unambiguous or quoted span, each role occurs once, and
    everything else must repeat verbatim. The constraints originate outside
    the records. A compatible third record checks consistency only. It is
    neither evidence for choosing an order nor independent proof of meaning.
    """
    if (not 2 <= len(domains) <= 6 or not 3 <= len(records) <= 48 or len(relations) > 16
            or any(not role or not 1 <= len(values) <= 256 for role, values in domains.items())):
        raise ValueError("Expected bounded fields, vocabulary and at least three records.")
    fields = {role: frozenset(values) for role, values in domains.items()}
    known = frozenset().union(*fields.values())
    tables = {}
    for keys, rows in relations.items():
        if (not 2 <= len(keys) <= len(fields) or len(set(keys)) != len(keys)
                or not set(keys) <= fields.keys() or not 1 <= len(rows) <= 1024
                or any(len(row) != len(keys) or any(
                    value not in fields[key] for key, value in zip(keys, row, strict=True)
                ) for row in rows)):
            raise ValueError("The constraints must relate known fields and values.")
        tables[keys] = frozenset(rows)

    def fits(event: dict[str, str]) -> bool:
        return (all(value in fields[role] for role, value in event.items())
                and all(tuple(event[key] for key in keys) in rows for keys, rows in tables.items()))

    def split(phrase: str) -> tuple[tuple[str | None, ...], tuple[tuple[int, str], ...], tuple[str, ...]]:
        words: list[str | None] = []
        slots = []
        values = []
        for index, token in enumerate(_parts(phrase, known)):
            if token[0] in {'"', '“'} or token in known:
                kind, value = _reading(token)
                if value not in known:
                    raise ValueError("The record has an unknown name.")
                slots.append((index, kind))
                values.append(value)
                words.append(None)
            else:
                words.append(token)
        if len(slots) != len(fields):
            raise ValueError("The record must name each field exactly once.")
        return tuple(words), tuple(slots), tuple(values)

    literals, slots, first = split(records[0])
    frame, shape, second = split(records[1])
    if frame != literals or shape != slots or first == second:
        raise ValueError("Expected two distinct records with the same wording.")
    # At most 6! orders. Never discard an alternative because it gives
    # an inconvenient answer to the eventual question.
    order = None
    for candidate in permutations(fields):
        if all(fits(dict(zip(candidate, row, strict=True))) for row in (first, second)):
            if order is not None:
                raise ValueError("More than one field order satisfies the constraints.")
            order = candidate
    if order is None:
        raise ValueError("No order satisfies the constraints.")
    wording = LearnedWording(literals, tuple(
        (index, role, kind) for (index, kind), role in zip(slots, order, strict=True)
    ), known)
    wording.require_asserted()
    for index, phrase in enumerate(records[2:], start=2):
        event = wording.read(phrase)
        if index == 2 and tuple(event[role] for role in order) in (first, second):
            raise ValueError("The check must be a separate record.")
        if not fits(event):
            raise ValueError("A later record contradicts the inferred order.")
    return wording
