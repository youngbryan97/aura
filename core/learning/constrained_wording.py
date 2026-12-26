"""Learn the fields of recurring records from independent finite constraints."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from types import MappingProxyType

from core.learning.paired_wording import LearnedWording, _parts, _reading


_Table = tuple[tuple[str, ...], frozenset[tuple[str, ...]]]


@dataclass(frozen=True)
class ConditionalField:
    """Possible values for one field where the other fields give a known case."""

    when: tuple[str, ...]
    field: str
    cases: Mapping[tuple[str, ...], Collection[str]]

    def permits(self, event: Mapping[str, str]) -> bool:
        allowed = self.cases.get(tuple(event[name] for name in self.when))
        return allowed is None or event[self.field] in allowed


def _fits(
    event: dict[str, str], tables: tuple[_Table, ...], conditions: tuple[ConditionalField, ...],
) -> bool:
    return (all(tuple(event[key] for key in keys) in rows for keys, rows in tables)
            and all(rule.permits(event) for rule in conditions))


@dataclass(frozen=True)
class RecordWordings:
    """Read each new record with exactly one previously checked field order."""

    forms: tuple[LearnedWording, ...]
    tables: tuple[_Table, ...]
    conditions: tuple[ConditionalField, ...] = ()

    def read(self, phrase: str) -> dict[str, str]:
        matches = []
        for form in self.forms:
            try:
                row = form.read(phrase)
            except ValueError:
                continue
            matches.append(row)
        if len(matches) != 1 or not _fits(matches[0], self.tables, self.conditions):
            raise ValueError("The record needs one established wording and a legal combination of labels.")
        return matches[0]


def infer_record_fields(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str],
) -> LearnedWording:
    """Require one wording throughout a homogeneous batch."""
    forms = infer_record_wordings(domains, relations, records).forms
    if len(forms) != 1:
        raise ValueError("The records use different wording.")
    return forms[0]


def infer_record_wordings(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str], *, conditional_fields: Sequence[ConditionalField] = (),
) -> RecordWordings:
    """Infer each field order from its first two records, then try to falsify it.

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

    domains_as_tables = tuple(((role,), frozenset((v,) for v in values)) for role, values in fields.items())
    constraints = domains_as_tables + tuple(tables.items())
    if len(conditional_fields) > 16:
        raise ValueError("Expected bounded conditional fields.")
    checked = []
    for rule in conditional_fields:
        if (not rule.when or len(set(rule.when)) != len(rule.when)
                or rule.field not in fields or rule.field in rule.when
                or not set(rule.when) <= fields.keys() or not 1 <= len(rule.cases) <= 1024):
            raise ValueError("A conditional field needs known roles and listed cases.")
        cases = {}
        for values, allowed in rule.cases.items():
            if (len(values) != len(rule.when) or not 1 <= len(allowed) <= 256
                    or not set(allowed) <= fields[rule.field]
                    or any(value not in fields[key] for key, value in zip(rule.when, values, strict=True))):
                raise ValueError("Each conditional case needs values from its declared roles.")
            cases[values] = frozenset(allowed)
        checked.append(ConditionalField(rule.when, rule.field, MappingProxyType(cases)))
    conditions = tuple(checked)

    def split(phrase: str) -> tuple[tuple[str | None, ...], tuple[str, ...]]:
        words: list[str | None] = []
        values = []
        for token in _parts(phrase, known):
            if token[0] in {'"', '“'} or token in known:
                _, value = _reading(token)
                if value not in known:
                    raise ValueError("The record has an unknown name.")
                values.append(value)
                words.append(None)
            else:
                words.append(token)
        if len(values) != len(fields):
            raise ValueError("The record must name each field exactly once.")
        return tuple(words), tuple(values)

    # Partition by the literal surface alone. No labels, position in the log,
    # outcome or fit to a proposed order can decide group membership.
    groups = {}
    for phrase in records:
        literals, values = split(phrase)
        groups.setdefault(literals, []).append(values)
    forms = []
    earlier = set()
    for literals, rows in groups.items():
        if len(rows) < 3 or len(set(rows[:3])) != 3:
            raise ValueError("Each wording needs two distinct records and a separate check.")
        # At most 6! orders. No other group can resolve a tie.
        order = None
        for candidate in permutations(fields):
            if all(_fits(dict(zip(candidate, row, strict=True)), constraints, conditions) for row in rows[:2]):
                if order is not None:
                    raise ValueError("More than one field order satisfies the constraints.")
                order = candidate
        if order is None:
            raise ValueError("No order satisfies the constraints.")
        # With independently named values, quotes mark a boundary only.
        # Paired induction without inventories still preserves the notation.
        slots = (index for index, word in enumerate(literals) if word is None)
        wording = LearnedWording(literals, tuple(
            (index, role, "inventory") for index, role in zip(slots, order, strict=True)
        ), known)
        wording.require_asserted()
        events = set()
        for values in rows:
            event = dict(zip(order, values, strict=True))
            if not _fits(event, constraints, conditions):
                raise ValueError("A later record contradicts the inferred order.")
            events.add(tuple(event[role] for role in fields))
        if events & earlier:
            raise ValueError("Restating the same event cannot support another wording.")
        earlier.update(events)
        forms.append(wording)
    return RecordWordings(tuple(forms), constraints, conditions)
