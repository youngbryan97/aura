"""Learn the fields of recurring records from independent finite constraints."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import permutations
from types import MappingProxyType

from core.learning.paired_wording import LearnedWording, _parts, _reading, _require_assertion, recheck_wording


_Table = tuple[tuple[str, ...], frozenset[tuple[str, ...]]]
_Order = tuple[str, ...]
_Position = tuple[int, int]  # wording, occurrence within that wording
_Link = tuple[str, str]


class AmbiguousRecord(ValueError):
    """Two orders disagree on the roles in this zero-based training record."""

    def __init__(self, index: int) -> None:
        super().__init__("More than one field order satisfies the constraints.")
        self.index = index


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

    def match(self, phrase: str) -> tuple[LearnedWording, dict[str, str]]:
        matches = []
        for form in self.forms:
            try:
                row = form.read(phrase)
            except ValueError:
                continue
            matches.append((form, row))
        if len(matches) != 1 or not _fits(matches[0][1], self.tables, self.conditions):
            raise ValueError("The record needs one established wording and a legal combination of labels.")
        return matches[0]

    def read(self, phrase: str) -> dict[str, str]:
        return self.match(phrase)[1]


def recheck_record_wordings(
    forms: tuple[LearnedWording, ...], domains: Mapping[str, Collection[str]],
    witnesses: list[tuple[tuple[str, ...], str]],
) -> RecordWordings:
    """Transfer only forms independently translated in the new vocabulary."""
    if (not 1 <= len(witnesses) <= 48 or not 1 <= len(domains) <= 16
            or any(not 1 <= len(values) <= 256 for values in domains.values())):
        raise ValueError("Expected bounded local witnesses and domains.")
    names = frozenset(v for values in domains.values() for v in values)
    grouped: dict[tuple[str | None, ...], list[tuple[tuple[str, ...], str]]] = {}
    seen = set()
    for event, phrase in witnesses:
        # The labels determine slots, never their order. Two translations
        # of the same event cannot establish separate forms.
        signature = tuple(None if word in names or word[0] in {'"', '“'} else word
                          for word in _parts(phrase, names))
        if event in seen:
            raise ValueError("The same event cannot serve as two translations.")
        seen.add(event)
        grouped.setdefault(signature, []).append((event, phrase))
    checked = tuple(recheck_wording(forms, domains, group) for group in grouped.values())
    tables = tuple(((name,), frozenset((v,) for v in values)) for name, values in domains.items())
    return RecordWordings(checked, tables)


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


def _unique_orders(
    training: list[list[tuple[str, ...]]], positions: list[_Position], links: Sequence[_Link],
    roles: tuple[str, ...], tables: tuple[_Table, ...], conditions: tuple[ConditionalField, ...],
    translations: Mapping[int, Mapping[str, str]],
) -> tuple[_Order, ...]:
    """Solve only on the first two rows of each wording. A missing link breaks the chain."""
    joins: list[list[tuple[_Position, _Position]]] = [[] for _ in training]
    if links:
        for left, right in zip(positions, positions[1:]):
            if left[1] < 2 and right[1] < 2:
                joins[max(left[0], right[0])].append((left, right))

    named = {}
    for index, event in translations.items():
        if type(index) is not int or not 0 <= index < len(positions) or positions[index][1] >= 2:
            raise ValueError("Translations must refer to a training record.")
        if set(event) != set(roles):
            raise ValueError("A translation must identify every role.")
        named[positions[index]] = event

    def consistent(group: int, order: _Order) -> bool:
        for i, row in enumerate(training[group]):
            event = dict(zip(order, row, strict=True))
            if not _fits(event, tables, conditions) or named.get((group, i), event) != event:
                return False
        return True

    candidates = [[order for order in permutations(roles) if consistent(group, order)]
                  for group in range(len(training))]
    if not all(candidates):
        raise ValueError("No order satisfies the constraints.")
    chosen: list[_Order] = []
    solution = None
    budget = 32_768

    def value(pos: _Position, role: str) -> str:
        group, index = pos
        return training[group][index][chosen[group].index(role)]

    def visit(group: int) -> None:
        nonlocal budget, solution
        if group == len(candidates):
            if solution is not None:
                for index, (g, i) in enumerate(positions):
                    if i < 2 and solution[g] != chosen[g]:
                        row = training[g][i]
                        if dict(zip(solution[g], row, strict=True)) != dict(zip(chosen[g], row, strict=True)):
                            raise AmbiguousRecord(index)
                # Even a perfect translation of the first two rows
                # cannot distinguish these orders. Keep the check blind.
                raise ValueError("More than one field order satisfies the constraints.")
            solution = tuple(chosen)
            return
        for order in candidates[group]:
            budget -= 1
            if budget < 0:
                raise ValueError("Could not establish uniqueness within the search budget.")
            chosen.append(order)
            if all(value(left, a) == value(right, b) for left, right in joins[group] for a, b in links):
                visit(group + 1)
            chosen.pop()

    visit(0)
    if solution is None:
        raise ValueError("No order preserves the links between consecutive records.")
    return solution


def _constraints(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str], conditional_fields: Sequence[ConditionalField], adjacent_fields: Sequence[_Link],
    *, minimum_records: int = 3,
) -> tuple[frozenset[str], tuple[_Table, ...], tuple[ConditionalField, ...]]:
    if (not 2 <= len(domains) <= 6 or not minimum_records <= len(records) <= 48 or len(relations) > 16
            or any(not role or not 1 <= len(values) <= 256 for role, values in domains.items())):
        raise ValueError("Expected bounded fields, vocabulary and enough independent records.")
    fields = {role: frozenset(values) for role, values in domains.items()}
    if len(adjacent_fields) > 16 or any(
        len(pair) != 2 or not set(pair) <= fields.keys() for pair in adjacent_fields
    ):
        raise ValueError("Adjacent links must name fields in the supplied schema.")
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
    return known, constraints, tuple(checked)


def _split_record(
    phrase: str, known: frozenset[str], width: int,
) -> tuple[tuple[str | None, ...], tuple[str, ...]]:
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
    if len(values) != width:
        raise ValueError("The record must name each field exactly once.")
    return tuple(words), tuple(values)


@dataclass(frozen=True)
class AnchoredForm:
    """The form of a shortened sequence, without labels or state from the source."""

    frame: tuple[str | None, ...]
    order: _Order
    link: _Link


def read_anchored_records(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str], *, anchor: Mapping[str, str], link: _Link,
    conditional_fields: Sequence[ConditionalField] = (),
) -> tuple[dict[str, str], ...]:
    """Recover one omitted field in a continuous run that begins with a full record.

    The caller supplies the direction of the link independently of the query.
    Return only complete rows. The short form has no meaning outside the run.
    """
    _, rows = anchored_run(domains, relations, records, anchor=anchor, link=link,
                           conditional_fields=conditional_fields)
    return rows


def anchored_run(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str], *, anchor: Mapping[str, str], link: _Link,
    conditional_fields: Sequence[ConditionalField] = (),
    previous: AnchoredForm | None = None, translation: Mapping[str, str] | None = None,
) -> tuple[AnchoredForm, tuple[dict[str, str], ...]]:
    """Infer an order, or recheck an earlier one against an independently translated first entry."""
    if (previous is None) != (translation is None):
        raise ValueError("Reusing a linked form requires a local translation.")
    required = 3 if previous is None else 2
    known, tables, conditions = _constraints(domains, relations, records, conditional_fields, (link,),
                                             minimum_records=required)
    source, inherited = link
    initial = dict(anchor)
    if source == inherited or set(anchor) != domains.keys() or not _fits(initial, tables, conditions):
        raise ValueError("The link needs two distinct roles and a complete, consistent first record.")
    visible = tuple(key for key in domains if key != inherited)
    rows = [_split_record(phrase, known, len(visible)) for phrase in records]
    frame = rows[0][0]
    if len({values for _, values in rows[:required]}) < required or any(words != frame for words, _ in rows):
        raise ValueError("The shortened form needs distinct reports and a separate check.")
    _require_assertion(" ".join(word if word is not None else "label" for word in frame))

    def extend(previous: dict[str, str], order: _Order, values: tuple[str, ...]) -> dict[str, str] | None:
        event = dict(zip(order, values, strict=True))
        event[inherited] = previous[source]
        return event if _fits(event, tables, conditions) else None

    if previous is None:
        candidates = []
        for order in permutations(visible):
            first = extend(initial, order, rows[0][1])
            if first is not None and extend(first, order, rows[1][1]) is not None:
                candidates.append(order)
        if len(candidates) != 1:
            raise ValueError("The first two abbreviated records must establish one field order.")
        form = AnchoredForm(frame, candidates[0], link)
    else:
        if (previous.frame != frame or previous.link != link or len(previous.order) != len(visible)
                or set(previous.order) != set(visible) or len(set(rows[0][1])) != len(visible)
                or extend(initial, previous.order, rows[0][1]) != translation):
            raise ValueError("The local translation must establish every role in the earlier linked form.")
        form = previous
    chain = [initial]
    for _, values in rows:
        if chain[-1][source] in values:
            raise ValueError("The previous result could already be a named field in the next entry.")
        row = extend(chain[-1], form.order, values)
        if row is None or row == initial:
            raise ValueError("A later record breaks the link or repeats the anchor.")
        chain.append(row)
    return form, tuple(chain)


def infer_record_wordings(
    domains: Mapping[str, Collection[str]],
    relations: Mapping[tuple[str, ...], Collection[tuple[str, ...]]],
    records: Sequence[str], *, conditional_fields: Sequence[ConditionalField] = (),
    adjacent_fields: Sequence[_Link] = (),
    translations: Mapping[int, Mapping[str, str]] | None = None,
) -> RecordWordings:
    """Infer each field order from its first two records, then try to falsify it.

    Each name occupies an unambiguous or quoted span, each role occurs once, and
    everything else must repeat verbatim. The constraints originate outside
    the records. Each adjacent pair names a field on the previous record
    and the matching field on the next. A third record checks consistency only. It is
    neither evidence for choosing an order nor independent proof of meaning.
    """
    known, constraints, conditions = _constraints(domains, relations, records, conditional_fields, adjacent_fields)
    fields = tuple(domains)

    # Partition by the literal surface alone. No labels, position in the log,
    # outcome or fit to a proposed order can decide group membership.
    indices = {}
    groups: list[list[tuple[str, ...]]] = []
    positions = []
    for phrase in records:
        literals, values = _split_record(phrase, known, len(fields))
        if literals not in indices:
            indices[literals] = len(groups)
            groups.append([])
        group = indices[literals]
        positions.append((group, len(groups[group])))
        groups[group].append(values)
    if any(len(rows) < 3 or len(set(rows[:3])) != 3 for rows in groups):
        raise ValueError("Each wording needs two distinct records and a separate check.")
    orders = _unique_orders([rows[:2] for rows in groups], positions, adjacent_fields,
                            fields, constraints, conditions, translations or {})
    forms = []
    earlier: set[tuple[str, ...]] = set()
    for literals, rows, order in zip(indices, groups, orders, strict=True):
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
    if adjacent_fields:
        previous = None
        for group, index in positions:
            event = dict(zip(orders[group], groups[group][index], strict=True))
            if previous is not None and any(previous[a] != event[b] for a, b in adjacent_fields):
                raise ValueError("A later record breaks the declared continuity.")
            previous = event
    return RecordWordings(tuple(forms), constraints, conditions)
