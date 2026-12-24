"""Learn how a speaker encodes readings from events recorded in two forms.

The only candidates are one-to-one assignments between human roles and
the slots of the shorter form. A repeated number may initially leave several
assignments open. Keep the common assignment only when it is unique from
support events alone. Neither the calculation nor its checks can break ties.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import category

from core.learning.measurement_words import MeasurementText, measurement_text
from core.learning.prose_observations import (
    _INTEGER,
    named_value_spans,
    read_observations,
    valid_label,
)
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS

_RECORD = re.compile(
    r"(?P<long>[^.?!()\n]*)\((?P<short>[^.?!()\n]+)\)[ \t]*(?:[.;]\s*|\n\s*|$)"
)
_AGAIN = re.compile(r",?\s+(?:written|recorded|logged) as\s*$", re.I)
_NUMBER = re.compile(_INTEGER)
Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class LearnedLayout:
    slots: tuple[tuple[str, str], ...]
    separator: str
    witnesses: tuple[Span, ...]
    events: tuple[tuple[int, tuple[int, ...]], ...]

    def record(self) -> dict:
        return {"slots": [key for key, _ in self.slots], "separator": self.separator,
                "events": [{"index": index, "readings": list(row)} for index, row in self.events]}

    def evidence(self) -> dict:
        return {"learned_layout": {"roles": dict(self.slots), "separator": self.separator,
                                    "witnesses": [list(span) for span in self.witnesses]}}

    def describe(self) -> str:
        names = ", ".join(f"{key} → {name}" for key, name in self.slots)
        return f"I matched the two forms across {len(self.events)} records ({names}). "

    def blank_result(self, examples: dict) -> str:
        """Show the owner how to use this exact layout on a known input."""
        example = examples["support"][self.events[0][0]]
        values = dict(zip(examples["fields"], example["inputs"], strict=True))
        return self.encode({**values, examples["outcome"]: "_"}).removesuffix(".")

    def encode(self, values: dict[str, int | str]) -> str:
        if self.separator:
            body = f" {self.separator} ".join(str(values[role]) for _, role in self.slots)
        else:
            body = ", ".join(f"{key}={values[role]}" for key, role in self.slots)
        return f"({body})."


@dataclass(frozen=True, slots=True)
class DecodedRecords:
    fields: tuple[str, ...]
    outcome: str
    examples: tuple[tuple[int, ...], ...]
    spans: tuple[tuple[Span, ...], ...]
    layout: LearnedLayout
    end: int


def _slots(text: str) -> tuple[str, dict[str, Span]]:
    """A key or an exact position identifies a value. Never mix the two."""
    if "=" in text or ":" in text:
        spans = named_value_spans(text)
        if not all(_NUMBER.fullmatch(text[a:b]) for a, b in spans.values()):
            raise ValueError("A compact reading must be a whole number.")
        return "", spans
    items = tuple(_NUMBER.finditer(text))
    if len(items) < 2 or text[:items[0].start()].strip() or text[items[-1].end():].strip():
        raise ValueError("The compact record needs a complete series of readings.")
    separators = {text[a.end():b.start()].strip() for a, b in zip(items, items[1:], strict=False)}
    if len(separators) != 1:
        raise ValueError("The record changes its separator.")
    symbol, = separators
    if not _separator(symbol):
        raise ValueError("The readings need an unambiguous column separator.")
    return symbol, {str(i): item.span() for i, item in enumerate(items, 1)}


def _separator(symbol: str) -> bool:
    return symbol in {",", "|", ";"} or len(symbol) == 1 and category(symbol) == "So"


class _TiedColumnsError(ValueError):
    def __init__(self, groups: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]) -> None:
        super().__init__("The paired observations do not identify a unique layout.")
        self.groups = groups


@dataclass(frozen=True)
class LayoutGap:
    roles: tuple[str, ...]
    groups: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]
    insert_at: int
    end: int
    count: int

    def evidence(self) -> dict:
        return {"groups": [{"slots": list(slots), "roles": list(names)} for slots, names in self.groups],
                "insert_at": self.insert_at, "observations": self.count, "roles": list(self.roles)}

    def question(self) -> str:
        describe = ", ".join(
            f"{' and '.join(names)} in slots {' and '.join(keys)}" for keys, names in self.groups
        )
        return (f"The paired readings leave a tie for {describe}. "
                "Can you give one new example in both forms where those measurements differ?")


def _correspondence(
    roles: tuple[str, ...], slots: tuple[str, ...], pairs: list[tuple[tuple[int, ...], tuple[int, ...]]],
) -> tuple[tuple[str, str], ...]:
    if len(pairs) < 2 or len(roles) != len(slots) or len(set(slots)) != len(slots):
        raise ValueError("Two independent paired observations and one slot per role are required.")
    # Each column has a signature across events. Apart from shared names
    # (fixed points), equal signatures leave all permutations possible.
    fixed = set(roles).intersection(slots)
    groups: dict[tuple[str, ...], list[str]] = {}
    for index, slot in enumerate(slots):
        possible = tuple(role for column, role in enumerate(roles)
                         if (slot == role or (role not in fixed and slot not in fixed))
                         and all(long[column] == short[index] for long, short in pairs))
        groups.setdefault(possible, []).append(slot)
    # Candidate groups are equal or disjoint by construction. A mismatch
    # in multiplicity is a contradiction, never a request for more data.
    if any(len(names) != len(keys) for names, keys in groups.items()):
        raise ValueError("The paired observations disagree about the measurements.")
    tied = tuple((tuple(keys), names) for names, keys in groups.items() if len(keys) > 1)
    if tied:
        raise _TiedColumnsError(tied)
    return tuple((keys[0], names[0]) for names, keys in groups.items())


def restore_layout(examples: dict) -> LearnedLayout:
    """Re-induce the mapping using only the paired support readings, even after a restart."""
    data = examples.get("notation")
    if not isinstance(data, dict) or data.keys() != {"slots", "separator", "events"}:
        raise ValueError("The recorded layout is incomplete.")
    fields, outcome = examples["fields"], examples["outcome"]
    roles = (*fields, outcome)
    keys, sep, events = data["slots"], data["separator"], data["events"]
    support = examples["support"]
    if (not isinstance(sep, str) or not isinstance(keys, list) or len(keys) != len(roles)
            or not isinstance(events, list) or len(events) > len(support)
            or (sep and (not _separator(sep) or keys != [str(i + 1) for i in range(len(roles))]))
            or (not sep and not all(map(valid_label, keys)))):
        raise ValueError("The recorded slots are invalid.")
    pairs = []
    observed = []
    for event in events:
        if not isinstance(event, dict) or event.keys() != {"index", "readings"}:
            raise ValueError("A recorded observation needs its support index.")
        index, values = event["index"], event["readings"]
        if (type(index) is not int or not 0 <= index < len(support)
                or observed and index <= observed[-1][0]):
            raise ValueError("Each paired event must identify a separate support row in order.")
        row = support[index]
        long = (*row["inputs"], row["output"])
        if (not isinstance(values, list) or len(values) != len(roles)
                or len(long) != len(roles) or not all(type(v) is int for v in (*long, *values))):
            raise ValueError("Each recorded observation needs one integer per slot.")
        pairs.append((long, tuple(values)))
        observed.append((index, tuple(values)))
    mapping = _correspondence(roles, tuple(keys), pairs)
    return LearnedLayout(mapping, sep, (), tuple(observed))


_QUESTION = re.compile(
    r"(?:(?:and|how about|what about|what if|now)\s+)?"
    r"\((?P<body>[^()\n]+)\)(?P<ending>\?)?", re.I,
)


def compact_question(text: str, start: int = 0) -> bool:
    """A question mark is either the blank itself or punctuates a single blank."""
    match = _QUESTION.fullmatch(text.rstrip(), start)
    return bool(match and match["body"].count("_") == int(bool(match["ending"]))
                and match["body"].count("?") == int(not match["ending"]))


def record_spans(text: str, layout: LearnedLayout, outcome: str, *, question: bool = False) -> dict[str, Span]:
    """Recover the position of every role. Exactly the result must be blank."""
    if len(text) > 4096:
        raise ValueError("The application is too long.")
    if question:
        match = _QUESTION.fullmatch(text)
        if not match or not compact_question(text):
            raise ValueError("Ask for one missing measurement.")
        body, offset = match["body"], match.start("body")
    else:
        if not (text.startswith("(") and text.endswith(")")) or text.count("_") != 1 or "?" in text:
            raise ValueError("Leave the result slot blank with a single underscore.")
        body, offset = text[1:-1], 1
    # An isolated placeholder allows the very same parser to check a new
    # record. Never turn a partial number or identifier into a blank.
    sep, positions = _slots(body.replace("_", "0").replace("?", "0"))
    if sep != layout.separator or set(positions) != dict(layout.slots).keys():
        raise ValueError("The record does not match the learned layout.")
    spans = {}
    for key, name in layout.slots:
        a, b = positions[key]
        if name == outcome and body[a:b] not in {"_", "?"}:
            raise ValueError("Only the result slot may be blank.")
        spans[name] = (a + offset, b + offset)
    return spans


def bind_record(text: str, examples: dict) -> dict[str, int]:
    """An application must leave exactly the measured result blank."""
    layout = restore_layout(examples)
    source = measurement_text(text).text.strip().removesuffix(".")
    positions = record_spans(source, layout, examples["outcome"])
    return {field: int(source[slice(*positions[field])]) for field in examples["fields"]}


def learn_layout(view: MeasurementText, max_rows: int, *, diagnose: bool = False) -> DecodedRecords | LayoutGap:
    from core.learning.measurement_roles import observed_measurements
    from core.learning.observed_procedure import support_size

    text = view.text
    cursor = len(text) - len(text.lstrip())
    records = []
    while record := _RECORD.match(text, cursor):
        if len(records) >= max_rows:
            raise ValueError("Too many compact observations.")
        records.append(record)
        cursor = record.end()
    if len(records) < 4:
        raise ValueError("Supply at least four complete events, including two recorded both ways.")

    support = support_size(len(records))
    witnesses, readings, pairs, events = [], [], [], []
    descriptions = {}
    roles = ()
    frame = None
    for index, record in enumerate(records):
        separator, positions = _slots(record["short"])
        offset = record.start("short")
        compact = {key: (offset + a, offset + b) for key, (a, b) in positions.items()}
        if not index:
            slots, delimiter = tuple(compact), separator
        if readings and compact.keys() != readings[0].keys():
            raise ValueError("The records do not use the same slots.")
        if separator != delimiter:
            raise ValueError("The records use different separators.")
        readings.append(compact)
        description = _AGAIN.sub("", record["long"]).strip()
        if not description:
            if record["long"].strip():
                raise ValueError("A reading is missing its description.")
            continue
        try:
            fields, outcome, case = read_observations(
                description, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=1, min_rows=1,
            )
            predicates = ()
        except ValueError:
            fields, outcome, case, evidence = observed_measurements(
                description + ".", max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=1, min_rows=1,
            )
            predicates = tuple(evidence["roles"])
        if not roles:
            roles = (*fields, outcome)
            frame = predicates
        # Matching unit names alone cannot justify changing the measured
        # relation between events. Preserve the full reporting predicate.
        if (*fields, outcome) != roles or predicates != frame:
            raise ValueError("The named events describe different measurements.")
        values = (*case[0]["inputs"], case[0]["output"])
        if not all(type(v) is int for v in values):
            raise ValueError("The named measurements must all be integers.")
        descriptions[index] = values
        if index < support:
            witnesses.append(view.span(record.span("long")))
            short = tuple(int(text[slice(*compact[key])]) for key in slots)
            pairs.append((values, short))
            events.append((index, short))

    try:
        mapping = _correspondence(roles, slots, pairs)
    except _TiedColumnsError as tie:
        if (not diagnose or len(records) >= max_rows
                or len({row[:-1] for row in descriptions.values()}) != len(descriptions)):
            raise
        # Reserve all the original check rows. Inserting just after the
        # first event keeps the new witness on the training side.
        return LayoutGap(roles, tie.groups, view.original(records[0].end()), cursor, len(records))
    keys = {role: key for key, role in mapping}
    positions = tuple(tuple(record[keys[role]] for role in roles) for record in readings)
    examples = tuple(tuple(int(text[a:b]) for a, b in slots) for slots in positions)
    if any(examples[index] != row for index, row in descriptions.items()):
        raise ValueError("A later event contradicts the learned correspondence.")
    if len({row[:-1] for row in examples}) != len(examples):
        raise ValueError("Each observation needs a different set of inputs.")
    layout = LearnedLayout(mapping, delimiter, tuple(witnesses), tuple(events))
    return DecodedRecords(roles[:-1], roles[-1], examples,
                          tuple(tuple(map(view.span, row)) for row in positions), layout, cursor)
