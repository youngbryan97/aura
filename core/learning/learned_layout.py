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
from core.learning.number_wording import phrase_mapping, phrase_slots, write_phrase
from core.learning.paired_roles import TiedRolesError
from core.learning.paired_roles import match_roles as _correspondence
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
_REFERENCE_ROW = re.compile(r"(?P<description>[^.?!()\n]+)(?:\.\s*|\n\s*)")
_NUMBER = re.compile(_INTEGER)
Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class LearnedLayout:
    slots: tuple[tuple[str, str], ...]
    separator: str
    witnesses: tuple[Span, ...]
    events: tuple[tuple[int, tuple[int, ...]], ...]
    wording: tuple[str, ...] = ()
    check_index: int | None = None

    def record(self) -> dict:
        return {"slots": [key for key, _ in self.slots], "separator": self.separator,
                **({"wording": list(self.wording)} if self.wording else {}),
                **({"check_index": self.check_index} if self.check_index is not None else {}),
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
        if self.wording:
            body = write_phrase(self.wording, tuple(str(values[role]) for _, role in self.slots))
        elif self.separator:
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


def _slots(text: str) -> tuple[str, dict[str, Span], tuple[str, ...]]:
    """A key or an exact position identifies a value. Never mix the two."""
    if "=" in text or ":" in text:
        spans = named_value_spans(text)
        if not all(_NUMBER.fullmatch(text[a:b]) for a, b in spans.values()):
            raise ValueError("A compact reading must be a whole number.")
        return "", spans, ()
    if any(c.isalpha() for c in text):
        wording, spans = phrase_slots(text)
        return "", spans, wording
    items = tuple(_NUMBER.finditer(text))
    if len(items) < 2 or text[:items[0].start()].strip() or text[items[-1].end():].strip():
        raise ValueError("The compact record needs a complete series of readings.")
    separators = {text[a.end():b.start()].strip() for a, b in zip(items, items[1:], strict=False)}
    if len(separators) != 1:
        raise ValueError("The record changes its separator.")
    symbol, = separators
    if not _separator(symbol):
        raise ValueError("The readings need an unambiguous column separator.")
    return symbol, {str(i): item.span() for i, item in enumerate(items, 1)}, ()


def _separator(symbol: str) -> bool:
    return symbol in {",", "|", ";"} or len(symbol) == 1 and category(symbol) == "So"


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


def restore_layout(examples: dict) -> LearnedLayout:
    """Re-induce the mapping using only the paired support readings, even after a restart."""
    data = examples.get("notation")
    if not isinstance(data, dict) or data.keys() - {"wording", "check_index"} != {"slots", "separator", "events"}:
        raise ValueError("The recorded layout is incomplete.")
    fields, outcome = examples["fields"], examples["outcome"]
    roles = (*fields, outcome)
    keys, sep, events = data["slots"], data["separator"], data["events"]
    wording = data.get("wording", [])
    if "wording" in data and (not isinstance(wording, list) or not wording or sep):
        raise ValueError("The recorded wording is incomplete.")
    support = examples["support"]
    if (not isinstance(sep, str) or not isinstance(keys, list) or len(keys) != len(roles)
            or not isinstance(events, list) or len(events) > len(support)
            or (sep and not _separator(sep))
            or ((sep or wording) and keys != [str(i + 1) for i in range(len(roles))])
            or (not sep and not wording and not all(map(valid_label, keys)))):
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
    check_index = data.get("check_index")
    if "check_index" in data and (type(check_index) is not int or check_index not in {i for i, _ in observed}):
        raise ValueError("The independent check must refer to one saved support pair.")
    mapping = _layout_mapping(roles, tuple(keys), tuple(wording), pairs, tuple(observed), check_index)
    return LearnedLayout(mapping, sep, (), tuple(observed), tuple(wording), check_index)


def _layout_mapping(
    roles: tuple[str, ...], slots: tuple[str, ...], wording: tuple[str, ...],
    pairs: list[tuple[tuple[int, ...], tuple[int, ...]]], events: tuple[tuple[int, tuple[int, ...]], ...],
    check_index: int | None,
) -> tuple[tuple[str, str], ...]:
    if check_index is None:
        return phrase_mapping(roles, wording, pairs) if wording else _correspondence(roles, slots, pairs)
    checked, = (pair for event, pair in zip(events, pairs, strict=True) if event[0] == check_index)
    training = [pair for event, pair in zip(events, pairs, strict=True) if event[0] != check_index]
    if wording:
        return phrase_mapping(roles, wording, [*training, checked])
    mapping = _correspondence(roles, slots, training)
    named, compact = checked
    if any(compact[slots.index(slot)] != named[roles.index(role)] for slot, role in mapping):
        raise ValueError("The independent measurement contradicts the induced correspondence.")
    return mapping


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
    sep, positions, wording = _slots(body.replace("_", "0").replace("?", "0"))
    if sep != layout.separator or wording != layout.wording or set(positions) != dict(layout.slots).keys():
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


def _measurement(description: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...]]:
    from core.learning.measurement_roles import observed_measurements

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
    values = (*case[0]["inputs"], case[0]["output"])
    if not all(type(v) is int for v in values):
        raise ValueError("The named measurements must all be integers.")
    return (*fields, outcome), predicates, values


def learn_layout(view: MeasurementText, max_rows: int, *, diagnose: bool = False) -> DecodedRecords | LayoutGap:
    from core.learning.observed_procedure import support_size
    from core.learning.parallel_wording import shared_records

    text = view.text
    cursor = len(text) - len(text.lstrip())
    references = []
    while reference := _REFERENCE_ROW.match(text, cursor):
        if len(references) >= max_rows:
            raise ValueError("Too many independent measurements.")
        references.append(reference)
        cursor = reference.end()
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
        separator, positions, wording = _slots(record["short"])
        offset = record.start("short")
        compact = {key: (offset + a, offset + b) for key, (a, b) in positions.items()}
        if not index:
            slots, delimiter, phrasing = tuple(compact), separator, wording
        if readings and compact.keys() != readings[0].keys():
            raise ValueError("The records do not use the same slots.")
        if separator != delimiter or wording != phrasing:
            raise ValueError("The records use different separators.")
        readings.append(compact)
        description = _AGAIN.sub("", record["long"]).strip()
        if not description:
            if record["long"].strip():
                raise ValueError("A reading is missing its description.")
            continue
        if references:
            raise ValueError("The source mixes separate and paired descriptions.")
        names, predicates, values = _measurement(description)
        if not roles:
            roles = names
            frame = predicates
        # Matching unit names alone cannot justify changing the measured
        # relation between events. Preserve the full reporting predicate.
        if names != roles or predicates != frame:
            raise ValueError("The named events describe different measurements.")
        descriptions[index] = values
        if index < support:
            witnesses.append(view.span(record.span("long")))
            short = tuple(int(text[slice(*compact[key])]) for key in slots)
            pairs.append((values, short))
            events.append((index, short))

    check_index = None
    if references:
        # Only the frozen support partition is eligible. Every free-standing
        # description must be explained there, never by a test or query row.
        facts = [_measurement(ref["description"].strip()) for ref in references]
        roles, frame, _ = facts[0]
        if any(names != roles or predicates != frame for names, predicates, _ in facts):
            raise ValueError("The separate descriptions use different measurements.")
        rows = [tuple(int(text[slice(*row[key])]) for key in slots) for row in readings[:support]]
        matched = shared_records([values for _, _, values in facts], rows)
        if len(matched) != len(references):
            raise ValueError("Every named measurement needs a unique match in the support records.")
        # Freeze the final independent reference as the layout check.
        # Moving its compact row must not turn it into training evidence.
        check_index = matched[-1][1]
        for i, j in sorted(matched, key=lambda pair: pair[1]):
            descriptions[j] = facts[i][2]
            witnesses.append(view.span(references[i].span("description")))
            pairs.append((descriptions[j], rows[j]))
            events.append((j, rows[j]))

    try:
        mapping = _layout_mapping(roles, slots, phrasing, pairs, tuple(events), check_index)
    except TiedRolesError as tie:
        if (references or phrasing or not diagnose or len(records) >= max_rows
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
    layout = LearnedLayout(mapping, delimiter, tuple(witnesses), tuple(events), phrasing, check_index)
    return DecodedRecords(roles[:-1], roles[-1], examples,
                          tuple(tuple(map(view.span, row)) for row in positions), layout, cursor)
