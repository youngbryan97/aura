"""Align measurements by the clauses they occupy, before looking at their values.

Infer a set of roles from the first complete case. Preserve which measurements
are conditions, which are reported, and both sides of each quantity. Only the
order of peers, grammatical question movement and presentation can vary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.measured_speech import measured_speech
from core.learning.prose_observations import valid_label
from core.learning.repeated_observations import PassageReading

_SLOT = re.compile(r"\bhow\s+(?:many|much)\b|(?<!\S)[+-]?[0-9]{1,10}(?!\S)", re.I)
_CONTEXT = re.compile(r"\b(?:with|given|for)\b", re.I)
_SEPARATOR = re.compile(r"\s*(?:[,;]\s*(?:and\b)?|\band\b)\s*", re.I)
_SENTENCE = re.compile(r"[^.?]+[.?]")
_AUXILIARY = re.compile(r"(?:(.+?) )?(do|does|did|will|can|is|are|was|were) (.+)")


@dataclass(frozen=True, slots=True)
class Role:
    context: str
    before: str
    after: str

    def name(self) -> str:
        return " ".join(part for part in (self.context, self.before, "□", self.after) if part)


@dataclass(frozen=True, slots=True)
class _Reading:
    role: Role
    span: tuple[int, int]
    value: int | None


def _words(text: str, *, initial: bool = False) -> str:
    label = " ".join(text.split())
    if initial and label and label.split()[0].istitle():
        label = label[0].lower() + label[1:]
    if label and not valid_label(label.casefold()):
        raise ValueError("The measured phrase must be fully accounted for.")
    return label


def _clause(text: str, start: int, end: int, context: str) -> _Reading:
    chunk = text[start:end]
    slots = list(_SLOT.finditer(chunk))
    if len(slots) != 1:
        raise ValueError("Each clause must name exactly one quantity.")
    slot, = slots
    before = _words(chunk[:slot.start()], initial=not text[:start].rstrip() or text[:start].rstrip().endswith("."))
    after = _words(chunk[slot.end():])
    if not before and not after:
        raise ValueError("The quantity needs a role.")
    value = None if slot[0][0].isalpha() else int(slot[0])
    return _Reading(Role(context, before, after), (start + slot.start(), start + slot.end()), value)


def _peers(text: str, start: int, end: int, context: str) -> list[_Reading]:
    readings = []
    for separator in _SEPARATOR.finditer(text, start, end):
        readings.append(_clause(text, start, separator.start(), context))
        start = separator.end()
    readings.append(_clause(text, start, end, context))
    return readings


def _sentence(text: str, sentence: re.Match[str]) -> list[_Reading]:
    start, end = sentence.start(), sentence.end() - 1
    markers = list(_CONTEXT.finditer(text, start, end))
    if not markers:
        return _peers(text, start, end, "")
    if len(markers) != 1:
        raise ValueError("An observation needs one unambiguous condition boundary.")
    marker, = markers
    context = marker[0].casefold()
    if text[start:marker.start()].strip():
        # The outcome precedes the conditions. Only an optional separating
        # comma may intervene, never another unparsed instruction.
        main = text[start:marker.start()].rstrip().removesuffix(",")
        given = _peers(text, marker.end(), end, context)
        result = _clause(text, start, start + len(main), "")
    else:
        boundary = text.rfind(",", marker.end(), end)
        if boundary < 0:
            raise ValueError("Separate the conditions from the measured result.")
        given = _peers(text, marker.end(), boundary, context)
        result = _clause(text, boundary + 1, end, "")
    return [*given, result]


def _question_roles(role: Role) -> set[Role]:
    """Undo English auxiliary inversion, retaining the subject and unit."""
    if role.context:
        raise ValueError("A stated condition cannot become the missing outcome.")
    possible = {role}
    if role.before or not (match := _AUXILIARY.fullmatch(role.after)):
        return possible
    units, auxiliary, predicate = match.groups()
    if auxiliary in {"do", "does", "did"}:
        subject, space, verb = predicate.rpartition(" ")
        if not space:
            return possible
        forms = {verb}
        if auxiliary == "does":
            forms = {verb + ("es" if verb.endswith(("s", "sh", "ch", "x", "z")) else "s")}
            if verb.endswith("y"):
                forms = {verb[:-1] + "ies"}
        elif auxiliary == "did":
            forms = {verb + "ed"} if not verb.endswith("e") else set()
        prefixes = {f"{subject} {form}" for form in forms}
    elif auxiliary in {"will", "can"}:
        subject, space, verb = predicate.rpartition(" ")
        prefixes = {f"{subject} {auxiliary} {verb}"} if space else set()
    else:
        prefixes = {f"{predicate} {auxiliary}"}
    return possible | {Role("", prefix, units or "") for prefix in prefixes}


def question_names_condition(text: str) -> bool:
    """Never recover an unknown in a condition by using a weaker positional frame."""
    last = text[text.rfind(".") + 1:]
    case = _SENTENCE.fullmatch(last.rstrip())
    if case is None:
        return False
    try:
        readings = _sentence(last, case)
    except ValueError:
        return False
    return any(reading.value is None and reading.role.context for reading in readings)


def align_measurements(text: str, *, max_inputs: int, max_rows: int, offset: int = 0) -> PassageReading:
    """Prove a one-to-one alignment of complete sentences with the inferred roles."""
    if len(text) > 4096 or not text.rstrip().endswith("?") or text.count("?") != 1 or offset < 0:
        raise ValueError("The measurements need one final question.")
    speech = measured_speech(text)
    text = speech.text
    if re.search(r"[0-9],[0-9]", text):
        raise ValueError("A comma inside a number cannot separate two measurements.")
    cases = list(_SENTENCE.finditer(text))
    if not 4 <= len(cases) - 1 <= max_rows or "".join(case[0] for case in cases) != text.rstrip():
        raise ValueError("The measurements must cover the whole problem.")
    records = [_sentence(text, sentence) for sentence in cases]
    roles = tuple(item.role for item in records[0])
    if not 2 <= len(roles) <= max_inputs + 1 or len(set(roles)) != len(roles):
        raise ValueError("Each field needs a distinct, bounded role.")
    aligned = []
    target = None
    for i, row in enumerate(records):
        assignments = {}
        for item in row:
            role = item.role
            if item.value is None:
                if i != len(records) - 1 or target is not None:
                    raise ValueError("Only the final measurement may have one unknown.")
                matches = _question_roles(role).intersection(roles)
                if len(matches) != 1:
                    raise ValueError("The question must identify one observed role.")
                role, = matches
                target = roles.index(role)
            if role in assignments:
                raise ValueError("A role was assigned twice in one case.")
            assignments[role] = item
        if assignments.keys() != set(roles):
            raise ValueError("Every case must have the same complete set of measurements.")
        aligned.append(tuple(assignments[role] for role in roles))
    if target is None:
        raise ValueError("No measured quantity was requested.")
    inputs = tuple(column for column in range(len(roles)) if column != target)
    for column in inputs:
        series = [row[column].value for row in aligned]
        if len(set(series[:-1])) == 1 and series[-1] != series[0]:
            raise ValueError("The question changes a fixed measurement.")
    inputs = tuple(column for column in inputs if len({row[column].value for row in aligned[:-1]}) > 1)
    values = tuple(tuple(row[column].value for column in inputs) for row in aligned)
    if len(set(values[:-1])) != len(records) - 1:
        raise ValueError("Supply distinct input measurements.")
    return PassageReading(
        inputs=values, outputs=tuple(row[target].value for row in aligned[:-1]),
        spans=tuple(tuple((offset + a, offset + b) for a, b in (item.span for item in row)) for row in aligned),
        input_columns=inputs, target_column=target, sentences_per_case=1,
        roles=tuple(role.name() for role in roles), repairs=speech.repairs, opening_end=speech.opening_end,
    )
