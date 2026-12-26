"""Induce a fixed wording from examples paired with independently read events."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace

from core.language.action_authority import action_source
from core.language.quantity_relations import unasserted_observation
from core.learning.paired_roles import match_roles

# Words keep internal punctuation. A quoted multiword name occupies one slot.
_PART = re.compile(r'"[^"\n]{1,96}"|“[^”\n]{1,96}”|\w+(?:[-’\x27]\w+)*|\S')


def _require_assertion(frame: str) -> None:
    if "if" in frame.casefold().split() or unasserted_observation(frame) or not action_source(frame).allows(0, len(frame)):
        raise ValueError("This wording does not assert an observation.")


def _parts(text: str, names: frozenset[str] = frozenset()) -> tuple[str, ...]:
    """Group unquoted words only at unambiguous, independently supplied name boundaries."""
    if not 0 < len(text) <= 256 or not text.isprintable():
        raise ValueError("The example needs one short complete phrase.")
    spans = tuple(_PART.finditer(text))
    tokens = tuple(match[0] for match in spans)
    if any(token in {'"', '“', '”'} for token in tokens):
        raise ValueError("An example has an unfinished quotation.")
    if not names:
        return tokens
    # Grouping a bare label must not hide a denial or a hypothetical.
    _require_assertion(" ".join("label" if t[0] in {'"', '“'} else t for t in tokens))
    grouped = []
    cursor = 0
    for i, start in enumerate(spans):
        for j in range(i, len(spans)):
            if not tokens[j][0].isalnum():
                break
            value = text[start.start():spans[j].end()]
            if value in names:
                if i < cursor:
                    raise ValueError("Overlapping names need quotation marks.")
                grouped.extend(tokens[cursor:i])
                grouped.append(value)
                cursor = j + 1
    grouped.extend(tokens[cursor:])
    return tuple(grouped)


def _reading(token: str) -> tuple[str, str]:
    if token[0] in {'"', '“'}:
        value = token[1:-1]
        if value and value == value.strip():
            return "quoted", value
    elif token[0].isalnum():
        return "word", token
    raise ValueError("A value needs a whole word or a quoted name.")


@dataclass(frozen=True)
class LearnedWording:
    """The unchanged words and the role and spelling convention of each varying slot."""

    literals: tuple[str | None, ...]
    bindings: tuple[tuple[int, str, str], ...]
    names: frozenset[str] = frozenset()

    def read(self, phrase: str) -> dict[str, str]:
        parts = _parts(phrase, self.names)
        if len(parts) != len(self.literals) or any(
            word is not None and word != part for word, part in zip(self.literals, parts, strict=True)
        ):
            raise ValueError("The phrase changes the learned relation.")
        values = {}
        for index, role, expected in self.bindings:
            kind, label = _reading(parts[index])
            if expected == "inventory":
                if label not in self.names:
                    raise ValueError("The record has an unknown name.")
            elif kind != expected:
                raise ValueError("The representation of one slot changed.")
            values[role] = label
        return values

    def require_asserted(self) -> None:
        """Reject a learned frame that explicitly withholds the observation."""
        # Placeholders keep names with words such as "not" out of the frame.
        frame = " ".join(word if word is not None else "label" for word in self.literals)
        _require_assertion(frame)


def recheck_wording(
    forms: tuple[LearnedWording, ...], domains: Mapping[str, Collection[str]],
    witnesses: list[tuple[tuple[str, ...], str]],
) -> LearnedWording:
    """Transfer syntax only, with an independent check of every role in the new vocabulary."""
    if not 1 <= len(forms) <= 16 or not 1 <= len(witnesses) <= 48 or not 1 <= len(domains) <= 16:
        raise ValueError("The new account needs bounded forms, roles and witnesses.")
    if any(not 1 <= len(values) <= 256 for values in domains.values()):
        raise ValueError("Each role needs its own vocabulary.")
    names = frozenset(value for values in domains.values() for value in values)
    expected = []
    for event, phrase in witnesses:
        row = dict(zip(domains, event, strict=True))
        if any(value not in domains[key] for key, value in row.items()):
            raise ValueError("A witness names an unobserved value.")
        expected.append((row, phrase))
    # Identical columns would also agree after swapping their roles.
    signatures = {tuple(row[key] for row, _ in expected) for key in domains}
    if len(signatures) != len(domains):
        raise ValueError("The new witnesses cannot distinguish all roles.")
    compatible = []
    for form in forms:
        if (len(form.bindings) != len(domains) or {key for _, key, _ in form.bindings} != domains.keys()
                or any(literal in names for literal in form.literals if literal is not None)):
            continue
        candidate = replace(form, names=names)
        try:
            candidate.require_asserted()
            if all(candidate.read(phrase) == row for row, phrase in expected):
                compatible.append(candidate)
        except ValueError:
            continue
    if len(compatible) != 1:
        raise ValueError("The new observations must confirm one previously checked wording.")
    return compatible[0]


def learn_wording(
    roles: tuple[str, ...], examples: list[tuple[tuple[str, ...], str]], *, names: frozenset[str] = frozenset(),
) -> LearnedWording:
    """Use the last independent pair only to falsify a reading induced from the others."""
    if (not 3 <= len(examples) <= 48 or not 1 <= len(roles) <= 16
            or len({event for event, _ in examples}) != len(examples)):
        raise ValueError("At least two distinct examples and a separate check are needed.")
    training, (check, phrase) = examples[:-1], examples[-1]
    rows = [_parts(words, names) for _, words in training]
    columns = tuple(zip(*rows, strict=True))
    varying = [i for i, column in enumerate(columns) if len(set(column)) > 1]
    if len(varying) != len(roles):
        raise ValueError("Too many or too few changing positions to infer a wording.")
    slots = tuple(f"slot {index}" for index in varying)
    pairs = [(event, tuple(_reading(parts[index])[1] for index in varying))
             for (event, _), parts in zip(training, rows, strict=True)]
    mapping = dict(match_roles(roles, slots, pairs))
    frame = LearnedWording(
        tuple(None if i in varying else column[0] for i, column in enumerate(columns)),
        tuple((i, mapping[slot], _reading(rows[0][i])[0]) for i, slot in zip(varying, slots, strict=True)),
        names,
    )
    for event, words in training:
        if frame.read(words) != dict(zip(roles, event, strict=True)):
            raise ValueError("The examples use different wording.")
    if frame.read(phrase) != dict(zip(roles, check, strict=True)):
        raise ValueError("The independent example contradicts the induced wording.")
    return frame
