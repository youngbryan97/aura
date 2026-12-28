"""Resolve a typed reference against declarations in the admitted dialogue."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from core.cognition.declared_request import _definition, _goal, _question_role
from core.cognition.described_operation import _OPERAND_GROUP, _OPERAND_LINK, _intent
from core.cognition.explicit_role_addresses import directed_document, noun_phrase_role
from core.cognition.reading_a_request import Part, Read, _ways
from core.cognition.values_in_words import exact_in
from core.cognition.what_each_input_is import Held, _role_label, held_in, literals_under_denial
from core.cognition.words_of_numbers import ORDINALS
from core.conversation.argument_sources import ArgumentSource
from core.conversation.request_coverage import markdown_fences
from core.conversation.rolling_dialogue import DialogueWindow
from core.language.action_authority import action_source
from core.language.direct_address import direct_modal_shells
from core.language.english_grammar import parse
from core.runtime.structured_input import extract_supplied_material
from core.runtime.what_is_wanted import one_of_few


@dataclass(frozen=True, slots=True)
class Mention:
    predicate: str
    object_role: str
    field_role: str
    ordinal: int | None
    at: tuple[int, int]


def request_reference(text: str) -> Mention | None:
    """Read one complete current directive, with either an object or an addressed field."""
    if not 0 < len(text) <= 1200 or not action_source(text).allows(0, len(text)):
        return None
    frame = directed_document(text)
    if frame is None:
        return None
    document, root, action_end = frame
    groups = list(_OPERAND_GROUP.finditer(text, action_end))
    if len(groups) > 1:
        return None
    if groups:
        edge, = groups
        owner = _intent(text[:edge.start()])
        if owner is None or owner[0] != root.lemma_:
            return None
        begin = edge.end()
    else:
        if set(range(root.i)) != direct_modal_shells(document):
            return None
        owner = root.lemma_, ""
        begin = action_end
    end = len(text.rstrip(" \t\r\n.?!"))
    while begin < end and text[begin].isspace():
        begin += 1
    words = text[begin:end].casefold().split()
    if len(words) < 2:
        return None
    ordinal = None
    if words[0] == "that":
        tail = words[1:]
    elif words[0] == "the" and len(words) >= 3 and words[1] in ORDINALS:
        ordinal = ORDINALS.index(words[1])
        tail = words[2:]
    else:
        return None
    role = "" if ordinal is not None and tail == ["one"] else noun_phrase_role(" ".join(tail))
    if not role and (ordinal is None or tail != ["one"]):
        return None
    return Mention(*owner, role, ordinal, (begin, end))


def _declaration(text: str) -> tuple[str, tuple[Held, ...]] | None:
    """Only the complete contents of an explicit declaration can supply values."""
    if (len(text) > 1200 or markdown_fences(text) or extract_supplied_material(text).has_material
            or not action_source(text).allows(0, len(text)) or literals_under_denial(text)):
        return None
    values = exact_in(text, held_in(text))
    if not 1 <= len(values) <= 12 or any(
        v.at is None or v.outside or v.asks or v.reference or v.antecedent or v.computation for v in values
    ):
        return None
    if len(values) == 1:
        assignment = _definition(text, 0, len(text), values[0])
        return (assignment.role, values) if assignment else None
    start = values[0].at[0]
    left = text[:start].rstrip()
    if not left.endswith(":") or text[values[-1].at[1]:].strip() not in ("", "."):
        return None
    if not all(_OPERAND_LINK.fullmatch(text[a.at[1]:b.at[0]]) for a, b in zip(values[:-1], values[1:], strict=True)):
        return None
    role = noun_phrase_role(left[:-1])
    return (role, values) if role else None


def _antecedent(window: DialogueWindow | None, role: str, ordinal: int | None) -> tuple[str, str, Held] | None:
    if window is None or len(window.messages) != len(window.user_turn_ids):
        return None
    choices = []
    for (speaker, text, _), turn in zip(window.messages, window.user_turn_ids, strict=True):
        if speaker != "user" or not turn:
            continue
        declaration = _declaration(text)
        if declaration is None:
            # An unclosed assertion about the same role can change its
            # antecedent. A past literal must not outvote it.
            doc = parse(text)
            if doc is not None and any(word.pos_ == "NOUN" and _role_label(word) == role for word in doc):
                return None
            continue
        if declaration[0] != role:
            continue
        values = declaration[1]
        if ordinal is None:
            choices.extend((turn, text, value) for value in values)
        else:
            # Keep every competing list even when the index is out of range.
            choices.append((turn, text, values[ordinal]) if 2 <= len(values) and ordinal < len(values) else None)
    return choices[0] if len(choices) == 1 else None


def referred_part(said: str, forms: Mapping[str, type], eligible: Callable[[str], bool],
                  window: DialogueWindow | None, mention: Mention) -> Part | None:
    """Resolve the argument and its source, independently of action authorization."""
    matches = []
    for way in _ways(forms):
        goal = _goal(way.wanted.sentence)
        if (goal is None or goal[0] != mention.predicate
                or mention.object_role and mention.object_role != goal[1]
                or not mention.object_role and mention.field_role and mention.field_role != goal[1]):
            continue
        if way.selector or len(way.wanted.takes) != 1 or len(way.wanted.needs) != 1 or one_of_few(way.form):
            continue
        field, = way.wanted.needs
        role = _question_role(way.asked_for[field], goal)
        if role and (not mention.field_role or mention.field_role == role):
            matches.append((way, field, role))
    if not any(eligible(way.tool) for way, _, _ in matches):
        return None
    span = (0, len(said))
    if len(matches) != 1:
        return Part(span, None)
    (way, field, role), = matches
    found = _antecedent(window, role, mention.ordinal)
    if found is not None:
        turn, source, literal = found
        if (value := way.as_the_input(field, literal)) is not None:
            origin = ArgumentSource.recorded(field, turn, source, literal.at, mention.at)
            return Part(span, Read(way.tool, "", way.action, {field: value}, (), 0.0, (origin,)))
    return Part(span, Read(way.tool, "", way.action, {}, (field,), 0.0))
