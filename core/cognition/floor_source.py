"""Read a complete formal problem with its exact input custody."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.reasoning.observed_choices import ChoiceReading

_SCHEMA = "aura.floor_problem.v1"
_SOLVE_ACTION = "solve"


@dataclass(frozen=True, slots=True)
class FloorTurnInput:
    data: str
    source_sha256: str
    show_receipt: bool
    choices: ChoiceReading | None = None


def has_floor_problem_syntax(message: str) -> bool:
    """Check for a typed document or a formal binder before scheduling a read."""
    from core.reasoning.integer_divisibility import fixed_divisor_question, integer_divisibility_question
    from core.reasoning.observed_choices import could_describe_choices
    from core.reasoning.quantified_integer_problem import quantified_integer_problem_start

    text = message.strip()
    return len(text) <= 96_000 and (
        text.startswith("{") or quantified_integer_problem_start(text) is not None or could_describe_choices(text)
        or integer_divisibility_question(text) is not None or fixed_divisor_question(text) is not None
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Floor request object has duplicate fields")
        out[key] = value
    return out


def _asks_for_its_value(frame: str) -> bool:
    """Read a single value gap whose subject is the formal problem."""
    from core.language.english_grammar import parse
    from core.language.typography import fold_typography

    # Substitute just the grammatical subject. The exact compiler reads its
    # mathematical content independently of the surrounding speech.
    frame = fold_typography(frame)
    doc = parse(frame + " this")
    if doc is None:
        return False
    words = tuple(token for token in doc if not token.is_space)
    if len(words) != 3:
        return False
    gap, copula, subject = words
    return (
        gap.lemma_.casefold() == "what" and gap.tag_ == "WP" and gap.dep_ == "attr"
        and copula.lemma_ == "be" and copula.tag_ == "VBZ" and copula.dep_ == "ROOT"
        and subject.idx == len(frame) + 1 and subject.dep_ == "nsubj"
        and gap.head == subject.head == copula
    )


def _requests_solution(frame: str) -> bool:
    """Bind a compiled operand to the direct command of the Floor reader."""
    from core.language.english_grammar import parse
    from core.language.typography import fold_typography
    from core.language.what_she_is_asked_to_do import requested_predicates, the_verbs_asked_of_her

    frame = fold_typography(frame).removesuffix(":").rstrip()
    carrier = frame + " this"
    document = parse(carrier)
    if document is None or len(tuple(document.sents)) != 1:
        return False
    root = next(document.sents).root
    operand = document[-1]
    if (root.lemma_ != _SOLVE_ACTION or operand.idx != len(frame) + 1
            or operand.dep_ not in {"obj", "dobj"} or operand.head != root
            or requested_predicates(document) != {root.i}
            or the_verbs_asked_of_her(carrier) != [_SOLVE_ACTION]):
        return False
    covered = {root.i, operand.i}
    for word in root.children:
        if word.dep_ == "nsubj" and "2" in word.morph.get("Person") and any(
            aux.dep_ == "aux" and aux.tag_ == "MD" and aux.i < word.i for aux in root.children
        ):
            covered.add(word.i)
        elif word.dep_ in {"intj", "aux"}:
            covered.add(word.i)
            if word.dep_ == "intj" and word.i + 1 < len(document) and document[word.i + 1].text == ",":
                covered.add(word.i + 1)
    return all(word.i in covered or word.is_space for word in document)


def floor_problem_from_message(message: str) -> FloorTurnInput | None:
    """Recognize a whole, explicitly expressed mathematical problem."""
    text = message.strip()
    if len(text) > 96_000:
        return None
    choices = None
    is_document = text.startswith("{")
    if is_document:
        try:
            row = json.loads(text, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return None
    else:
        from core.reasoning.quantified_integer_problem import (
            quantified_integer_problem_start,
            read_quantified_integer_problem,
        )

        start = quantified_integer_problem_start(text)
        if start is None:
            from core.reasoning.integer_divisibility import read_fixed_divisor_question, read_integer_divisibility
            from core.reasoning.observed_choices import read_choices

            choices = read_choices(message)
            if choices is not None:
                row = read_quantified_integer_problem(choices.notation())
            else:
                row = read_integer_divisibility(text) or read_fixed_divisor_question(text)
        else:
            row = read_quantified_integer_problem(text[start:])
            if row is not None and start:
                frame = text[:start].rstrip()
                if not (_asks_for_its_value(frame) or _requests_solution(frame)):
                    return None
    if not isinstance(row, dict) or row.get("schema") != _SCHEMA:
        return None
    return FloorTurnInput(json.dumps(row, separators=(",", ":")), hashlib.sha256(message.encode()).hexdigest(),
                          show_receipt=is_document, choices=choices)
