"""Read exact choices declared by a form from the owner's current words."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, get_args, get_origin

from core.cognition.values_in_words import apart
from core.cognition.what_each_input_is import Held
from core.language.action_authority import action_source

CHOICE = "declared option"
TRUTH_VALUES = {"true": True, "false": False}


def text_options(annotation: Any) -> tuple[str, ...]:
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    values = get_args(annotation) if get_origin(annotation) is Literal else ()
    if not 1 <= len(values) <= 64 or any(
        type(value) is not str or not 1 <= len(value) <= 96
        or value != value.strip() or not value.isprintable() for value in values
    ):
        return ()
    return values


def with_documented_options(
    form: type, said: str, existing: tuple[Held, ...], *, bounds: tuple[int, int],
) -> tuple[Held, ...]:
    values = {choice for field in form.model_fields.values() for choice in text_options(field.annotation)}
    admits_truth_value = any(field.annotation is bool for field in form.model_fields.values())
    if (not values and not admits_truth_value) or len(values) > 128:
        return existing
    options = sorted(map(re.escape, values), key=lambda value: (-len(value), value))
    if admits_truth_value:
        options.append(r"(?i:true|false)")
    exact = re.compile(r"(?<![\w-])(?:" + "|".join(options) + r")(?![\w-])")
    source = action_source(said)
    occupied = (*source.quoted, *(one.at for one in existing))
    added = [
        Held(match[0], CHOICE, CHOICE, "what was said", match.span())
        for match in exact.finditer(said, *bounds)
        if all(apart(match.span(), included) for included in occupied) and source.allows(*match.span())
    ]
    if not added:
        return existing
    return tuple(sorted((*existing, *added), key=lambda one: one.at))
