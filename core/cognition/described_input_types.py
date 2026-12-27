"""Derive a whole input correspondence from the registered tool's type descriptions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any, get_args, get_origin

from annotated_types import Ge, Gt, Le, Lt, MaxLen, MinLen
from pydantic import Strict

from core.cognition.documented_options import text_options
from core.cognition.explicit_role_addresses import noun_phrase_role
from core.learning.measurement_words import measurement_text
from core.learning.paired_roles import unique_correspondence

_KINDS: dict[str, tuple[type, ...]] = {
    "integer": (int,), "whole number": (int,), "number": (int, float),
    "decimal": (float,), "string": (str,), "text": (str,), "boolean": (bool,),
}
_INPUTS = re.compile(r"(?:it\s+)?(?P<verb>takes|accepts|requires|uses)\s+(?P<items>.+)", re.I)
_SEPARATOR = re.compile(r"\s*[,;]\s*(?:and\s+)?|\s+and\s+", re.I)
_LABEL = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*(?: [^\W\d_]+(?:[-’'][^\W\d_]+)*){0,6}")
_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)
_RANGE = re.compile(r"(integer|whole number) from ([+-]?[0-9]{1,10}) to ([+-]?[0-9]{1,10})(?: inclusive)?")
_LENGTH = re.compile(r"(?:exactly ([0-9]{1,10})|([0-9]{1,10}) to ([0-9]{1,10})) (.+)")


@dataclass(frozen=True, slots=True)
class _Input:
    role: str
    many: bool
    kinds: tuple[type, ...]
    interval: tuple[int, int] | None


def _interval(info: Any, many: bool) -> tuple[int, int] | None:
    """Resolve only explicit outer length or integral bounds, never example values."""
    lo = 0 if many else None
    hi = None
    seen = set()
    for limit in info.metadata:
        if isinstance(limit, Strict):
            continue
        side = "lower" if type(limit) in (MinLen, Gt, Ge) else "upper"
        if side in seen:
            raise ValueError("A field has multiple constraints on the same endpoint.")
        seen.add(side)
        if many and type(limit) is MinLen and type(limit.min_length) is int:
            lo = limit.min_length
        elif many and type(limit) is MaxLen and type(limit.max_length) is int:
            hi = limit.max_length
        elif not many and type(limit) is Ge and type(limit.ge) is int:
            lo = limit.ge
        elif not many and type(limit) is Gt and type(limit.gt) is int:
            lo = limit.gt + 1
        elif not many and type(limit) is Le and type(limit.le) is int:
            hi = limit.le
        elif not many and type(limit) is Lt and type(limit.lt) is int:
            hi = limit.lt - 1
        else:
            raise ValueError("This metadata does not establish an interval.")
    return (lo, hi) if lo is not None and hi is not None and lo <= hi else None


def _role_and_kind(clause: str) -> _Input | None:
    """Read both 'a list of integers for weights' and 'weights (a list of integers)'."""
    clause = clause.casefold()
    if typed := re.fullmatch(r"([^()]+?)\s*\(([^()]+)\)", clause):
        label, kind = typed.groups()
    elif before := re.fullmatch(r"(.+?) (?:for|as) (.+)", clause):
        kind, label = before.groups()
    else:
        return None
    kind = _ARTICLE.sub("", kind)
    try:
        kind = measurement_text(kind).text
    except ValueError:
        return None
    many = kind.startswith(("list of ", "array of "))
    interval = None
    if many:
        kind = kind.partition(" of ")[2]
        if size := _LENGTH.fullmatch(kind):
            interval = int(size[1] or size[2]), int(size[1] or size[3])
            kind = size[4]
        kind = kind.removesuffix("s")
    elif bounds := _RANGE.fullmatch(kind):
        kind = bounds[1]
        interval = int(bounds[2]), int(bounds[3])
    if (interval and interval[0] > interval[1]) or kind not in _KINDS or not _LABEL.fullmatch(label):
        return None
    role = noun_phrase_role(label)
    return _Input(role, many, _KINDS[kind], interval) if role else None


def _accepts(info: Any, reading: _Input) -> bool:
    annotation = info.annotation
    if reading.many:
        if get_origin(annotation) is not list or len(get_args(annotation)) != 1:
            return False
        annotation, = get_args(annotation)
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
    if annotation not in reading.kinds and not (str in reading.kinds and text_options(annotation)):
        return False
    return reading.interval is None or _interval(info, reading.many) == reading.interval


def typed_input_roles(sentence: str, fields: dict[str, Any]) -> dict[str, str] | None:
    """Do not use argument values, field order or example answers to resolve a tie."""
    if not 1 <= len(fields) <= 12:
        return None
    clauses = []
    for part in re.split(r"\.\s+", sentence):
        declaration = _INPUTS.fullmatch(part)
        if not declaration:
            return None
        required = declaration["verb"].casefold() == "requires"
        clauses.extend((item, required) for item in _SEPARATOR.split(declaration["items"]))
    if len(clauses) != len(fields):
        return None
    named = {name: noun_phrase_role(info.description) for name, info in fields.items() if info.description}
    if not all(named.values()):
        return None
    choices = {}
    mandatory = set()
    for clause, required in clauses:
        reading = _role_and_kind(clause)
        if reading is None:
            return None
        role = reading.role
        if role in choices:
            return None
        if required:
            mandatory.add(role)
        try:
            choices[role] = {
                name for name, info in fields.items()
                if named.get(name, role) == role and _accepts(info, reading)
            }
        except ValueError:
            # An unknown constraint cannot count as evidence against
            # an alternative and make the other mapping look unique.
            return None
    unique = unique_correspondence(set(fields), choices)
    # A default contradicts a required operand. It cannot select among ties.
    if not unique or any(not fields[unique[role]].is_required() for role in mandatory):
        return None
    return {name: role for role, name in unique.items()}
