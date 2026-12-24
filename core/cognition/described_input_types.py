"""Derive a whole input correspondence from the registered tool's type descriptions."""

from __future__ import annotations

import re
from typing import Annotated, Any, get_args, get_origin

from core.cognition.documented_options import text_options
from core.cognition.explicit_role_addresses import noun_phrase_role
from core.learning.paired_roles import unique_correspondence

_KINDS: dict[str, tuple[type, ...]] = {
    "integer": (int,), "whole number": (int,), "number": (int, float),
    "decimal": (float,), "string": (str,), "text": (str,), "boolean": (bool,),
}
_INPUTS = re.compile(r"(?:it\s+)?(?:takes|accepts|requires|uses)\s+(.+)", re.I)
_SEPARATOR = re.compile(r"\s*[,;]\s*(?:and\s+)?|\s+and\s+", re.I)
_LABEL = re.compile(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*(?: [^\W\d_]+(?:[-’'][^\W\d_]+)*){0,6}")
_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)


def _role_and_kind(clause: str) -> tuple[str, bool, tuple[type, ...]] | None:
    """Read both 'a list of integers for weights' and 'weights (a list of integers)'."""
    clause = clause.casefold()
    if typed := re.fullmatch(r"([^()]+?)\s*\(([^()]+)\)", clause):
        label, kind = typed.groups()
    elif before := re.fullmatch(r"(.+?) (?:for|as) (.+)", clause):
        kind, label = before.groups()
    else:
        return None
    kind = _ARTICLE.sub("", kind)
    many = kind.startswith(("list of ", "array of "))
    if many:
        kind = kind.partition(" of ")[2].removesuffix("s")
    if kind not in _KINDS or not _LABEL.fullmatch(label):
        return None
    role = noun_phrase_role(label)
    return (role, many, _KINDS[kind]) if role else None


def _accepts(info: Any, many: bool, kinds: tuple[type, ...]) -> bool:
    annotation = info.annotation
    if many:
        if get_origin(annotation) is not list or len(get_args(annotation)) != 1:
            return False
        annotation, = get_args(annotation)
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
    return annotation in kinds or (str in kinds and bool(text_options(annotation)))


def typed_input_roles(sentence: str, fields: dict[str, Any]) -> dict[str, str] | None:
    """Do not use argument values, field order or example answers to resolve a tie."""
    declaration = _INPUTS.fullmatch(sentence)
    if not declaration or not 1 <= len(fields) <= 12:
        return None
    clauses = _SEPARATOR.split(declaration[1])
    if len(clauses) != len(fields):
        return None
    named = {name: noun_phrase_role(info.description) for name, info in fields.items() if info.description}
    if not all(named.values()):
        return None
    choices = {}
    for clause in clauses:
        reading = _role_and_kind(clause)
        if reading is None:
            return None
        role, many, kinds = reading
        if role in choices:
            return None
        choices[role] = {
            name for name, info in fields.items()
            if named.get(name, role) == role and _accepts(info, many, kinds)
        }
    unique = unique_correspondence(set(fields), choices)
    return {name: role for role, name in unique.items()} if unique else None
