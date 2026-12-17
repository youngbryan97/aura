"""Construct pure Python list reductions from a complete typed specification."""

from __future__ import annotations

import ast
import keyword
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

_RESULTS = {"sum": "sum", "minimum": "min", "maximum": "max", "length": "len"}
_SIGNATURE = re.compile(r"`(?P<name>[^()`\s]+)\(\s*(?P<argument>[^()`\s]+)\s*\)`")


class IntegerListFunction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    name: str = Field(min_length=1, max_length=96)
    argument: str = Field(min_length=1, max_length=96)
    reduction: Literal["sum", "minimum", "maximum", "length"]
    non_empty: bool = False


def compile_integer_list_function(spec: IntegerListFunction) -> tuple[str, str, dict[str, Any]]:
    primitive = _RESULTS[spec.reduction]
    for name in (spec.name, spec.argument):
        if not name.isascii() or not name.isidentifier() or keyword.iskeyword(name) or name == primitive:
            raise ValueError("the function and input need identifiers that preserve the reduction binding")
    if primitive in {"min", "max"} and not spec.non_empty:
        raise ValueError("minimum and maximum need a non-empty input or an empty-list result")
    body = ast.Return(value=ast.Call(func=ast.Name(primitive, ast.Load()),
                                    args=[ast.Name(spec.argument, ast.Load())], keywords=[]))
    definition = ast.FunctionDef(name=spec.name, args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg=spec.argument)], kwonlyargs=[], kw_defaults=[], defaults=[],
    ), body=[body], decorator_list=[], type_params=[])
    tree = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    source = ast.unparse(tree)
    if ast.dump(ast.parse(source)) != ast.dump(tree):
        raise ValueError("the emitted function differs from the checked reduction")
    return source, primitive, {"status": "proved", "specification": spec.model_dump(), "primitive": primitive}


def read_integer_list_function(text: str) -> dict[str, Any] | None:
    """Read a request with an explicit signature, one result, and a list of integers."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates

    if len(text) > 4096:
        return None
    signatures = list(_SIGNATURE.finditer(text))
    if len(signatures) != 1:
        return None
    signature, = signatures
    marker = "funcname"
    doc = parse(text[:signature.start()] + marker + text[signature.end():])
    if doc is None or denied_predicates(doc):
        return None
    sentence, *remaining = doc.sents
    root = sentence.root
    directions = directed_predicates(doc)
    if root.i not in directions or root.lemma_ not in {"write", "create", "define", "implement"}:
        return None
    significant = [token for token in sentence if not (token.is_space or token.is_punct and token.text != "-")]
    names = [token for token in significant if token.text == marker]
    namespaces = [token for token in significant if token.lower_ == "python"]
    functions = [token for token in significant if token.lemma_ == "function"]
    returners = [token for token in significant if token.lemma_ == "return" and token.pos_ == "VERB"]
    if any(len(group) != 1 for group in (names, namespaces, functions, returners)):
        return None
    name, = names
    namespace, = namespaces
    function, = functions
    returned, = returners
    if not root.i < namespace.i < function.i < name.i < returned.i:
        return None
    if [token.lemma_.lower() for token in significant if root.i < token.i < returned.i
            and token not in (namespace, function, name)] not in (["a"], ["a", "that"], []):
        return None
    result = [token.lemma_.lower() for token in significant if token.i > returned.i]
    if len(result) < 6 or result[0] != "the" or result[1] not in _RESULTS or result[2] != "of":
        return None
    # Parse the entire input type. Unconsumed modifiers could change the
    # required computation, for example "distinct integers" or "sorted".
    bounds = result[3:-3]
    if (result[-3:] != ["list", "of", "integer"] or not bounds or bounds[0] != "a"
            or bounds[1:] not in ([], ["finite"], ["non", "-", "empty"], ["non", "-", "empty", "finite"])):
        return None
    if len(remaining) > 1:
        return None
    if remaining and [token.lemma_.lower() for token in remaining[0] if not token.is_punct] != [
        "return", "only", "one", "python", "code", "block",
    ]:
        return None
    return {**signature.groupdict(), "reduction": result[1], "non_empty": "empty" in bounds}
