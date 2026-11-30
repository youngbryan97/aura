"""What is wrong with a program that can be read from its code as it is written, exactly, without running it or asking anyone.

A loop that counts along one list by its places, and takes out of another list at those places, takes the wrong things out of
the other: the places are the first list's. LIVE 30 November 2026 Hedgehog Hill's sparks went out with `s.apples.splice(i, 1)`
in a loop over `s.particles`, so each apple went when a spark of its own burst did, and its score 30 seconds into play was 10
where with `s.particles` it was 200. No test of it saw the apples, and a search that found that change was kept on its tests.
Read from its tree, it is a fault of the same kind a linter names: where a value comes from and where it is used do not
agree. Lists taken out of together at the same place (parallel lists, each spliced at it) are left alone.
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger("Aura.Making.WrongAsWritten")

__all__ = ["taken_by_the_places_of_another"]


def _walk(node: Any) -> Iterator[Any]:
    yield node
    for child in node.children:
        yield from _walk(child)


def _text(code: bytes, node: Any) -> str:
    return code[node.start_byte:node.end_byte].decode("utf-8", "replace")


def _function_of(node: Any, code: bytes) -> str:
    """The name of the function a node is in, where it has one."""
    while node is not None:
        if node.type in {"method_definition", "function_declaration"} and (name := node.child_by_field_name("name")) is not None:
            return _text(code, name)
        node = node.parent
    return ""


def _named_as(scope: Any, code: bytes) -> dict[str, str]:
    """What each name declared in a function stands for, where it is given something read of the state: `const ps = s.particles`."""
    named: dict[str, str] = {}
    for node in _walk(scope):
        if node.type == "variable_declarator":
            name, value = node.child_by_field_name("name"), node.child_by_field_name("value")
            if name is not None and name.type == "identifier" and value is not None and value.type in {"member_expression", "identifier"}:
                named[_text(code, name)] = _text(code, value)
    return named


def _counted(loop: Any, code: bytes) -> tuple[str, str] | None:
    """For a `for` loop, the name it counts with and the list whose length it counts along: `for (let i = xs.length - 1; ...)`
    or `for (let i = 0; i < xs.length; ...)`."""
    first = loop.child_by_field_name("initializer")
    if first is None:
        return None
    declared = next((n for n in _walk(first) if n.type == "variable_declarator"), None)
    name = declared.child_by_field_name("name") if declared is not None else None
    if name is None or name.type != "identifier":
        return None
    for part in (first, loop.child_by_field_name("condition")):
        for node in _walk(part) if part is not None else ():
            if node.type == "member_expression" and (prop := node.child_by_field_name("property")) is not None and _text(code, prop) == "length":
                return _text(code, name), _text(code, node.child_by_field_name("object"))
    return None


def _each_with_place(call: Any, code: bytes) -> tuple[str, str, Any] | None:
    """For `xs.forEach((x, i) => ...)`, the name of the place, the list, and the body."""
    callee = call.child_by_field_name("function")
    if callee is None or callee.type != "member_expression" or _text(code, callee.child_by_field_name("property")) != "forEach":
        return None
    args = call.child_by_field_name("arguments")
    given = next((n for n in (args.named_children if args is not None else []) if n.type in {"arrow_function", "function_expression", "function"}), None)
    params = given.child_by_field_name("parameters") if given is not None else None
    names = [n for n in (params.named_children if params is not None else []) if n.type == "identifier"]
    if len(names) < 2:
        return None
    return _text(code, names[1]), _text(code, callee.child_by_field_name("object")), given.child_by_field_name("body")


def _taken_out_at(body: Any, place: str, code: bytes) -> list[tuple[str, Any]]:
    """Each list spliced at that place in a body: `ys.splice(i, ...)`, with the call."""
    found = []
    for node in _walk(body):
        if node.type != "call_expression":
            continue
        callee, args = node.child_by_field_name("function"), node.child_by_field_name("arguments")
        if callee is None or callee.type != "member_expression" or args is None or not args.named_children:
            continue
        if _text(code, callee.child_by_field_name("property")) == "splice" and _text(code, args.named_children[0]) == place:
            found.append((_text(code, callee.child_by_field_name("object")), node))
    return found


def taken_by_the_places_of_another(source: str) -> list[str]:
    """Each place in a program's code where a loop counting along one list takes out of another at the places it counts, said
    where it is; nothing where there is none, or where the code cannot be read."""
    try:
        from core.making.many_ways import _parser

        code = source.encode()
        tree = _parser().parse(code)
    except ImportError as exc:
        logger.info("The program is not read as written: %s", exc)
        return []
    out: list[str] = []
    for node in _walk(tree.root_node):
        if node.type == "for_statement":
            counted = _counted(node, code)
            loop = (counted[0], counted[1], node.child_by_field_name("body")) if counted else None
        elif node.type == "call_expression":
            loop = _each_with_place(node, code)
        else:
            loop = None
        if loop is None or loop[2] is None:
            continue
        place, along, body = loop
        scope = node
        while scope.parent is not None and scope.type not in {"method_definition", "function_declaration"}:
            scope = scope.parent
        named = _named_as(scope, code)

        def same(a: str, b: str) -> bool:
            return named.get(a, a) == named.get(b, b)

        taken = _taken_out_at(body, place, code)
        if any(same(listed, along) for listed, _call in taken):
            continue  # its own list is taken out of at the same place: lists kept side by side
        for listed, call in taken:
            if not same(listed, along):
                where = _function_of(call, code)
                out.append(f"{'in ' + where + ', ' if where else ''}a loop counting along `{along}` takes out of `{listed}` at those "
                           f"places (`{_text(code, call)}`): the places are `{along}`'s")
    return out
