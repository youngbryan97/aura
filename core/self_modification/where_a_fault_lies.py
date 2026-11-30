"""Where a fault she heard was made in her source, read from her code and from nothing else.

A function that refuses what it was given (``raise ValueError("argv entries must not be empty")``), or reports what it
found (``record_degradation(RuntimeError("subsystem ... is unhealthy"))``), builds the error itself. An operation that
fails (``items[key]``) builds nothing. Her repair has to know which it was. A change that stops a refusal passes the
fault's test, and is no mend (core/self_modification/what_a_refusal_rests_on.py).

A fault is mended days after it was heard, and its line has moved by then. So a refusal is found by its words, which are
the error's. LIVE 26 and 27 November 2026 her loop offered two changes that each stopped a refusal that was right.

Until 30 November 2026 her model was asked where each fault lay, and what it said decided whether her loop went on.
"""
from __future__ import annotations

import ast
import hashlib
import re
from typing import Any

__all__ = ["imports_of", "raised_here", "refuses_at", "statement_at", "still_made_at", "the_function", "version_of",
           "what_to_look_up"]

#: How much of an error's words is kept (core/runtime/a_call_that_failed.py). One this long was cut there.
WORDS_KEPT = 500


def _name_called(node: ast.AST) -> str:
    """The name a call or a raise names: ``ValueError`` for ``ValueError(...)`` and ``errors.ValueError(...)``."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ""


def _kind(error_type: str) -> str:
    return str(error_type or "").rsplit(".", 1)[-1]


def statement_at(tree: ast.AST, line: int) -> ast.stmt | None:
    """The innermost statement holding ``line`` that is not a block (an if, a loop, a def): what ran there."""
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt) and not hasattr(node, "body") \
                and node.lineno <= line <= (node.end_lineno or node.lineno):
            if found is None or node.lineno >= found.lineno:
                found = node
    return found


def _what_it_builds(statement: ast.stmt | None, kind: str) -> ast.AST | None:
    """Where ``statement`` builds an error of ``kind``: what it raises, or what it hands to something that records it."""
    if statement is None or not kind:
        return None
    if isinstance(statement, ast.Raise):
        return statement.exc if statement.exc is not None and _name_called(statement.exc) == kind else None
    return next((node for node in ast.walk(statement) if isinstance(node, ast.Call) and _name_called(node) == kind), None)


def raised_here(source: str, line: int, error_type: str) -> bool:
    """Whether the statement at ``line`` builds the exception the fault raised: a raise of it, or a call that hands one
    it builds to something that records it. A bare ``raise`` hands on what was raised below, and an operation that
    failed (``items[key]``) built nothing; neither is the function's own doing."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return _what_it_builds(statement_at(tree, int(line or 0)), _kind(error_type)) is not None


def _function_of(source: str, qualname: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    wanted = str(qualname or "").split(".")

    def search(body: list[ast.stmt], path: list[str]) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = [*path, node.name]
                if here == wanted and not isinstance(node, ast.ClassDef):
                    return node
                if wanted[:len(here)] == here:
                    found = search(node.body, here)
                    if found is not None:
                        return found
        return None

    return search(tree.body, [])


def the_function(source: str, qualname: str) -> tuple[int, str] | None:
    """The function ``qualname`` names in ``source`` (``Class.method``), as its first line and its text; None if absent."""
    node = _function_of(source, qualname)
    if node is None:
        return None
    first = min([node.lineno, *(item.lineno for item in node.decorator_list)])
    return first, "\n".join(source.splitlines()[first - 1:node.end_lineno or node.lineno])


def version_of(source: str, qualname: str) -> str:
    """A digest of the function ``qualname`` as ``source`` has it, "" when it is not there: what was worked out of the
    function holds for as long as this does."""
    found = the_function(source, qualname)
    return hashlib.sha256(found[1].encode("utf-8")).hexdigest()[:16] if found is not None else ""


# ── a refusal, wherever its line is now ─────────────────────────────────────


def _written_in(node: ast.AST) -> list[str | None]:
    """The words written in ``node``, in order, with None for what is filled in as it runs."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else [None]
    if isinstance(node, ast.JoinedStr):
        return [word for part in node.values for word in _written_in(part)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_written_in(node.left), *_written_in(node.right)]
    return [None]


def _says(built: ast.AST, message: str) -> bool | None:
    """Whether what ``built`` says is ``message``; None where that cannot be told, since none of its words are written
    there, or none of them were kept."""
    if not isinstance(built, ast.Call) or len(built.args) != 1 or built.keywords:
        return None
    words = _written_in(built.args[0])
    if not any(word and word.strip() for word in words):
        return None
    if re.fullmatch(_as_pattern(words), message, re.S):
        return True
    if len(message) < WORDS_KEPT:
        return False
    # It was cut where it is kept, in one of these: the words before that are all there, and so is the start of that one.
    cut_before_its_words = False
    for at, word in enumerate(words):
        start = ".*" if word is None else "(?:" + "|".join(re.escape(word[:size]) for size in range(len(word), 0, -1)) + ")"
        if re.fullmatch(_as_pattern(words[:at]) + start, message, re.S):
            if any(one and one.strip() for one in words[:at + 1]):
                return True
            cut_before_its_words = True
    return None if cut_before_its_words else False


def _as_pattern(words: list[str | None]) -> str:
    return "".join(".*?" if word is None else re.escape(word) for word in words)


def refuses_at(source: str, qualname: str, error_type: str, *, line: int, message: str | None) -> int | None:
    """The line where ``qualname`` itself builds the error it was heard to make, wherever that is now; None where it does
    not. It is the statement whose own words are the error's. One whose words are all filled in as it runs is it only
    where it is at the line the error was heard from. The nearest to that line is taken where there are more than one.
    With no ``message`` it is any that builds that kind of error, whatever it says."""
    function, kind = _function_of(source, qualname), _kind(error_type)
    if function is None:
        return None
    inner = {id(node) for top in ast.walk(function) if top is not function and isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
             for node in ast.walk(top)}
    found: list[tuple[int, int]] = []
    for statement in ast.walk(function):
        if not isinstance(statement, ast.stmt) or hasattr(statement, "body") or id(statement) in inner:
            continue
        built = _what_it_builds(statement, kind)
        if built is None:
            continue
        here = statement.lineno <= line <= (statement.end_lineno or statement.lineno)
        says = True if message is None else _says(built, message)
        if says or (says is None and here):
            found.append((0 if here else abs(statement.lineno - line), line if here else statement.lineno))
    return min(found)[1] if found else None


def still_made_at(before: str, line: int, after: str, qualname: str) -> int | None:
    """The line where ``qualname`` in ``after`` still has the statement at ``line`` of ``before``, word for word; None
    where a change took it away or reworded it."""
    function = _function_of(after, qualname)
    try:
        statement = statement_at(ast.parse(before), line)
    except SyntaxError:
        return None
    if function is None or statement is None:
        return None
    same = [node.lineno for node in ast.walk(function) if isinstance(node, type(statement)) and ast.dump(node) == ast.dump(statement)]
    return min(same) if same else None


# ── what is worth looking up ────────────────────────────────────────────────


def imports_of(body: list[ast.stmt], within: str) -> dict[str, tuple[str, str]]:
    """Each name an import in ``body`` sets, as the module it is from and its name there, "" for the module itself.
    ``within`` is the module they are in."""
    out: dict[str, tuple[str, str]] = {}
    package = within.split(".")[:-1]
    for top in body:
        for node in ast.walk(top):
            if isinstance(node, ast.Import):
                for one in node.names:
                    out[one.asname or one.name.split(".")[0]] = (one.name if one.asname else one.name.split(".")[0], "")
            elif isinstance(node, ast.ImportFrom):
                above = package[:len(package) - node.level + 1] if node.level else []
                source = ".".join([*above, *([node.module] if node.module else [])])
                for one in node.names:
                    out[one.asname or one.name] = (source, one.name)
    return out


def what_to_look_up(call: Any, source: str) -> list[str]:
    """What to look up of a fault before a change to it is searched for: what is not hers at the line that failed, with
    the kind of error, and the name an outside program gave its error. These are names in her code and kinds of error.
    The error's own words are not used: they are searched for on the web, and can hold somebody's own."""
    kind = _kind(call.error_type)
    named = [str(value) for _name, value in getattr(call, "codes", ()) if re.fullmatch(r"[A-Z][A-Z0-9_]+", str(value))]
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return list(dict.fromkeys(named))
    module = str(call.module or "")
    imports = imports_of(tree.body, module)
    hers = module.partition(".")[0]
    asked: list[str] = []
    statement = statement_at(tree, int(call.line or 0))
    for node in ast.walk(statement) if statement is not None else ():
        if not isinstance(node, ast.Call):
            continue
        parts = ast.unparse(node.func).split(".")
        came, inside = imports.get(parts[0], ("", ""))
        if came and came.partition(".")[0] != hers and all(part.isidentifier() for part in parts):
            asked.append(f"{'.'.join([came, *([inside] if inside else []), *parts[1:]])} {kind}")
    return list(dict.fromkeys([*asked, *named]))
