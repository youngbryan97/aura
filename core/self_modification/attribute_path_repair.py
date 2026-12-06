"""Repair a missing attribute using the imported module's own projection.

An export such as `ROOT = settings.paths.root` declares how a particular
object exposes `root`. An access to `root` on an import of that same object
can try the declared path. Resolve bindings and paths from source without
importing or running the module under repair. If the export has conflicting
projections, defer to other repair methods.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from core.self_modification.fix_templates import _offsets, _replace, _span


def _imported_binding(
    name: str, module: ast.Module, function: ast.FunctionDef | ast.AsyncFunctionDef, before: int,
) -> tuple[str, str] | None:
    """Resolve an unambiguous direct import at the failing access."""
    local = [node for node in ast.walk(function) if _binds(node, name)]
    top = [node for node in _module_bindings(module) if _binds(node, name)]
    if any(isinstance(node, ast.Global) and name in node.names for node in ast.walk(module)):
        return None
    candidates, body = (local, function.body) if local else (top, module.body)
    if len(candidates) != 1:
        return None
    statement = candidates[0]
    if not isinstance(statement, ast.ImportFrom) or statement.level or not statement.module:
        return None
    if statement not in body or (local and statement.lineno >= before):
        return None
    return statement.module, next(alias.name for alias in statement.names if (alias.asname or alias.name) == name)


def _module_bindings(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                                  ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            yield from _module_bindings(child)


def _binds(node: ast.AST, name: str) -> bool:
    if isinstance(node, ast.ImportFrom):
        return any((alias.asname or alias.name) in (name, "*") for alias in node.names)
    if isinstance(node, ast.Import):
        return any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names)
    if isinstance(node, ast.Name):
        return node.id == name and isinstance(node.ctx, (ast.Store, ast.Del))
    if isinstance(node, ast.arg):
        return node.arg == name
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.MatchAs,
                         ast.MatchStar)):
        return node.name == name
    return isinstance(node, ast.MatchMapping) and node.rest == name


def _projection(node: ast.AST, root: str) -> tuple[str, ...]:
    members: list[str] = []
    while isinstance(node, ast.Attribute):
        members.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id != root:
        return ()
    return tuple(reversed(members))


def _declared_path(repo: Path, module: str, root: str, member: str) -> tuple[str, ...] | None:
    path = repo.joinpath(*module.split("."))
    source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, SyntaxError):
        return None

    bindings = [node for node in _module_bindings(tree) if _binds(node, root)]
    if len(bindings) != 1 or any(isinstance(node, ast.Global) and root in node.names for node in ast.walk(tree)):
        return None
    binding = bindings[0]
    if not any(
        isinstance(statement, ast.Assign) and binding in statement.targets
        or isinstance(statement, ast.AnnAssign) and binding is statement.target and statement.value is not None
        for statement in tree.body
    ):
        return None
    # Projections seen before the exported object is created could refer to
    # an earlier binding. Require direct aliases after its initializer.
    projections = {
        projection
        for statement in tree.body
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.lineno > binding.lineno
        if (projection := _projection(statement.value, root)) and projection[-1] == member
    }
    if len(projections) != 1:
        return None
    path = next(iter(projections))
    return path if len(path) > 1 else None


def attribute_path_changes(source: str, repo: Path, line: int) -> Iterator[str]:
    """Yield explicit projections for simple attribute reads at the fault."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    functions = [node for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.lineno <= line <= node.end_lineno]
    if not functions:
        return
    function = max(functions, key=lambda node: (node.lineno, node.col_offset))
    offsets = _offsets(source)
    for node in ast.walk(function):
        if (not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load)
                or not isinstance(node.value, ast.Name) or node.lineno > line or node.end_lineno < line):
            continue
        binding = _imported_binding(node.value.id, tree, function, node.lineno)
        if binding is None:
            continue
        path = _declared_path(repo, *binding, node.attr)
        if path is not None:
            start, end = _span(source, offsets, node)
            yield _replace(source, start, end, ".".join((node.value.id, *path)))
