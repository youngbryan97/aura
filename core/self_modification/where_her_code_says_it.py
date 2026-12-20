"""Which line of her code said something, read from the code and nothing else.

When an act of hers comes to nothing it says why, and so does a goal of hers that stops. A line of her code wrote those
words, with some of them filled in as it ran. That line is where to begin finding out why. Until 30 November 2026 her
model was left to guess where that was. Of the last 49 of her acts that came to nothing, 45 were said by one line: for
going on with what people ask, 18 of 20 by the same one.

A line says it where what is written there, in its order, is in what was said. Where several do, it is the one with the
most written there. Where two have as much, it is neither.

Words her code compares something with are read there, and said somewhere else. Words kept under a name are said where the
name is used, and those written to be filled in (``"{gate} refused it".format(gate=…)``) are said where they are filled
in. Until 20 December 2026 a line that only asked whether a goal had stopped on "its test did not raise what she raised"
counted as a second one that said it. So neither did, and the objectives she formed to mend that had nowhere to begin.
"""
from __future__ import annotations

import ast
import re
import string
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

__all__ = ["Said", "words_to_look_for", "who_said"]

#: How many words have to be written there. Two or one are said all through her code.
AT_LEAST = 3


@dataclass(frozen=True)
class Said:
    """A line of her code that said something: its file, the function it is in, the line, and how much was written there."""

    file: str
    qualname: str
    line: int
    written: int


def words_to_look_for(said: str) -> list[str]:
    """Each run of as many words of ``said`` as have to be written in a line that said it. A file that has none of them
    did not say it."""
    words = said.split()
    return list(dict.fromkeys(" ".join(words[at:at + AT_LEAST]) for at in range(len(words) - AT_LEAST + 1)))


#: What asks something of a text, where its words are what is looked for in it.
_LOOKS_FOR = frozenset({"startswith", "endswith", "removeprefix", "removesuffix", "find", "rfind", "index", "rindex", "count",
                        "partition", "rpartition", "split", "rsplit"})


def _is_written(node: ast.AST) -> bool:
    return (isinstance(node, (ast.JoinedStr, ast.Constant)) or isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add))


def _filled_in(node: ast.AST) -> ast.AST | None:
    """What is filled in by ``node``, where it is a call of ``format`` on something written or on a name."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        return node.func.value
    return None


def _kept_under_a_name(tree: ast.Module) -> dict[str, ast.expr]:
    """What a module writes once under a name of its own, by the name."""
    kept: dict[str, list[ast.expr]] = {}
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        for target in targets:
            if isinstance(target, ast.Name) and node.value is not None:
                kept.setdefault(target.id, []).append(node.value)
    return {name: values[0] for name, values in kept.items() if len(values) == 1 and _is_written(values[0])}


def _parts(node: ast.AST, kept: Mapping[str, ast.expr]) -> list[str | None]:
    """The words written in ``node``, in order, with None for what is filled in as it runs."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else [None]
    if isinstance(node, ast.JoinedStr):
        return [part for value in node.values for part in _parts(value, kept)]
    if isinstance(node, ast.FormattedValue) and node.conversion == -1 and node.format_spec is None:
        return _parts(node.value, kept) if isinstance(node.value, ast.Name) else [None]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_parts(node.left, kept), *_parts(node.right, kept)]
    if isinstance(node, ast.Name) and node.id in kept:
        return _parts(kept[node.id], {name: value for name, value in kept.items() if name != node.id})
    template = _filled_in(node)
    if template is not None:
        out: list[str | None] = []
        for part in _parts(template, kept):
            try:
                fields = list(string.Formatter().parse(part)) if part is not None else [("", "", "", None)]
            except ValueError:  # a brace with no partner: it could not have been filled in
                return [None]
            for written, field, _how, _as in fields:
                out += [written] if field is None else [written, None]
        return out
    return [None]


def _only_read(tree: ast.Module) -> set[int]:
    """What is written in a module to be compared with something or looked for in it, each by its identity."""
    read: set[int] = set()

    def mark(node: ast.AST) -> None:
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            for one in node.elts:
                mark(one)
        elif _is_written(node) or isinstance(node, ast.Name) or _filled_in(node) is not None:
            read.add(id(node))

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                mark(side)
        elif isinstance(node, ast.MatchValue):
            mark(node.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _LOOKS_FOR:
            for one in node.args:
                mark(one)
    return read


def _said_in(tree: ast.Module, kept: Mapping[str, ast.expr]) -> Iterator[tuple[ast.expr, str]]:
    """Each whole thing that could be said in a module, with the function it is in. What explains the code is not said."""
    read = _only_read(tree)
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    elsewhere = {id(value) for name, value in kept.items() if name in used}
    elsewhere |= {id(template) for node in ast.walk(tree) if (template := _filled_in(node)) is not None}

    def inside(node: ast.AST, within: tuple[str, ...], whole: bool) -> Iterator[tuple[ast.expr, str]]:
        for field, value in ast.iter_fields(node):
            for one in value if isinstance(value, list) else [value]:
                if not isinstance(one, ast.AST) or id(one) in read or id(one) in elsewhere:
                    continue
                explains = (field == "body" and one is value[0] and isinstance(one, ast.Expr) and isinstance(one.value, ast.Constant)
                            if isinstance(value, list) and isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else False)
                if explains:
                    continue
                here = (*within, one.name) if isinstance(one, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else within
                named = isinstance(one, ast.Name) and one.id in kept and isinstance(one.ctx, ast.Load)
                can = _is_written(one) or _filled_in(one) is not None or named
                # A name filled in is read with the line it is filled into.
                if can and whole and not (named and isinstance(node, ast.FormattedValue)):
                    yield one, ".".join(within)
                # What is filled in can hold something said whole; what is joined to make one thing cannot.
                yield from inside(one, here, not can or isinstance(node, ast.FormattedValue) or isinstance(one, ast.FormattedValue))

    yield from inside(tree, (), True)


def _could_have_said(parts: list[str | None], said: str) -> bool:
    """Whether what is written in ``parts`` is in ``said``, in its order, with anything or nothing where it is filled in.
    ``said`` has one space between its words.

    Each run of what is written is looked for once, from where the one before it ended: the first place it is found leaves
    the most room for what follows. It was a pattern with a gap for each thing filled in, and one that nearly fits a long
    reason tries every way to share that reason out among its gaps. LIVE 13 December 2026 that held everything else she
    does for five seconds at a time, since Python lets nothing else run while it looks for a pattern."""
    runs = [""]
    for part in parts:
        if part is None:
            runs.append("")
        else:
            runs[-1] += re.sub(r"\s+", " ", part)
    # A space at an end of what is written may have gone as it was kept.
    runs[0] = runs[0].removeprefix(" ")
    runs[-1] = runs[-1].removesuffix(" ")
    at = 0
    for run in runs:
        found = said.find(run, at)
        if found < 0:
            return False
        at = found + len(run)
    return True


def who_said(said: str, sources: Mapping[str, str]) -> Said | None:
    """The line of ``sources``, by their files, that said it; None where none did, or it cannot be told which."""
    said = " ".join(said.split())
    found: list[Said] = []
    for file, source in sources.items():
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        kept = _kept_under_a_name(tree)
        for node, qualname in _said_in(tree, kept):
            parts = _parts(node, kept)
            written = " ".join(" ".join(part.split()) for part in parts if part)
            if len(written.split()) < AT_LEAST:
                continue
            if _could_have_said(parts, said):
                found.append(Said(file, qualname, node.lineno, len(written)))
    if not found:
        return None
    most = max(one.written for one in found)
    best = {(one.file, one.qualname, one.line): one for one in found if one.written == most}
    return next(iter(best.values())) if len(best) == 1 else None
