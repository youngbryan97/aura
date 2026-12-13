"""Which line of her code said something, read from the code and nothing else.

When an act of hers comes to nothing it says why, and so does a goal of hers that stops. A line of her code wrote those
words, with some of them filled in as it ran. That line is where to begin finding out why. Until 30 November 2026 her
model was left to guess where that was. Of the last 49 of her acts that came to nothing, 45 were said by one line: for
going on with what people ask, 18 of 20 by the same one.

A line says it where what is written there, in its order, is in what was said. Where several do, it is the one with the
most written there. Where two have as much, it is neither.
"""
from __future__ import annotations

import ast
import re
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


def _parts(node: ast.AST) -> list[str | None]:
    """The words written in ``node``, in order, with None for what is filled in as it runs."""
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else [None]
    if isinstance(node, ast.JoinedStr):
        return [part for value in node.values for part in _parts(value)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_parts(node.left), *_parts(node.right)]
    return [None]


def _said_in(tree: ast.Module) -> Iterator[tuple[ast.expr, str]]:
    """Each whole thing that could be said in a module, with the function it is in. What explains the code is not said."""

    def inside(node: ast.AST, within: tuple[str, ...], whole: bool) -> Iterator[tuple[ast.expr, str]]:
        for field, value in ast.iter_fields(node):
            for one in value if isinstance(value, list) else [value]:
                if not isinstance(one, ast.AST):
                    continue
                explains = (field == "body" and one is value[0] and isinstance(one, ast.Expr) and isinstance(one.value, ast.Constant)
                            if isinstance(value, list) and isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else False)
                if explains:
                    continue
                here = (*within, one.name) if isinstance(one, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else within
                can = isinstance(one, (ast.JoinedStr, ast.Constant)) or isinstance(one, ast.BinOp) and isinstance(one.op, ast.Add)
                if can and whole:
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
        for node, qualname in _said_in(tree):
            parts = _parts(node)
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
