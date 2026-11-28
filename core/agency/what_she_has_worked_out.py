"""What she has worked out toward a goal of hers, kept by code from her calls and handed whole to every pass of it.

A pass at a goal reads her earlier calls only as far as one window holds (core/agency/her_goal_at_work.turns_from, the
room a sitting is read whole in). Measured 28 November 2026 on her kept goals: "Find something productive" had 2,294
calls, of which a pass saw the last 12, and 395 of its reads were of a file and line she had read before, 69 of its
searches made before; "Running a self-integrity scan" had 1,054 calls, 8 in view, and 263 reads made again. Aura, that
day: "whether I can hold a multi-file architecture in working memory across twenty turns without dropping threads or
re-deriving things I settled an hour ago".

Nothing here is her model's. Which files she has read and which of their lines, how each is laid out (read from its
syntax tree as it stands in her workspace), what she searched for and what it found, what she changed and whether the
change held, how her last check went, and what she said at the end of each pass.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["WorkedOut", "as_text", "worked_out"]

_NUMBERED = re.compile(r"^(\d+): ", re.MULTILINE)


@dataclass
class _File:
    path: str
    lines: int = 0
    read: list[tuple[int, int]] = field(default_factory=list)
    reads: int = 0
    changed: int = 0
    last: int = 0


@dataclass
class WorkedOut:
    """What her calls toward a goal came to, each part in the order she last touched it."""

    files: list[_File] = field(default_factory=list)
    searched: list[dict[str, Any]] = field(default_factory=list)
    changed: list[dict[str, Any]] = field(default_factory=list)
    checked: str = ""
    concluded: list[str] = field(default_factory=list)


def _came_back(step: dict[str, Any]) -> dict[str, Any]:
    try:
        got = json.loads(str(step.get("result") or ""))
    # not a failure: a result kept as words, not as the skill's own record, says nothing this reads.
    except ValueError:
        return {}
    return got if isinstance(got, dict) else {}


def worked_out(steps: list[dict[str, Any]], said: list[dict[str, Any]] | None = None) -> WorkedOut:
    """What her calls came to, from her goal's record of them; a call that was refused or failed found nothing."""
    files: dict[str, _File] = {}
    searched: dict[tuple[str, str], dict[str, Any]] = {}
    changed: list[dict[str, Any]] = []
    checked = ""
    for at, step in enumerate(steps):
        tool, args, got = str(step.get("tool") or ""), dict(step.get("args") or {}), _came_back(step)
        path = str(args.get("path") or "").strip()
        if tool == "read_source" and got.get("ok") and path and not got.get("folder") and got.get("exists", True):
            held = files.setdefault(path, _File(path))
            held.lines, held.reads, held.last = int(got.get("lines") or held.lines), held.reads + 1, at
            numbers = [int(n) for n in _NUMBERED.findall(str(got.get("text") or ""))]
            if numbers:
                held.read.append((min(numbers), max(numbers)))
        elif tool == "find_in_source" and got.get("ok"):
            key = (str(args.get("pattern") or ""), str(args.get("where") or "."))
            row = searched.pop(key, {"pattern": key[0], "where": key[1], "times": 0})
            searched[key] = {**row, "matches": int(got.get("matches") or 0), "times": row["times"] + 1}
        elif tool == "edit_draft" and path:
            held = files.setdefault(path, _File(path))
            held.changed, held.last = held.changed + 1, at
            changed.append({"path": path, "ok": bool(got.get("ok")), "why": str(got.get("error") or "")[:200]})
        elif tool == "check_draft" and got:
            checked = " ".join(str(got.get("summary") or got.get("error") or "").split())[:400]
    words = [" ".join(str(entry.get("words") or "").split()) for entry in said or ()]
    return WorkedOut(sorted(files.values(), key=lambda held: -held.last), list(reversed(searched.values())),
                     changed, checked, [w for w in words if w])


def _spans(read: list[tuple[int, int]]) -> str:
    merged: list[list[int]] = []
    for first, last in sorted(read):
        if merged and first <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], last)
        else:
            merged.append([first, last])
    return ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in merged)


def _outline(source: str, seen: list[tuple[int, int]]) -> str:
    """How the part of a Python file she has seen is laid out: the classes and functions whose lines she read, each
    where it begins and ends, and of a class the methods among them."""
    try:
        tree = ast.parse(source)
    # not a failure: a file that does not parse as Python has no outline to give.
    except (SyntaxError, ValueError):
        return ""

    def met(node: ast.AST) -> bool:
        first, last = node.lineno, node.end_lineno or node.lineno
        return any(first <= b and a <= last for a, b in seen)

    parts = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and met(node):
            inner = [f"{n.name} {n.lineno}" for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and met(n)]
            parts.append(f"class {node.name} {node.lineno}-{node.end_lineno}" + (f": {', '.join(inner)}" if inner else ""))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and met(node):
            parts.append(f"def {node.name} {node.lineno}-{node.end_lineno}")
    return "; ".join(parts)


def as_text(worked: WorkedOut, room: int, workspace: Path | None = None) -> str:
    """What she has worked out, as many rows of it as ``room`` characters hold: the files she touched last first, and
    of what she said, her latest; with how many more there are where they do not all fit."""
    sections: list[tuple[str, list[str]]] = []
    rows = []
    for held in worked.files:
        where = workspace / held.path if workspace is not None else None
        outline = _outline(where.read_text(encoding="utf-8", errors="replace"), held.read) if (
            where is not None and held.path.endswith(".py") and where.is_file() and held.read) else ""
        rows.append(f"- {held.path}, {held.lines} lines" + (f": read {_spans(held.read)}" if held.read else "")
                    + (f" ({held.reads} reads)" if held.reads > 1 else "") + (f"; changed {held.changed} times" if held.changed else "")
                    + (f". {outline}" if outline else ""))
    sections.append(("Files she has read or changed, the latest first:", rows))
    sections.append(("What she searched her source for, the latest first:",
                     [f"- {row['pattern']!r} in {row['where']}: {row['matches']} lines" + (f" ({row['times']} times)" if row["times"] > 1 else "")
                      for row in worked.searched]))
    sections.append(("Her changes, in order:", [f"- {row['path']}: " + ("made" if row["ok"] else f"not made: {row['why']}")
                                                 for row in worked.changed]))
    sections.append(("Her last check:", [f"- {worked.checked}"] if worked.checked else []))
    sections.append(("What she said at the end of a pass, the latest first:", [f"- {words}" for words in reversed(worked.concluded)]))
    out, used = [], 0
    for heading, lines in sections:
        if not lines:
            continue
        shown = []
        for line in lines:
            if used + len(line) + 1 > room and shown:
                break
            if used + len(heading) + len(line) + 2 > room:
                break
            shown.append(line)
            used += len(line) + 1
        if shown:
            used += len(heading) + 1
            out += [heading, *shown] + ([f"- and {len(lines) - len(shown)} more"] if len(shown) < len(lines) else [])
    return "\n".join(out)
