"""What she has made, read as it is kept: the programs her making engine made, and of one of them how its checks stood
when it was last tried, its design, its tests, or its code.

LIVE 28 November 2026, a run tracker she had made that morning on her mind, her model twice wrote a call to a tool she has
not got, read_file, on its index.html; nothing ran it, and she told Bryan "I can't read your project files ... Paste the
relevant code." Each program is kept in a folder of its own with a record of everything it was made of
(core/making/maker.py, kept), and this reads that record.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from core.language.stated_window import describe_window
from core.runtime.argument_types import HowFarBack
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

__all__ = ["WhatSheMadeInput", "WhatSheMadeSkill", "made_by_her", "read_of"]

#: What of a program can be read.
PARTS = ("how it stands", "design", "tests", "code")


class WhatSheMadeInput(BaseModel):
    name: str = Field("", description="The program's name, or words from what it was asked as; empty for the list of what she has made.")
    part: Literal["", "how it stands", "design", "tests", "code"] = Field(
        "", description="What of it to read: how its checks stood when it was last tried (the first read), its design, its tests, or its code.")
    since_seconds: Annotated[float | None, HowFarBack()] = Field(
        None, gt=0, description="How far back the list goes, in seconds, by when each was begun; empty for all of them.")


def _begun(folder: Path) -> float:
    """When a program was begun: when its folder was made, or where the disk does not keep that, when its record was last kept."""
    made = folder.stat()
    return float(getattr(made, "st_birthtime", 0.0) or (folder / "program.json").stat().st_mtime)


def _roots() -> list[Path]:
    from core.skills.changing_a_program import where_builds_are

    return where_builds_are()


def made_by_her(roots: list[Path] | None = None) -> list[tuple[Path, dict[str, Any]]]:
    """Every program she made and keeps, the newest first, with its record."""
    found = []
    for root in roots if roots is not None else _roots():
        for kept in root.glob("*/program.json") if root.is_dir() else ():
            try:
                record = json.loads(kept.read_text(encoding="utf-8"))
            # not a failure: a folder another maker keeps is not a program of hers to read here.
            except (OSError, ValueError):
                continue
            if isinstance(record, dict) and isinstance(record.get("design"), dict):
                found.append((kept.parent, record))
    return sorted(found, key=lambda one: -(one[0] / "program.json").stat().st_mtime)


def _words(text: str) -> set[str]:
    return {w for w in "".join(c.lower() if c.isalnum() else " " for c in str(text)).split() if len(w) > 2}


def _the_one(name: str, made: list[tuple[Path, dict[str, Any]]]) -> tuple[Path, dict[str, Any]] | None:
    """The program a name means: by its folder or its title, then by the most of its words in its title, folder and what
    it was asked as; None where no word of it is in any."""
    said = name.strip().lower()
    for folder, record in made:
        if said in {folder.name.lower(), str(record.get("title") or "").lower()}:
            return folder, record
    wanted = _words(name)
    scored = [(len(wanted & _words(f"{record.get('title')} {folder.name} {record.get('asked')}")), -at, folder, record)
              for at, (folder, record) in enumerate(made)]
    best = max(scored, default=None, key=lambda one: (one[0], one[1]))
    return (best[2], best[3]) if best is not None and best[0] > 0 else None


def _how_it_stands(record: dict[str, Any]) -> list[str]:
    tried = [row for row in record.get("tried") or [] if isinstance(row, dict)]
    failing = [row for row in tried if not row.get("ok")]
    rows = [f"{len(tried) - len(failing)} of {len(tried)} of its checks held when it was last tried."]
    rows += [f"fails: {row.get('name')}: {' '.join(str(row.get('why') or '').split())[:600]}" for row in failing]
    rows += [f"built: {rule}" for rule in record.get("built") or []]
    return rows


def read_of(folder: Path, record: dict[str, Any], part: str) -> list[str]:
    """What of a program is read for ``part``, as rows."""
    design = record.get("design") or {}
    if part == "design":
        return [f"{design.get('name')} ({design.get('kind')}): {design.get('about')}",
                *(f"rule: {rule.get('says')}" + (f' (from "{rule.get("of")}")' if rule.get("of") else "") for rule in design.get("rules") or []),
                *(f"control: {c.get('input')}: {c.get('does')}" for c in design.get("controls") or []),
                f"state: {json.dumps(design.get('state'), ensure_ascii=False)[:2000]}"]
    parts = record.get("parts") or {}
    if part == "tests":
        return str(parts.get("tests") or "").splitlines()
    if part == "code":
        functions = parts.get("functions") or {}
        text = str(parts.get("text") or "") or "({\n" + ",\n\n".join(str(body) for body in functions.values()) + "\n})"
        return text.splitlines()
    return _how_it_stands(record)


class WhatSheMadeSkill(BaseSkill):
    result_schema = THE_SHARED_RESULT
    name = "what_she_made"
    description = ("Read the programs she has made: the list of them, or of one, how its checks stood when it was last tried, "
                   "its design, its tests, or its code.")
    input_model = WhatSheMadeInput
    effect_scope = "read_only"
    timeout_seconds = 20.0

    async def execute(self, params: Any, context: dict[str, Any] | None = None) -> dict[str, Any]:
        from core.skills.her_draft import _params, _what_fits

        asked = _params(WhatSheMadeInput, params)
        made = await asyncio.to_thread(made_by_her)
        if not asked.name.strip():
            if asked.since_seconds:
                since = time.time() - asked.since_seconds
                made = [one for one in made if _begun(one[0]) >= since]
            rows = [f"{record.get('title')}: {folder.name} ({(record.get('design') or {}).get('kind')}), "
                    f"{sum(1 for r in record.get('tried') or [] if r.get('ok'))} of {len(record.get('tried') or [])} checks held; "
                    f"asked as: {' '.join(str(record.get('asked') or '').split())[:160]}" for folder, record in made]
            summary = f"she has made {len(made)} programs" + (
                f" in {describe_window(asked.since_seconds)}" if asked.since_seconds else "")
            shown = _what_fits(rows, {"ok": True, "programs": len(made), "summary": summary})
            return {"ok": True, "programs": len(made), "text": "\n".join(shown), "summary": summary}
        one = _the_one(asked.name, made)
        if one is None:
            names = ", ".join(str(record.get("title")) for _folder, record in made[:20])
            return {"ok": True, "found": False, "summary": f"nothing she made is called {asked.name!r}; she has made: {names}"}
        folder, record = one
        part = asked.part or PARTS[0]
        rows = await asyncio.to_thread(read_of, folder, record, part)
        summary = f"{part} of {record.get('title')}, kept at {folder}"
        shown = _what_fits(rows, {"ok": True, "program": record.get("title"), "part": part, "summary": summary})
        return {"ok": True, "program": record.get("title"), "part": part, "where": str(folder), "text": "\n".join(shown),
                "summary": summary + (f"; the first {len(shown)} of {len(rows)} lines" if len(shown) < len(rows) else "")}
