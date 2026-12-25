"""Observe one explicitly named measurement table through a browser page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.runtime.page_gateway import page_script

READ_TABLE = page_script(r"""({caption, maxRows, maxColumns}) => {
    const norm = text => text.trim().replace(/\s+/g, ' ');
    const tables = document.querySelectorAll('table');
    if (tables.length > 32) return null;
    const selected = Array.from(tables).filter(t => t.caption && norm(t.caption.innerText) === caption);
    const visible = e => e.checkVisibility({opacityProperty: true, visibilityProperty: true,
        contentVisibilityAuto: true}) && !e.closest('[hidden],[inert],[aria-hidden="true"]');
    if (!selected.length) {
        // The table may be inserted after the current render. An updating
        // region gives reason to read again, never reason to invent a table.
        const busy = document.querySelectorAll('[aria-busy="true"]');
        return Array.from(busy).some(e => visible(e) || e === document.body || e === document.documentElement)
            ? {busy: true} : null;
    }
    if (selected.length !== 1) return null;
    const table = selected[0];
    if (visible(table) && (table.closest('[aria-busy="true"]') ||
            Array.from(table.querySelectorAll('[aria-busy="true"]')).some(visible)))
        return {busy: true};
    const header = table.tHead;
    if (!header || header.rows.length !== 1 || table.rows.length > maxRows + 1 || !visible(table)) return null;
    const dataRows = Array.from(table.tBodies).flatMap(section => Array.from(section.rows));
    if (dataRows.length < 4 || dataRows.length + 1 !== table.rows.length) return null;
    const size = header.rows[0].cells.length;
    if (size < 2 || size > maxColumns) return null;
    const generated = element => ['::before', '::after'].some(pseudo => {
        const content = getComputedStyle(element, pseudo).content;
        return content && !['none', 'normal', '""', "''"].includes(content);
    });
    const supportedText = element => {
        const style = getComputedStyle(element);
        return visible(element) && !generated(element)
            && style.clip === 'auto' && style.clipPath === 'none' && style.textTransform === 'none'
            && style.filter === 'none' && style.maskImage === 'none';
    };
    const read = (cell, tag) => {
        if (cell.tagName !== tag || !supportedText(cell) || (tag !== 'CAPTION' && (cell.colSpan !== 1 || cell.rowSpan !== 1))
            || cell.hasAttribute('role') || cell.querySelector('table,input,button,select,textarea,canvas,svg,img')) return null;
        if (Array.from(cell.querySelectorAll('*')).some(child => !supportedText(child))) return null;
        const spoken = norm(cell.innerText);
        if (!spoken || spoken.length > 96 || norm(cell.textContent) !== spoken) return null;
        const range = document.createRange();
        range.selectNodeContents(cell);
        const boxes = Array.from(range.getClientRects()).filter(rect => rect.width > 0 && rect.height > 0);
        if (!boxes.length || boxes.some(rect =>
            rect.left < 0 || rect.top < 0 || rect.right > innerWidth || rect.bottom > innerHeight
            || !cell.contains(document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2))))
            return null;
        return spoken;
    };
    if (read(table.caption, 'CAPTION') !== caption) return null;
    const columns = Array.from(header.rows[0].cells, cell => read(cell, 'TH'));
    const rows = dataRows.map(row => Array.from(row.cells, cell => read(cell, 'TD')));
    if (columns.some(cell => cell === null)
        || rows.some(row => row.length !== size || row.some(cell => cell === null))) return null;
    return {columns, rows};
}""")


class TableGoal(BaseModel):
    """An owner-selected caption. A matching string alone cannot satisfy this goal."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    kind: Literal["visible_table"] = "visible_table"
    caption: str = Field(min_length=1, max_length=96)


@dataclass(frozen=True, slots=True)
class ObservedBrowserTable:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def cells(self) -> dict[str, Any]:
        return {"columns": list(self.columns), "rows": [list(row) for row in self.rows]}


def observed_browser_table(
    raw: Any, *, max_rows: int, max_columns: int,
) -> ObservedBrowserTable | None:
    """Validate the shape of a complete reading before passing its cells onward."""
    if not isinstance(raw, dict) or raw.keys() != {"columns", "rows"}:
        return None
    columns, rows = raw["columns"], raw["rows"]
    if (not isinstance(columns, list) or not 2 <= len(columns) <= max_columns
            or not isinstance(rows, list) or not 4 <= len(rows) <= max_rows
            or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)
            or any(type(cell) is not str or not 0 < len(cell) <= 96 for row in (columns, *rows) for cell in row)):
        return None
    return ObservedBrowserTable(tuple(columns), tuple(map(tuple, rows)))
