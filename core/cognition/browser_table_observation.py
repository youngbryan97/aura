"""Observe one displayed measurement table by its caption or a unique outcome column."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.runtime.page_gateway import page_script

READ_TABLE = page_script(r"""({caption, column, maxRows, maxColumns}) => {
    const norm = text => text.trim().replace(/\s+/g, ' ');
    const tables = document.querySelectorAll('table');
    if (tables.length > 32) return null;
    const byId = new Map();
    if (Array.from(tables).some(t => t.hasAttribute('aria-labelledby'))) {
        const named = document.querySelectorAll('[id]');
        if (named.length > 2048) return null;
        for (const node of named) byId.set(node.id, byId.has(node.id) ? null : node);
    }
    const tableNames = table => {
        const names = table.caption ? [[table.caption]] : [];
        const refs = (table.getAttribute('aria-labelledby') || '').trim().split(/\s+/);
        const labels = refs.map(ref => byId.get(ref));
        if (refs[0] && refs.length <= 8 && new Set(refs).size === refs.length
                && labels.every(node => node instanceof HTMLElement && !node.contains(table) && !node.closest('table'))) {
            names.push(labels);
        }
        if (column) return names;
        return names.filter(nodes => norm(nodes.map(node => node.innerText).join(' ')) === caption);
    };
    const visible = e => e.checkVisibility({opacityProperty: true, visibilityProperty: true,
        contentVisibilityAuto: true}) && !e.closest('[hidden],[inert],[aria-hidden="true"]');
    // Select on the displayed header before inspecting values. A second
    // candidate with malformed data must not force the choice of the first.
    const hasColumn = table => visible(table) && table.rows.length &&
        Array.from(table.rows[0].cells).some(cell => cell.tagName === 'TH'
            && norm(cell.innerText).toLowerCase() === column);
    const selected = Array.from(tables, table => ({table, names: tableNames(table)}))
        .filter(({table, names}) => column ? hasColumn(table) : names.length);
    if (column && selected.length > 1) return {ambiguous: true};
    if (column && Array.from(document.querySelectorAll('[aria-busy="true"]')).some(visible))
        return {busy: true};
    if (!selected.length) {
        // The table may be inserted after the current render. An updating
        // region gives reason to read again, never reason to invent a table.
        const busy = document.querySelectorAll('[aria-busy="true"]');
        return Array.from(busy).some(e => visible(e) || e === document.body || e === document.documentElement)
            ? {busy: true} : null;
    }
    if (selected.length !== 1) return null;
    const {table, names} = selected[0];
    const updating = element => element.closest('[aria-busy="true"]') ||
        Array.from(element.querySelectorAll('[aria-busy="true"]')).some(visible);
    if (visible(table) && (updating(table) || names.some(nodes => nodes.some(node => visible(node) && updating(node)))))
        return {busy: true};
    const head = table.tHead;
    if ((head && head.rows.length !== 1) || table.rows.length > maxRows + 1 || !visible(table)) return null;
    const bodyRows = Array.from(table.tBodies).flatMap(section => Array.from(section.rows));
    const header = head ? head.rows[0] : bodyRows[0];
    const dataRows = head ? bodyRows : bodyRows.slice(1);
    if (!header || header !== table.rows[0] || dataRows.length < 4
            || dataRows.length + 1 !== table.rows.length) return null;
    const headers = Array.from(header.cells);
    const size = headers.length;
    if (size < 2 || size > maxColumns) return null;
    // A first row outside the header group needs explicit column scope.
    if (headers.some(cell => cell.scope !== 'col' && (!head || cell.hasAttribute('scope')))) return null;
    const agrees = (element, attribute, expected) => {
        const declared = element.getAttribute(attribute);
        return declared === null || (/^\+?\d+$/.test(declared.trim()) && Number(declared) === expected);
    };
    // A rendered window onto a larger table is insufficient for this observation.
    if (!agrees(table, 'aria-rowcount', table.rows.length) || !agrees(table, 'aria-colcount', size)
            || Array.from(table.rows).some((row, index) =>
                !agrees(row, 'aria-rowindex', index + 1) || !agrees(row, 'aria-colindex', 1)
                || Array.from(row.cells).some((cell, column) =>
                    !agrees(cell, 'aria-rowindex', index + 1) || !agrees(cell, 'aria-colindex', column + 1)
                    || !agrees(cell, 'aria-rowspan', 1) || !agrees(cell, 'aria-colspan', 1)))) return null;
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
    const unsupported = 'table,input,button,select,textarea,canvas,svg,img';
    const readText = element => {
        if (!supportedText(element) || (element.tagName === 'CAPTION' && element.hasAttribute('role'))
            || element.matches(unsupported) || element.querySelector(unsupported)) return null;
        if (Array.from(element.querySelectorAll('*')).some(child => !supportedText(child))) return null;
        const spoken = norm(element.innerText);
        if (!spoken || spoken.length > 96 || norm(element.textContent) !== spoken) return null;
        const range = document.createRange();
        range.selectNodeContents(element);
        const boxes = Array.from(range.getClientRects()).filter(rect => rect.width > 0 && rect.height > 0);
        if (!boxes.length || boxes.some(rect =>
            rect.left < 0 || rect.top < 0 || rect.right > innerWidth || rect.bottom > innerHeight
            || !element.contains(document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2))))
            return null;
        return spoken;
    };
    const read = (cell, tag) => cell.tagName === tag && cell.colSpan === 1 && cell.rowSpan === 1
        && !cell.hasAttribute('role') ? readText(cell) : null;
    const titles = names.map(nodes => nodes.map(readText));
    let observedCaption = '';
    if (column) {
        if (table.hasAttribute('aria-labelledby') && !names.some(nodes => nodes[0] !== table.caption))
            return null;
        if (titles.some(texts => texts.includes(null))) return null;
        const distinct = new Set(titles.map(texts => texts.join(' ')));
        if (distinct.size > 1) return null;
        observedCaption = titles.length ? titles[0].join(' ') : '';
    } else if (!titles.some(texts => !texts.includes(null) && texts.join(' ') === caption)) return null;
    const columns = headers.map(cell => read(cell, 'TH'));
    const rows = dataRows.map(row => Array.from(row.cells, cell => read(cell, 'TD')));
    if (columns.some(cell => cell === null)
        || rows.some(row => row.length !== size || row.some(cell => cell === null))) return null;
    return column ? {columns, rows, observed_caption: observedCaption} : {columns, rows};
}""")


class TableGoal(BaseModel):
    """Select by exactly one owner-supplied name. Preserve earlier caption goal identities."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    kind: Literal["visible_table"] = "visible_table"
    caption: str | None = Field(default=None, min_length=1, max_length=96, exclude_if=lambda value: value is None)
    column: str | None = Field(default=None, min_length=1, max_length=96, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def one_selector(self) -> TableGoal:
        if (self.caption is None) == (self.column is None):
            raise ValueError("Select a table by either caption or column.")
        return self


@dataclass(frozen=True, slots=True)
class ObservedBrowserTable:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    observed_caption: str | None = None

    def cells(self) -> dict[str, Any]:
        return {"columns": list(self.columns), "rows": [list(row) for row in self.rows],
                **({"observed_caption": self.observed_caption} if self.observed_caption is not None else {})}


def observed_browser_table(
    raw: Any, *, max_rows: int, max_columns: int, column: str | None = None,
) -> ObservedBrowserTable | None:
    """Validate the shape of a complete reading before passing its cells onward."""
    fields = {"columns", "rows"} if column is None else {"columns", "rows", "observed_caption"}
    if not isinstance(raw, dict) or raw.keys() != fields:
        return None
    columns, rows = raw["columns"], raw["rows"]
    if (not isinstance(columns, list) or not 2 <= len(columns) <= max_columns
            or not isinstance(rows, list) or not 4 <= len(rows) <= max_rows
            or any(not isinstance(row, list) or len(row) != len(columns) for row in rows)
            or any(type(cell) is not str or not 0 < len(cell) <= 96 for row in (columns, *rows) for cell in row)):
        return None
    title = raw.get("observed_caption")
    if column is not None and (type(title) is not str or len(title) > 96 or title != " ".join(title.split())
                               or sum(value.casefold() == column for value in columns) != 1):
        return None
    return ObservedBrowserTable(tuple(columns), tuple(map(tuple, rows)), title)
