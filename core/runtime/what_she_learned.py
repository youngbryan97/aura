"""What she worked out about a thing, kept for the next time she is in it.

Everything she learns about a world she is acting in — which part of it answers
to her, how it moves when she pushes it, which lines held — has been dying with
the process. So the fortieth run started exactly as ignorant as the first, and
experience was something she had during a run rather than something she had.

Kept per world rather than in general, because that is the honest scope: how a
game board moves is not how a spreadsheet moves, and a rule that held on one
thing is a guess about the next. What is remembered here is remembered about
the named thing it was learned in.

Nothing is trusted on the strength of having been written down. What comes
back is a starting point that has to keep earning its place against what she
sees now, which is why the counts come back discounted rather than whole.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.runtime.atomic_writer import interprocess_file_lock
from core.runtime.errors import record_degradation
from core.runtime.evidence_ancestry import (
    note_evidence,
    observe_evidence,
    retained_ancestry,
    retained_roots,
)
from core.runtime.kept_smaller import as_it_was, smaller
from core.runtime.lockdep import checked_lock
from core.verify import invariant

__all__ = ["as_it_held", "as_it_held_beside", "forget", "gather", "gathered", "gathered_and_not_named", "keep_as_it_held", "kept_worlds", "named",
           "put_back_as_it_held", "recall", "remember", "validate_indexed_state", "TRUST_CARRIED_OVER"]

logger = logging.getLogger("Aura.WhatSheLearned")

#: Where it is kept. One file per thing she has acted in. Resolved on each
#: call: fixed at import, a test run inherits the live instance's directory and
#: writes practice worlds into the mind that has to act in the real one.
#: Set to send it somewhere else. Left alone in the live runtime; a test
#: that wants its own file names one here.
_KEPT_IN: Path | None = None


def _kept_in() -> Path:
    if _KEPT_IN is not None:
        return _KEPT_IN
    from core.runtime.state_ownership import state_root

    return state_root() / "state" / "worlds"

#: How much of what she knew comes back. Under one on purpose: something she
#: worked out yesterday is evidence about today and not a fact about it, and a
#: handful of things that disagree should be able to overturn it.
TRUST_CARRIED_OVER = 0.5

#: How much can be kept about any one thing. A record that grows without a
#: bound is a record nobody reads.
_MOST_KEPT = 60_000
_INDEXED_TABLES = "_indexed_tables"
#: The lists in a record that grow as she goes, oldest first, where the record names them: each a pattern of field
#: names, "*" for any. A record that names them has no other list that may be shortened to fit it, because every other
#: list's places or members say something. Halved, her looks of a board's pieces lost their first five, and every kind
#: she knew there moved up five names: LIVE 5 December 2026 from 01:33 local, every game after it refused at its start.
_LISTS_THAT_AGE = "_lists_that_age"
_EVIDENCE_ANCESTRY = "_retained_evidence_ancestry"
_BINARY_ANCESTRY = b"\x00Aura binary evidence v1\n"
_MISSING = object()
#: A part of a record too big for it is kept whole in a file beside it, packed (``kept_smaller``), and comes back with
#: it. The record holds a mark where the part stood and, under this name, which part is in which file. Until 6 December
#: 2026 such a part was let go: her board's rules, how every piece moves, went twelve times between 02:17 and 02:59
#: local as her worth grew past what the record held, and her next sitting would have begun not knowing how a piece
#: moves. A part's file is named for what it holds, so a record never reads a part written for another keep.
_BESIDE = "_kept_beside"
_PART = "part-"



def _mutating_records() -> AbstractContextManager[None]:
    """Serialize record changes and sidecar retirement across processes."""
    return interprocess_file_lock(_kept_in() / ".mutation.lock")


@dataclass(frozen=True)
class _Structure:
    path: tuple[str, ...]
    kind: str = "list"
    length: int | None = None
    required: bool = False
    required_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class _IndexedTable:
    table: tuple[str, ...]
    keyed_by: tuple[tuple[str, ...], ...] = ()
    references: tuple[tuple[str, ...], ...] = ()
    histories: tuple[tuple[str, ...], ...] = ()
    structures: tuple[_Structure, ...] = ()


def _path(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(p, str) and p for p in value):
        raise ValueError("an indexed-state path must contain field names")
    return tuple(value)


def _structure(value: Any) -> _Structure:
    if not isinstance(value, dict) or set(value) - {"path", "type", "length", "required", "required_fields"}:
        raise ValueError("a structure declaration must contain supported fields")
    kind = value.get("type", "list")
    if kind not in ("list", "mapping"):
        raise ValueError("a structure must declare a list or mapping")
    length = value.get("length")
    if "length" in value and (type(length) is not int or length < 0 or kind != "list"):
        raise ValueError("a fixed structure length must be a nonnegative integer for a list")
    required = value.get("required", False)
    if type(required) is not bool:
        raise ValueError("structure presence must be declared as a boolean")
    fields = value.get("required_fields", [])
    if (not isinstance(fields, list) or any(not isinstance(field, str) or not field for field in fields)
            or len(set(fields)) != len(fields) or (fields and kind != "mapping")):
        raise ValueError("required structure fields must name distinct mapping fields")
    return _Structure(_path(value.get("path")), kind, length, required, tuple(fields))


def _patterns_overlap(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    return len(first) == len(second) and all(a == b or a == "*" or b == "*"
                                           for a, b in zip(first, second, strict=True))


def _relations(what: Mapping[str, Any]) -> tuple[_IndexedTable, ...]:
    declared = what.get(_INDEXED_TABLES, [])
    if not isinstance(declared, list):
        raise ValueError("indexed-state declarations must be a list")
    found = []
    occupied: set[tuple[str, ...]] = set()
    for item in declared:
        if not isinstance(item, dict):
            raise ValueError("an indexed-state declaration must be a mapping")
        relation = _IndexedTable(
            _path(item.get("table")),
            tuple(_path(p) for p in item.get("keyed_by", [])),
            tuple(_path(p) for p in item.get("references", [])),
            tuple(_path(p) for p in item.get("histories", [])),
            tuple(_structure(value) for value in item.get("structures", [])),
        )
        paths = (relation.table, *relation.keyed_by, *relation.references)
        for path in paths:
            if path[0] == _INDEXED_TABLES or "*" in path:
                raise ValueError("an indexed-state relation must name a concrete data path")
            if any(path[:len(other)] == other or other[:len(path)] == path for other in occupied):
                raise ValueError("indexed-state relations overlap")
            occupied.add(path)
        found.append(relation)
    for relation in found:
        roots = (relation.table, *relation.keyed_by, *relation.references)
        for order, structure in enumerate(relation.structures):
            if not any(len(structure.path) > len(root) and structure.path[:len(root)] == root for root in roots):
                raise ValueError("a structure must lie strictly inside its own indexed-state closure")
            if any(_patterns_overlap(structure.path, other.path) for other in relation.structures[:order]):
                raise ValueError("structure declarations overlap at the same node")
            if any(_patterns_overlap(structure.path, history)
                   for history in relation.histories if structure.kind == "mapping" or structure.length is not None):
                raise ValueError("a fixed structure cannot also be a trimmable history")
        for pattern in relation.histories:
            owned = any(len(pattern) > len(root) and pattern[:len(root)] == root
                        for root in roots)
            if not owned:
                raise ValueError("a history must lie strictly inside its own indexed-state closure")
            if any(len(pattern) <= len(other.table)
                   and all(a == b or a == "*" for a, b in zip(pattern, other.table[:len(pattern)], strict=True))
                   for other in found):
                raise ValueError("a history cannot match an indexed table or its ancestor")
    return tuple(found)


def _at(what: Any, path: tuple[str, ...], *, default: Any = None) -> Any:
    for field in path:
        if not isinstance(what, dict) or field not in what:
            return default
        what = what[field]
    return what


def _put(what: dict, path: tuple[str, ...], value: Any) -> None:
    parent = _at(what, path[:-1]) if len(path) > 1 else what
    if isinstance(parent, dict):
        parent[path[-1]] = value


def _drop(what: dict, path: tuple[str, ...]) -> None:
    parent = what
    parents = []
    for field in path[:-1]:
        if not isinstance(parent, dict) or not isinstance(parent.get(field), dict):
            return
        parents.append((parent, field))
        parent = parent[field]
    parent.pop(path[-1], None)
    for outer, field in reversed(parents):
        if outer[field]:
            break
        outer.pop(field)


def _index(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or re.fullmatch(r"0|[1-9][0-9]*", str(value)) is None:
        raise ValueError("an indexed-state reference must be a nonnegative integer")
    return int(value)


def _check_structure(what: dict, relation: _IndexedTable, structure: _Structure) -> None:
    root = next(root for root in (relation.table, *relation.keyed_by, *relation.references)
                if len(structure.path) > len(root) and structure.path[:len(root)] == root)
    value = _at(what, root, default=_MISSING)
    # An absent optional group has no positional records to reconstruct.
    if value is _MISSING or value is None:
        return

    def check(node: Any, remaining: tuple[str, ...], path: tuple[str, ...]) -> None:
        if not remaining:
            expected = list if structure.kind == "list" else dict
            if not isinstance(node, expected):
                raise ValueError(f"retained structure at {'.'.join(path)} must be a {structure.kind}")
            if structure.length is not None and len(node) != structure.length:
                raise ValueError(f"retained structure at {'.'.join(path)} has the wrong fixed length")
            if structure.required_fields and any(field not in node for field in structure.required_fields):
                raise ValueError(f"retained structure at {'.'.join(path)} has missing required fields")
            return
        field, rest = remaining[0], remaining[1:]
        if field == "*":
            if isinstance(node, dict):
                children = node.items()
            elif isinstance(node, list):
                children = enumerate(node)
            else:
                raise ValueError(f"retained wildcard container at {'.'.join(path)} must be a list or mapping")
            for key, child in children:
                check(child, rest, (*path, str(key)))
            return
        if isinstance(node, dict):
            child = node.get(field, _MISSING)
        elif isinstance(node, list) and re.fullmatch(r"0|[1-9][0-9]*", field):
            child = node[int(field)] if int(field) < len(node) else _MISSING
        else:
            raise ValueError(f"retained structure path at {'.'.join(path)} has a malformed container")
        if child is _MISSING:
            if structure.required:
                raise ValueError(f"retained structure at {'.'.join((*path, field))} is required")
            return
        check(child, rest, (*path, field))

    check(value, structure.path[len(root):], root)


def _check_relation(what: dict, relation: _IndexedTable) -> None:
    table = _at(what, relation.table)
    if table is None:
        if any(_at(what, p) for p in relation.keyed_by) or any(_at(what, p) is not None for p in relation.references):
            raise ValueError("indexed-state references have no table")
        return
    if not isinstance(table, list):
        raise ValueError("an indexed-state table must be a list")
    for path in relation.keyed_by:
        references = _at(what, path)
        if references is None:
            continue
        if not isinstance(references, dict):
            raise ValueError("indexed-state keyed references must be mappings")
        if any(_index(key) >= len(table) for key in references):
            raise ValueError("an indexed-state keyed reference lies outside its table")
    for path in relation.references:
        reference = _at(what, path)
        if reference is not None and _index(reference) >= len(table):
            raise ValueError("an indexed-state scalar reference lies outside its table")
    for structure in relation.structures:
        _check_structure(what, relation, structure)


def _reported_indexed_rejection(why: Exception, action: str) -> None:
    record_degradation("what_she_learned", why, severity="info", action=action)


def validate_indexed_state(
    what: Mapping[str, Any], *, indexed_tables: Sequence[Mapping[str, Any]] = (),
    on_rejection: Callable[[Exception, str], None] = _reported_indexed_rejection,
) -> dict[str, Any]:
    """Copy a record, rejecting damaged relation groups while keeping unrelated knowledge.

    Callers can declare older records' tables without rewriting their files.
    Once any reference is outside a table, its in-range references cannot be
    assumed sound either: an older writer may have removed the table's prefix.
    A caller's current declaration replaces every stored declaration for the
    same concrete table. Retired paths remain unvalidated independent data;
    their former association is neither carried forward nor inferred.
    """
    held = json.loads(json.dumps(what))
    try:
        if indexed_tables:
            declared = json.loads(json.dumps(list(indexed_tables)))
            existing = held.get(_INDEXED_TABLES, [])
            if isinstance(existing, list):
                tables = {_path(item.get("table")) for item in declared if isinstance(item, dict)}
                declared.extend(item for item in existing
                                if not isinstance(item, dict) or not isinstance(item.get("table"), (list, tuple))
                                or tuple(item["table"]) not in tables)
            held[_INDEXED_TABLES] = declared
        relations = _relations(held)
    except (TypeError, ValueError) as why:
        on_rejection(why, "rejected knowledge with an invalid indexed-state declaration")
        return {}
    for relation in relations:
        try:
            _check_relation(held, relation)
        except (TypeError, ValueError) as why:
            for path in (relation.table, *relation.keyed_by, *relation.references):
                _drop(held, path)
            on_rejection(why, f"excluded damaged indexed state at {'.'.join(relation.table)}; kept unrelated knowledge")
    return held


def what_it_is_called(app: str = "", page: str = "") -> str:
    """What a person calls the thing she is acting in: a page by the last part of its address that names something
    ("…/details/food-bash" is Food Bash), an app by its name. Said aloud where ``named`` is a filename."""
    from urllib.parse import unquote, urlparse

    if page:
        address = urlparse(page)
        parts = [unquote(part) for part in address.path.split("/") if part and not part.lower().startswith("index")]
        for part in reversed(parts):
            words = re.sub(r"\.[a-z0-9]{2,5}$", "", part, flags=re.IGNORECASE)
            words = " ".join(re.split(r"[-_+ ]+", words)).strip()
            if re.search(r"[A-Za-z]{2}", words):
                return words.title() if words == words.lower() else words
        if address.netloc:
            return address.netloc.removeprefix("www.")
    return " ".join(str(app or "").split())


def named(*parts: str) -> str:
    """A name for the thing she is acting in, from whatever identifies it.

    Whatever the caller has: an app, a page, an address. Made into something
    that can be a filename without pretending two different things are one.
    """
    said = " ".join(str(part or "").strip().lower() for part in parts if str(part or "").strip())
    cleaned = re.sub(r"[^a-z0-9]+", "-", said).strip("-")
    if len(cleaned) > 80:
        digest = hashlib.sha256(said.encode("utf-8")).hexdigest()[:16]
        return f"{cleaned[:63]}-{digest}"
    return cleaned or "somewhere"



def _history(path: tuple[str, ...], relations: tuple[_IndexedTable, ...]) -> bool:
    return any(any(len(path) > len(root) and path[:len(root)] == root
                   for root in (relation.table, *relation.keyed_by, *relation.references))
               and len(pattern) == len(path) and all(a == b or a == "*" for a, b in zip(pattern, path, strict=True))
               for relation in relations for pattern in relation.histories)


def _fixed_structure(path: tuple[str, ...], relations: tuple[_IndexedTable, ...]) -> bool:
    return any(structure.length is not None and len(path) == len(structure.path)
               and all(a == b or a == "*" for a, b in zip(structure.path, path, strict=True))
               for relation in relations for structure in relation.structures)


def _protected(path: tuple[str, ...], relations: tuple[_IndexedTable, ...]) -> bool:
    if path[:1] in ((_INDEXED_TABLES,), (_LISTS_THAT_AGE,)):
        return True
    return any(path[:len(root)] == root for relation in relations
               for root in (relation.table, *relation.keyed_by, *relation.references))


def _lists_that_age(what: Mapping[str, Any]) -> tuple[tuple[str, ...], ...] | None:
    """The patterns of the lists a record says grow as she goes; None where it does not say."""
    declared = what.get(_LISTS_THAT_AGE)
    if declared is None:
        return None
    if not isinstance(declared, list):
        raise ValueError("the lists that age in a record must be a list of field-name patterns")
    return tuple(_path(pattern) for pattern in declared)


def _ages(path: tuple[str, ...], ages: tuple[tuple[str, ...], ...]) -> bool:
    return any(len(pattern) == len(path) and all(a == b or a == "*" for a, b in zip(pattern, path, strict=True))
               for pattern in ages)


def _without_what_ages(value: Any, ages: tuple[tuple[str, ...], ...], path: tuple[str, ...] = ()) -> Any:
    """``value`` with every list in it that ages emptied: the least that shortening them can leave of it."""
    if isinstance(value, list):
        return [] if _ages(path, ages) else [_without_what_ages(inner, ages, (*path, str(n)))
                                             for n, inner in enumerate(value)]
    if isinstance(value, dict):
        return {key: _without_what_ages(inner, ages, (*path, str(key))) for key, inner in value.items()}
    return value


def _the_longest_list(value: Any, path: tuple[str, ...] = (), *, relations: tuple[_IndexedTable, ...] = (),
                      ages: tuple[tuple[str, ...], ...] | None = None) -> tuple[tuple[str, ...], list] | None:
    """The longest history that can be shortened without changing structure: of a record that names the lists in it
    that age, one of those."""
    best: tuple[tuple[str, ...], list] | None = None
    if isinstance(value, list):
        if (not _fixed_structure(path, relations) and (not _protected(path, relations) or _history(path, relations))
                and (ages is None or _ages(path, ages))):
            best = (path, value)
        items = enumerate(value)
    elif isinstance(value, dict):
        items = value.items()
    else:
        return None
    for key, inner in items:
        found = _the_longest_list(inner, (*path, str(key)), relations=relations, ages=ages)
        if found is not None and (best is None or len(found[1]) > len(best[1])):
            best = found
    return best


def _compact_table(what: dict, relation: _IndexedTable, keep: list[int]) -> None:
    """Renumber a table and every declared reference in one operation."""
    table = _at(what, relation.table)
    renamed = {old: new for new, old in enumerate(keep)}
    _put(what, relation.table, [table[old] for old in keep])
    for path in relation.keyed_by:
        references = _at(what, path)
        if isinstance(references, dict):
            _put(what, path, {str(renamed[_index(old)]): value for old, value in references.items() if _index(old) in renamed})
    for path in relation.references:
        reference = _at(what, path)
        if reference is not None:
            if _index(reference) in renamed:
                _put(what, path, renamed[_index(reference)])
            else:
                _drop(what, path)
    _check_relation(what, relation)


def _compact_one(what: dict, relations: tuple[_IndexedTable, ...]) -> str | None:
    """Release the least connected row, retaining explicitly selected rows."""
    choices = []
    for order, relation in enumerate(relations):
        table = _at(what, relation.table)
        if not isinstance(table, list) or not table:
            continue
        selected = {_index(value) for path in relation.references if (value := _at(what, path)) is not None}
        mappings = [_at(what, path) for path in relation.keyed_by]
        for index, item in enumerate(table):
            if index in selected:
                continue
            linked = [values[str(index)] for values in mappings if isinstance(values, dict) and str(index) in values]
            size = len(json.dumps(item)) + sum(len(json.dumps(value)) for value in linked)
            # Keep one measured subject in each relation while another
            # relation can yield a row without losing all its knowledge.
            choices.append((len(table) == 1 and bool(linked), len(linked), -size, index, order))
    if not choices:
        return None
    _last_subject, _links, _size, index, order = min(choices)
    relation = relations[order]
    _compact_table(what, relation, [i for i in range(len(_at(what, relation.table))) if i != index])
    return f"{'.'.join(relation.table)} released row {index} with its dependent state; remaining references were remapped"


def _part_name(part: str, value: Any) -> str:
    """The file beside a record that a part of it is kept in: named for the part, so it can be found by eye, and for
    what it holds, so a record only ever reads the part written with it."""
    words = re.sub(r"[^a-z0-9]+", "-", part.lower()).strip("-")[:40].strip("-")
    digest = hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]
    return f"{_PART}{words + '-' if words else ''}{digest}"


def _is_mark(value: Any) -> bool:
    return isinstance(value, dict) and len(value) == 1 and isinstance(value.get(_BESIDE), str)


def _report_missing_parts(parts: Iterable[tuple[str | None, Exception]]) -> None:
    for part, exc in parts:
        record_degradation("what_she_learned", exc, severity="info",
                           action=f"read the record without {part or 'a part it keeps beside it'}")


def _put_back(held: dict[str, Any], read: Callable[[str], bytes], *,
              missing: list[tuple[str | None, Exception]] | None = None) -> dict[str, Any]:
    """``held`` with every part its record keeps beside it back where it stood, each read by ``read`` from the name of
    its file. A part that cannot be read, or does not hold what its name says, is left out and said; nothing else is,
    and a value of the caller's own that looks like a mark is left alone, because only the parts the record lists are
    read."""
    kept = held.pop(_BESIDE, None)
    if kept is None:
        return held
    for entry in kept if isinstance(kept, list) else [kept]:
        part = entry[0] if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str) else None
        try:
            name = entry[1] if part is not None else None
            if (part is None or not re.fullmatch(rf"{_PART}[a-z0-9-]*[0-9a-f]{{16}}", str(name))
                    or held.get(part) != {_BESIDE: name}):
                raise ValueError(f"{entry!r} is not a part kept beside its record")
            data = as_it_was(read(name))
            if hashlib.sha256(data).hexdigest()[:16] != name[-16:]:
                raise ValueError(f"the file kept for {part!r} does not hold what was kept")
            held[part] = json.loads(data)
        except (OSError, ValueError, TypeError) as exc:
            if part is not None and _is_mark(held.get(part)):
                held.pop(part)
            if missing is None:
                _report_missing_parts(((part, exc),))
            else:
                missing.append((part, exc))
    return held


def _fitted(what: dict[str, Any], most: int) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """The record made small enough to keep, the parts of it kept beside it to do so (by the name of the file each
    goes in), and what was done to it.

    A record over the bound used to be refused whole, so a long run lost
    everything it learned for being long: live, 2026-09-18, "too big to keep
    (124122)" at the end of eighty-eight moves, and the next run began from
    what the run before that knew. The longest list goes first, and the older
    half of it: these are records she appends to as she goes, so the newer
    half is what is most like now.
    """
    fitted = json.loads(json.dumps(what))
    relations = _relations(fitted)
    ages = _lists_that_age(fitted)
    for relation in relations:
        _check_relation(fitted, relation)
    let_go: list[str] = []
    beside: dict[str, Any] = {}

    def shortened(held: dict[str, Any]) -> bool:
        found = _the_longest_list(held, relations=relations, ages=ages)
        if found is None or len(found[1]) < 8:
            return False
        path, longest = found
        dropped = len(longest) // 2
        del longest[:dropped]
        let_go.append(f"{'.'.join(path) or 'the record'} lost its oldest {dropped}")
        return True

    def the_biggest(of: dict[str, Any]) -> str | None:
        return max((part for part in of if part not in (_INDEXED_TABLES, _LISTS_THAT_AGE) and not _is_mark(of[part])),
                   key=lambda part: len(json.dumps(of[part])), default=None)

    def set_beside(part: str) -> None:
        name = _part_name(part, fitted[part])
        beside[name] = fitted[part]
        let_go.append(f"{part} ({len(json.dumps(fitted[part]))}) is kept beside the record")
        fitted[part] = {_BESIDE: name}

    # Where the record is over without the lists in it that age, shortening them cannot fit it, and the parts that make
    # it so are kept beside it first; the lists in those are shortened to what a record holds, so none grows for ever.
    # LIVE 21 December 2026 a trial's weights, 1.3 MB beside a bound of 60 KB, had cost her how long her games run at
    # every keep: of four hundred lengths, the last seven.
    while ages is not None and not relations and len(json.dumps(least := _without_what_ages(fitted, ages))) > most:
        biggest = the_biggest(least)
        if biggest is None:
            break
        while (len(json.dumps(fitted[biggest])) - len(json.dumps(least[biggest])) > most
               and shortened({biggest: fitted[biggest]})):
            pass
        set_beside(biggest)
    while len(json.dumps(fitted)) > most and shortened(fitted):
        pass
    while len(json.dumps(fitted)) > most:
        released = _compact_one(fitted, relations)
        if released is None:
            break
        let_go.append(released)
    for relation in relations:
        _check_relation(fitted, relation)
    # A part no list in it can be shortened enough is kept whole beside the record, biggest first, and the record
    # holds a mark where it stood. Refusing the record for one part lost everything else a two-hour run had learned
    # (live, 26 Sep, "too big to keep (1364611)" at the end of the run that reached 2048), and letting the part go lost
    # the part: her board's rules, 6 December 2026.
    while len(json.dumps(fitted)) > most:
        biggest = the_biggest(fitted)
        if biggest is None:
            break
        set_beside(biggest)
    if len(json.dumps(fitted)) > most:
        raise ValueError("the knowledge budget cannot hold an empty record")
    return fitted, beside, let_go


@invariant("runtime.indexed_knowledge_keeps_relationships", scope="runtime",
           owner="core/runtime/what_she_learned.py", observational=False)
def _indexed_knowledge_invariant() -> tuple:
    schema = [{"table": ["symbols"], "keyed_by": [["findings"]], "references": [["selected"]]}]
    record = {"symbols": [{"name": f"object {n}"} for n in range(30)],
              "findings": {str(n): [n] * 9 for n in range(30)}, "selected": 29, _INDEXED_TABLES: schema}
    fitted, _beside, _released = _fitted(record, 650)
    assert fitted["symbols"][fitted["selected"]]["name"] == "object 29", "a selected symbol changed identity"
    for index, finding in fitted["findings"].items():
        assert len(finding) == 9 and fitted["symbols"][int(index)]["name"] == f"object {finding[0]}", "a finding changed its subject or shape"
    return ()


@invariant("runtime.a_record_too_big_loses_no_part", scope="runtime",
           owner="core/runtime/what_she_learned.py", observational=False)
def _a_record_too_big_loses_no_part() -> tuple:
    record = {"rules": {f"{n},{m}": [n, m] for n in range(8) for m in range(8)}, "rounds": [1, 2],
              "note": "kept in the record", _LISTS_THAT_AGE: [["rounds"]]}
    fitted, beside, let_go = _fitted(record, 400)
    assert len(json.dumps(fitted)) <= 400 and beside, "the record was not fitted under its bound"
    held = {**fitted, _BESIDE: [[part, value[_BESIDE]] for part, value in fitted.items() if _is_mark(value)]}
    back = _put_back(held, lambda name: smaller(json.dumps(beside[name]).encode()))
    assert back == record, f"a part too big for its record did not come back whole: {let_go}"
    return ()


@invariant("runtime.retained_structures_reject_damaged_closures", scope="runtime",
           owner="core/runtime/what_she_learned.py", observational=False)
def _retained_structure_invariant() -> tuple:
    schema = [{"table": ["sensors"], "keyed_by": [["calibration"]],
               "structures": [{"path": ["sensors", "*", "axes"], "length": 3, "required": True},
                              {"path": ["calibration", "*"], "length": 6}]},
              {"table": ["documents"], "keyed_by": [["layouts"]],
               "structures": [{"path": ["layouts", "*"], "length": 4}]}]
    source = {"sensors": [{"axes": [1, 2]}], "calibration": {"0": [0] * 6},
              "documents": ["a measured page"], "layouts": {"0": [10, 20, 30, 40]}, "note": "independent"}
    rejections = []
    held = validate_indexed_state(source, indexed_tables=schema, on_rejection=lambda why, action: rejections.append((why, action)))
    assert "sensors" not in held and "calibration" not in held, "a damaged positional vector reached its reader"
    assert len(rejections) == 1, "the fixture must reject its deliberately damaged table exactly once"
    assert held["documents"] == source["documents"] and held["layouts"] == source["layouts"], "an unrelated closure was lost"
    assert held["note"] == source["note"] and source["sensors"][0]["axes"] == [1, 2], "validation changed its source"
    return ()


def change(world: str, how: Callable[[dict[str, Any]], dict[str, Any] | None],
           then: Callable[[], Any] | None = None) -> None:
    """A change to what she keeps of ``world``, read and written as one: ``how`` is given the record as kept and returns
    it changed, or None to leave it. Changes are applied one at a time, each to the record as the last one left it.
    ``then`` is called once the change is kept, with nothing held, and not where there was none or it was not kept.

    Called on her event loop, the change is made in a thread and the loop goes on: the disk is never waited on there.
    An fsync on the loop once froze it for twenty minutes, and LIVE 29 November 2026 her whole mind's record of a
    decision was written on the loop at the end of every game. A change made in a thread is for whatever reads after it
    lands; a reader on the loop straight after may read the record as it was.
    """
    import asyncio

    def apply() -> None:
        kept = False
        try:
            with _mutating_records(), observe_evidence():
                changed = how(dict(recall(world) or {}))
                if changed is not None:
                    kept = remember(world, changed)
        except Exception as exc:  # noqa: BLE001 - a change that fails is reported, never raised into a thread
            record_degradation("what_she_learned", exc, severity="info", action=f"left {named(world)!r} as it was")
            return
        if not kept or then is None:
            return
        try:
            then()
        except Exception as exc:  # noqa: BLE001 - what follows a change never undoes it, and is never raised into a thread
            record_degradation("what_she_learned", exc, severity="info",
                               action=f"kept the change to {named(world)!r}, and what follows it was not done")

    try:
        loop = asyncio.get_running_loop()
    # not a failure: called off any loop, the change is made here.
    except RuntimeError:
        apply()
        return
    loop.run_in_executor(None, copy_context().run, apply)


def remember(world: str, what: dict[str, Any], *, indexed_tables: Sequence[Mapping[str, Any]] = (),
             lists_that_age: Sequence[Sequence[str]] | None = None) -> bool:
    """Keep what she worked out about this thing. ``lists_that_age``: the lists in it that grow as she goes, oldest
    first, as patterns of field names ("*" for any); named, they are the only lists shortened where it is too big."""
    key = named(world)
    if not what:
        return False
    if lists_that_age is not None:
        what = {**what, _LISTS_THAT_AGE: [list(pattern) for pattern in lists_that_age]}
    try:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        # Its own bookkeeping, under a name a caller cannot mean.
        #
        # This was `{"world": key, **what}`, so a caller with something of its
        # own called "world" — and the pursuit has one, the model of what the
        # world does on its own — silently replaced the record's name with it,
        # or had its own replaced, depending which way round the merge went.
        # Both happened: one world file on this machine has the model where
        # the name should be and another has the name where the model should
        # be. Whichever way a collision resolves, one of the two is lost.
        payload = validate_indexed_state(what, indexed_tables=indexed_tables)
        payload.pop("_kept_for", None)
        payload.pop(_EVIDENCE_ANCESTRY, None)
        payload.pop(_BESIDE, None)
        if not payload:
            return False
        header: dict[str, Any] = {"_kept_for": key}
        ancestry = retained_ancestry(payload)
        if ancestry is not None:
            header[_EVIDENCE_ANCESTRY] = ancestry
        body = json.dumps({**header, **payload})
        beside: dict[str, Any] = {}
        if len(body) > _MOST_KEPT:
            original_size, most = len(body), _MOST_KEPT - len(json.dumps(header))
            # What the record lists of the parts beside it is in the record too, so it is fitted again, that much
            # tighter, until record and list fit together; too tight to hold anything, fitting refuses.
            while True:
                fitted, beside, let_go = _fitted(payload, most)
                kept = [[part, value[_BESIDE]] for part, value in fitted.items()
                        if _is_mark(value) and value[_BESIDE] in beside]
                header = {"_kept_for": key, **({_BESIDE: kept} if kept else {})}
                if ancestry is not None:
                    # Over the record as it is read back, with its parts in their places.
                    header[_EVIDENCE_ANCESTRY] = retained_ancestry(
                        {part: beside[value[_BESIDE]] if [part, value[_BESIDE] if _is_mark(value) else None] in kept
                         else value for part, value in fitted.items()})
                body = json.dumps({**header, **fitted})
                if len(body) <= _MOST_KEPT:
                    break
                most -= len(body) - _MOST_KEPT
            logger.info(
                "what she learned about %r was %d over, so %s",
                key, original_size - _MOST_KEPT, "; ".join(let_go),
            )
        with _mutating_records(), local_internal_governed_scope(
            "what_she_learned.remember",
            domain="state_mutation",
            constraints={"world": key},
        ):
            gateway = get_file_write_gateway()
            gateway.ensure_directory(_kept_in(), source="what_she_learned")
            if beside:
                from core.runtime.file_write_gateway import FileWriteBatchEntry

                # The parts first and the record last: a keep cut short leaves the record before it reading the
                # parts it was written with, which are only let go once the record that replaces it is down.
                gateway.write_bytes_batch(
                    [*(FileWriteBatchEntry(_kept_in() / f"{key}.{name}", smaller(json.dumps(value).encode()))
                       for name, value in beside.items()),
                     FileWriteBatchEntry(_kept_in() / f"{key}.json", body.encode())],
                    source="what_she_learned")
            else:
                gateway.write_text(_kept_in() / f"{key}.json", body, source="what_she_learned")
            for name, path in _files_of(_kept_in(), world).items():
                if name.startswith(f"{key}.{_PART}") and name.removeprefix(f"{key}.") not in beside:
                    gateway.delete_file(path, source="what_she_learned")
        return True
    except Exception as exc:  # noqa: BLE001 - remembering is never the task
        record_degradation(
            "what_she_learned", exc, severity="info", action="carried on without remembering"
        )
        return False


#: Records already read and checked, by where they are kept, when they were last written and how big, and the tables
#: they were checked against: each one's checked state, as text to read afresh. Every decision looked across all she
#: had kept and read and checked each again: offline 2026-10-12 a game's decisions spent a thirtieth of its play doing so.
@dataclass(frozen=True)
class _CachedRecord:
    body: str
    roots: frozenset[str]
    parts: tuple[tuple[Path, tuple[int, ...]], ...]

    def current(self) -> bool:
        try:
            return all(_file_revision(path.stat()) == revision for path, revision in self.parts)
        except OSError:
            return False


_RECALLED: dict[tuple[str, tuple[int, ...], str], _CachedRecord] = {}
_RECALL_CACHE_LOCK = checked_lock("what_she_learned.recall_cache")
_MOST_RECALLED = 256
# Preserve the former cache budget for inline records when a record also has sidecars.
_RECALL_BODY_LIMIT = _MOST_RECALLED * _MOST_KEPT


def _file_revision(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size


def _record_contents(held: dict[str, Any], key: str, directory: Path, *,
                     missing: list[tuple[str | None, Exception]],
                     parts: list[tuple[Path, tuple[int, ...]]]) -> tuple[dict[str, Any], frozenset[str]]:
    """Restore the verified parts and keep the file revisions that supplied them."""
    def read_part(name: str) -> bytes:
        part = directory / f"{key}.{name}"
        with part.open("rb") as source:
            before = _file_revision(os.fstat(source.fileno()))
            data = source.read()
            if _file_revision(os.fstat(source.fileno())) != before:
                raise OSError("learning record changed during a part read")
        parts.append((part, before))
        return data

    held.pop("_kept_for", None)
    ancestry = held.pop(_EVIDENCE_ANCESTRY, None)
    contents = _put_back(held, read_part, missing=missing)
    return contents, retained_roots(contents, ancestry, record=key)


@dataclass(frozen=True)
class _RecordSnapshot:
    revision: tuple[int, ...]
    contents: dict[str, Any]
    roots: frozenset[str]
    missing: list[tuple[str | None, Exception]]
    parts: tuple[tuple[Path, tuple[int, ...]], ...]


def _read_record_snapshot(path: Path) -> _RecordSnapshot | None:
    """Read a record and its parts from a single on-disk generation."""
    for _ in range(3):
        missing: list[tuple[str | None, Exception]] = []
        parts: list[tuple[Path, tuple[int, ...]]] = []
        try:
            with path.open("rb") as record:
                revision = _file_revision(os.fstat(record.fileno()))
                held = json.load(record)
                if _file_revision(os.fstat(record.fileno())) != revision:
                    continue
            if not isinstance(held, dict):
                return None
            # A replacement can retire this generation's parts during a
            # read. Retry from the new header before reporting any loss.
            contents, roots = _record_contents(held, path.stem, path.parent, missing=missing, parts=parts)
            if _file_revision(path.stat()) == revision:
                return _RecordSnapshot(revision, contents, roots, missing, tuple(parts))
        except (OSError, ValueError, TypeError):
            return None
    return None


def recall(world: str, *, indexed_tables: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """What she worked out about this thing last time, if she has been here. A record read and checked before, and not
    written since, is not read and checked again; what comes back is always her own copy."""
    key = named(world)
    path = _kept_in() / f"{key}.json"
    try:
        revision = _file_revision(path.stat())
        tables = json.dumps(list(indexed_tables), sort_keys=True, default=str)
    except (OSError, ValueError, TypeError):
        return {}
    known = (str(path), revision, tables)
    with _RECALL_CACHE_LOCK:
        cached = _RECALLED.get(known)
    if cached is not None and cached.current():
        note_evidence(cached.roots)
        return json.loads(cached.body)
    snapshot = _read_record_snapshot(path)
    if snapshot is None:
        return {}
    note_evidence(snapshot.roots)
    checked = validate_indexed_state(snapshot.contents, indexed_tables=indexed_tables)
    if snapshot.missing:
        _report_missing_parts(snapshot.missing)
        return checked
    try:
        encoded = json.dumps(checked)
    except (TypeError, ValueError):
        return checked
    if len(encoded) <= _RECALL_BODY_LIMIT:
        with _RECALL_CACHE_LOCK:
            _RECALLED[(str(path), snapshot.revision, tables)] = _CachedRecord(encoded, snapshot.roots, snapshot.parts)
            occupied = sum(len(row.body) for row in _RECALLED.values())
            while len(_RECALLED) > _MOST_RECALLED or occupied > _RECALL_BODY_LIMIT:
                occupied -= len(_RECALLED.pop(next(iter(_RECALLED))).body)
    return checked


def _valid_sidecar_name(what: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9-]+", what or "")) and what != "json" and not what.startswith(_PART)


def update_beside(world: str, what: str, revise: Callable[[bytes | None], bytes | None]) -> bool:
    """Read, revise and publish one sidecar as a single retained-record transaction."""
    if not _valid_sidecar_name(what):
        return False
    try:
        with _mutating_records():
            pending = revise(recall_beside(world, what))
            return pending is None or remember_beside(world, what, pending)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("what_she_learned", exc, severity="info", action="left the previous sidecar in place")
        return False


def remember_beside(world: str, what: str, payload: bytes, *, packed_already: bool = False) -> bool:
    """Keep beside a thing's record what a record cannot hold: numbers gathered about it, as one file of bytes named
    ``what``, packed as small as it goes and given back exactly (``kept_smaller``), or as it is where its caller has
    ``packed_already``. What a record may hold (_MOST_KEPT) does not bound it, so its caller does. A name the record's
    own parts are kept under is not a caller's to use. What is kept there already is not written again: every round of
    practice keeps all she has of a board, and most rounds change little of it."""
    if not payload or not _valid_sidecar_name(what):
        return False
    try:
        from core.governance_context import local_internal_governed_scope

        ancestry = retained_ancestry(payload)
        packed = payload if packed_already and as_it_was(payload) == payload else smaller(payload)
        if ancestry is not None or payload.startswith(_BINARY_ANCESTRY):
            header = json.dumps(ancestry, separators=(",", ":")).encode()
            packed = b"".join((_BINARY_ANCESTRY, header, b"\n", packed))
        if _holds(_kept_in() / f"{named(world)}.{what}", packed):
            return True
        with _mutating_records(), local_internal_governed_scope(
            "what_she_learned.remember_beside",
            domain="state_mutation",
            constraints={"world": named(world), "what": what},
        ):
            _put_down(_kept_in() / f"{named(world)}.{what}", packed)
        return True
    except Exception as exc:  # noqa: BLE001 - remembering is never the task
        logger.info("what she gathered about %r was not kept (%s: %s)", world, type(exc).__name__, exc)
        return False


def _put_down(path: Path, data: bytes) -> None:
    """``data`` as the file at ``path``, in a directory only she can read. For a caller that holds the scope to write."""
    from core.runtime.file_write_gateway import get_file_write_gateway

    gateway = get_file_write_gateway()
    gateway.ensure_directory(path.parent, source="what_she_learned")
    gateway.write_bytes(path, data, source="what_she_learned")


def _holds(path: Path, data: bytes) -> bool:
    """Whether the file at ``path`` is exactly ``data``."""
    try:
        return path.stat().st_size == len(data) and path.read_bytes() == data
    # not a failure: a file not there holds nothing.
    except OSError:
        return False


def recall_beside(world: str, what: str) -> bytes | None:
    """What was kept beside a thing's record under ``what``, or None where nothing was."""
    return _read_binary(_kept_in(), world, what)


def _read_binary(directory: Path, world: str, what: str) -> bytes | None:
    if not re.fullmatch(r"[a-z0-9-]+", what or ""):
        return None
    key = f"{named(world)}.{what}"
    try:
        data = (directory / key).read_bytes()
    # not a failure: nothing kept beside the record is what a first visit has.
    except OSError:
        return None
    ancestry = None
    if data.startswith(_BINARY_ANCESTRY):
        start = len(_BINARY_ANCESTRY)
        end = data.find(b"\n", start)
        if end < 0 or end + 1 == len(data):
            return None
        try:
            ancestry = json.loads(data[start:end])
        except ValueError:
            ancestry = False
        data = data[end + 1:]
    try:
        data = as_it_was(data)
    except ValueError as exc:
        record_degradation("what_she_learned", exc, severity="info", action=f"read nothing kept beside it as {key}")
        return None
    note_evidence(retained_roots(data, ancestry, record=key))
    return data


#: Beside her records: what she gathered about a thing that never changes once gathered, each in a file named for what
#: it holds (``gather``). Her record of the thing says which are its own, and copies of the record hold none of them.
_GATHERED = "gathered"


def gather(world: str, name: str, payload: bytes) -> bool:
    """Keep ``payload``, packed already by its caller, for good under ``name``, which says what it holds: the same name
    is never another payload, so what is there already is left as it is. The record it is gathered for names it."""
    if not payload or not re.fullmatch(r"[a-z0-9-]+", name or ""):
        return False
    from core.governance_context import local_internal_governed_scope

    path = _kept_in() / _GATHERED / f"{named(world)}.{name}"
    try:
        if path.is_file() and path.stat().st_size == len(payload):
            return True
        with _mutating_records(), local_internal_governed_scope("what_she_learned.gather", domain="state_mutation",
                                                                 constraints={"world": named(world), "what": name}):
            _put_down(path, payload)
        return True
    except Exception as exc:  # noqa: BLE001 - what could not be gathered apart is kept with the record by its caller
        record_degradation("what_she_learned", exc, severity="info", action=f"kept {name!r} with its record")
        return False


def gathered(world: str, name: str) -> bytes | None:
    """What was gathered for ``world`` under ``name``, or None."""
    if not re.fullmatch(r"[a-z0-9-]+", name or ""):
        return None
    try:
        return (_kept_in() / _GATHERED / f"{named(world)}.{name}").read_bytes()
    # not a failure: what is not there was never gathered, and its caller says what is missing.
    except OSError:
        return None


def gathered_and_not_named(world: str, names: Collection[str]) -> int:
    """Let go of everything gathered for ``world`` that is not among ``names``: for a caller that has just kept the
    record which names all it still holds. How many were let go."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    directory, gone = _kept_in() / _GATHERED, 0
    wanted = {f"{named(world)}.{name}" for name in names}
    try:
        with _mutating_records(), local_internal_governed_scope("what_she_learned.gathered_and_not_named",
                                                                 domain="state_mutation",
                                                                 constraints={"world": named(world)}):
            for name, path in _files_of(directory, world).items():
                if name not in wanted:
                    get_file_write_gateway().delete_file(path, source="what_she_learned")
                    gone += 1
    except Exception as exc:  # noqa: BLE001 - a file too many costs its room and nothing else
        record_degradation("what_she_learned", exc, severity="info", action="left what no record names where it was")
    return gone


def kept_worlds() -> list[str]:
    """The name of every thing she has kept a record of, for a caller looking across them."""
    try:
        return sorted(path.stem for path in _kept_in().glob("*.json"))
    except OSError:
        return []


def says_nothing_of(world: str, what: str) -> bool:
    """Whether the record kept of a thing has nothing at all under ``what``: told from the record as written, without
    reading and checking it. For a caller looking across every record for the few that hold one thing. Where the
    record cannot be looked at this way it is not said to hold nothing: recalling it will tell."""
    needle = f'"{what}"'.encode()
    try:
        record = (_kept_in() / f"{named(world)}.json").read_bytes()
        if needle in record or f'"{_BESIDE}"'.encode() not in record:
            return needle not in record
        return not any(needle in as_it_was(path.read_bytes()) for name, path in _files_of(_kept_in(), world).items()
                       if name.startswith(f"{named(world)}.{_PART}"))
    # not a failure: a record that cannot be read this way is not said to hold nothing; recalling it tells.
    except (OSError, ValueError):
        return False


def when_each_was_written() -> dict[str, tuple[int, int]]:
    """For every thing she has kept a record of, when the record was last written and how long it is: what tells a
    record looked at before from one written since, for a caller looking across them all. One pass of the folder."""
    import os

    written: dict[str, tuple[int, int]] = {}
    try:
        with os.scandir(_kept_in()) as kept:
            for entry in kept:
                if entry.name.endswith(".json"):
                    stat = entry.stat()
                    written[entry.name[:-len(".json")]] = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return {}
    return written


def which_writing(world: str) -> tuple[int, ...] | None:
    """Which writing of ``world``'s record is kept now, for a caller that holds a copy of it: two readings alike are
    the same writing, and one that differs means somebody wrote it since. None where no record is kept."""
    try:
        return _file_revision((_kept_in() / f"{named(world)}.json").stat())
    except OSError:
        return None


def forget(world: str) -> bool:
    """Drop what she knew about a thing, for a caller that has reason to."""
    from core.runtime.file_write_gateway import get_file_write_gateway

    try:
        with _mutating_records():
            get_file_write_gateway().delete_file(
                _kept_in() / f"{named(world)}.json", source="what_she_learned"
            )
            for name, path in _files_of(_kept_in(), world).items():
                if name.startswith(f"{named(world)}.{_PART}"):
                    get_file_write_gateway().delete_file(path, source="what_she_learned")
        return True
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        # False says "there was nothing to forget", and a delete that failed
        # means she still knows it.
        logger.warning(
            "could not forget %r (%s: %s)",
            world,
            type(exc).__name__,
            exc,
        )
        return False


#: Beside her records: a copy of each as it was when it last held up against what it was learned from
#: (``keep_as_it_held``), and each as it stood when it was put back to that copy (``put_back_as_it_held``).
_HELD = "as-it-last-held"
_PUT_ASIDE = "as-it-was-when-put-back"


def _files_of(directory: Path, world: str) -> dict[str, Path]:
    """Every file of what is kept of ``world`` in ``directory``, by name: its record and what is kept beside it."""
    key = named(world)
    try:
        return {path.name: path for path in directory.glob(f"{key}.*")
                if path.is_file() and re.fullmatch(rf"{re.escape(key)}\.[a-z0-9-]+", path.name)}
    # not a failure: a folder that cannot be listed holds nothing to copy.
    except OSError:
        return {}


def _written_whole(directory: Path, world: str, files: dict[str, bytes]) -> None:
    """``files`` written into ``directory`` as one, and every other file of ``world`` there let go."""
    from core.runtime.file_write_gateway import FileWriteBatchEntry, get_file_write_gateway

    gateway = get_file_write_gateway()
    gateway.ensure_directory(directory, source="what_she_learned")
    header = f"{named(world)}.json"
    ordered = sorted(files, key=lambda name: name == header)
    gateway.write_bytes_batch([FileWriteBatchEntry(directory / name, files[name]) for name in ordered],
                              source="what_she_learned")
    for name, path in _files_of(directory, world).items():
        if name not in files:
            gateway.delete_file(path, source="what_she_learned")


def keep_as_it_held(world: str) -> bool:
    """A copy of all she keeps of ``world``, its record and everything kept beside it, as the version to go back to:
    for a caller that has checked the record against what it was learned from and found that it holds. The copy kept
    before is replaced whole. Off the event loop: the copy runs to megabytes."""
    from core.governance_context import local_internal_governed_scope

    try:
        with _mutating_records():
            files = _files_of(_kept_in(), world)
            if f"{named(world)}.json" not in files:
                return False
            with local_internal_governed_scope("what_she_learned.keep_as_it_held", domain="state_mutation",
                                               constraints={"world": named(world)}):
                _written_whole(_kept_in() / _HELD, world, {name: path.read_bytes() for name, path in files.items()})
            return True
    except Exception as exc:  # noqa: BLE001 - a copy not kept leaves the one before it to go back to
        record_degradation("what_she_learned", exc, severity="info",
                           action=f"kept {named(world)!r} without a new copy to go back to")
        return False


def as_it_held(world: str) -> dict[str, Any]:
    """The record of ``world`` as it was when it was last kept as it held; empty where it never was."""
    snapshot = _read_record_snapshot(_kept_in() / _HELD / f"{named(world)}.json")
    if snapshot is None:
        return {}
    note_evidence(snapshot.roots)
    _report_missing_parts(snapshot.missing)
    return snapshot.contents


def as_it_held_beside(world: str, what: str) -> bytes | None:
    """What was kept beside the record of ``world`` under ``what`` when it was last kept as it held, or None."""
    return _read_binary(_kept_in() / _HELD, world, what)


def put_back_as_it_held(world: str) -> bool:
    """All she keeps of ``world`` put back as it was when it was last kept as it held. What it held when put back is
    moved aside whole, for whoever has to find out why, and a file the copy does not have goes with it. False where
    there is no copy to go back to, or it could not be put back. Off the event loop."""
    from core.governance_context import local_internal_governed_scope

    try:
        with _mutating_records():
            held = _files_of(_kept_in() / _HELD, world)
            if f"{named(world)}.json" not in held:
                return False
            with local_internal_governed_scope("what_she_learned.put_back_as_it_held", domain="state_mutation",
                                               constraints={"world": named(world)}):
                now = _files_of(_kept_in(), world)
                if now:
                    _written_whole(_kept_in() / _PUT_ASIDE, world,
                                   {name: path.read_bytes() for name, path in now.items()})
                _written_whole(_kept_in(), world, {name: path.read_bytes() for name, path in held.items()})
            return True
    except Exception as exc:  # noqa: BLE001 - reported, and the record is left as it stood
        record_degradation("what_she_learned", exc, severity="warning",
                           action=f"left {named(world)!r} as it stood, not put back as it last held")
        return False
