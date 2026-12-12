"""core/knowledge/atomspace_persistence.py — a store that survives the process.

The other half of :class:`core.knowledge.atomspace.AtomSpace`, in its own file
because persistence is its own concern and because the store was thirty-seven
methods with it inside. These reach the store's private records deliberately:
they are the same object's serialisation, not a client of it, and a snapshot
that could only see the public surface would lose the per-source attribution
that stops a reload double-counting a witness.

Card 098's second half. The first is the scale curve in
docs/evidence/atomspace_scale.json.
"""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING, Any, Mapping

from core.knowledge.atomspace import (
    AttentionValue,
    Atom,
    Link,
    Node,
    TruthValue,
    Variable,
    _Derivation,
    _Record,
    _fold,
)

if TYPE_CHECKING:
    from core.knowledge.atomspace import AtomSpace

#: Snapshot format id. A version in the file rather than in a comment, so a
#: store written by an older build is refused instead of half-loaded.
SNAPSHOT_SCHEMA = "aura.atomspace.snapshot.v2"

__all__ = [
    "SNAPSHOT_SCHEMA",
    "snapshot",
    "save",
    "save_async",
    "restore",
    "load",
]


def encode_atom(atom: Atom) -> Any:
    """One atom as JSON, links nesting inside links."""
    if isinstance(atom, Node):
        return ["n", atom.atype, atom.name]
    if isinstance(atom, Variable):
        return ["v", atom.name]
    if isinstance(atom, Link):
        return ["l", atom.atype, [encode_atom(a) for a in atom.outgoing]]
    raise TypeError(f"cannot encode {type(atom).__name__}")


def decode_atom(row: Any) -> Atom:
    kind = row[0]
    if kind == "n":
        return Node(row[1], row[2])
    if kind == "v":
        return Variable(row[1])
    if kind == "l":
        return Link(row[1], tuple(decode_atom(a) for a in row[2]))
    raise ValueError(f"unknown atom encoding {kind!r}")



def snapshot(space: "AtomSpace") -> dict[str, Any]:
    """Everything the store holds, in a form that survives the process.

    Truth, attention and per-source attribution all travel. Dropping the
    sources would make a reloaded store forget that two assertions came
    from one witness, and the next revision would double-count evidence
    the original refused — a store that loses its provenance on restart is
    not the same store.
    """
    with space._lock:
        return {
            "schema": SNAPSHOT_SCHEMA,
            "sti_fund": space._sti_fund,
            "forgotten_total": space._forgotten_total,
            "derived_total": space._derived_total,
            "duplicate_assertions": space._duplicate_assertions,
            "unattributed_assertions": space._unattributed_assertions,
            "invalidated_derivations": space._invalidated_derivations,
            "observations": {
                source: {"revision": revision,
                         "claims": [[encode_atom(a), [tv.strength, tv.count]]
                                    for a, tv in claims.items()]}
                for source, (revision, claims) in space._observations.items()
            },
            "atoms": [
                {
                    "atom": encode_atom(rec.atom),
                    "tv": [rec.tv.strength, rec.tv.count],
                    "av": [rec.av.sti, rec.av.lti, rec.av.vlti],
                    "added_at": rec.added_at,
                    "revision": rec.revision,
                    "sources": {
                        name: [tv.strength, tv.count]
                        for name, tv in rec.sources.items()
                    },
                    "unattributed": (
                        [rec.unattributed.strength, rec.unattributed.count]
                        if rec.unattributed is not None
                        else None
                    ),
                    "derivations": {
                        key: {
                            "tv": [d.tv.strength, d.tv.count],
                            "dependencies": [encode_atom(a) for a in sorted(d.dependencies, key=repr)],
                            "sources": sorted(d.sources),
                            "premise_revisions": [[encode_atom(a), revision]
                                                  for a, revision in d.premise_revisions.items()],
                        }
                        for key, d in rec.derivations.items()
                    },
                }
                for rec in space._records.values()
            ],
        }

def save(space: "AtomSpace", path: "os.PathLike[str] | str") -> int:
    """Write a snapshot atomically. Returns the atom count written.

    Blocking, and not only for the write: :func:`snapshot` holds the store's
    lock while it builds the payload, measured at 2.3 seconds for 750,000
    atoms on this host. Never call this from the event loop — use
    :func:`save_async`, which does both halves in a worker thread.

    Through the file write gateway, so the temp-then-rename is the same
    one every other durable write in this process uses: a crash part-way
    leaves the previous snapshot intact rather than a half file that loads
    as a smaller store.
    """
    import json as _json
    from pathlib import Path as _Path

    from core.runtime.file_write_gateway import get_file_write_gateway

    payload = snapshot(space)
    get_file_write_gateway().write_text(
        _Path(path), _json.dumps(payload, separators=(",", ":")) + "\n"
    )
    return len(payload["atoms"])

async def save_async(space: "AtomSpace", path: "os.PathLike[str] | str") -> int:
    """:func:`save` off the loop, both the snapshot and the write.

    The snapshot is the half that surprises: an on-loop fsync once froze this
    runtime for twenty minutes, and a lock held for seconds while a payload is
    built is the same shape of stall wearing a different name.
    """
    import asyncio
    import json as _json
    from pathlib import Path as _Path

    from core.runtime.file_write_gateway import get_file_write_gateway

    payload = await asyncio.to_thread(snapshot, space)
    text = await asyncio.to_thread(
        lambda: _json.dumps(payload, separators=(",", ":"))
    )
    await get_file_write_gateway().write_text_async(_Path(path), text + "\n")
    return len(payload["atoms"])


def restore(space: "AtomSpace", payload: Mapping[str, Any]) -> int:
    """Replace this store's contents with a snapshot. Returns atoms loaded.

    Refuses a payload it does not recognise rather than loading the part it
    understands: a store that silently comes back smaller is worse than
    one that refuses to come back.
    """
    if payload.get("schema") not in {SNAPSHOT_SCHEMA, "aura.atomspace.snapshot.v1"}:
        raise ValueError(
            f"snapshot schema {payload.get('schema')!r} is not "
            f"{SNAPSHOT_SCHEMA!r}; refusing to load part of it"
        )
    rows = payload.get("atoms")
    if not isinstance(rows, list):
        raise ValueError("snapshot has no atom list")
    rebuilt: dict[Atom, _Record] = {}
    for row in rows:
        atom = decode_atom(row["atom"])
        strength, count = row["tv"]
        sti, lti, vlti = row["av"]
        unattributed = row.get("unattributed")
        rebuilt[atom] = _Record(
            atom=atom,
            tv=TruthValue(float(strength), float(count)),
            av=AttentionValue(float(sti), float(lti), bool(vlti)),
            added_at=float(row.get("added_at", time.time())),
            revision=int(row.get("revision", 0)),
            sources={
                name: TruthValue(float(s), float(c))
                for name, (s, c) in (row.get("sources") or {}).items()
            },
            unattributed=(
                TruthValue(float(unattributed[0]), float(unattributed[1]))
                if unattributed is not None
                else None
            ),
            derivations={
                key: _Derivation(TruthValue(*d["tv"]),
                    frozenset(decode_atom(a) for a in d["dependencies"]),
                    frozenset(d["sources"]),
                    {decode_atom(a): revision for a, revision in d["premise_revisions"]})
                for key, d in row.get("derivations", {}).items()
            },
        )
    dependents: dict[Atom, set[tuple[Atom, str]]] = {}
    for atom, rec in rebuilt.items():
        if rec.derivations and _fold(rec) != rec.tv:
            raise ValueError("snapshot derived truth disagrees with its support")
        for key, derivation in rec.derivations.items():
            if not derivation.dependencies or not derivation.sources:
                raise ValueError("snapshot derivation has no identifiable support")
            if set(derivation.premise_revisions) != derivation.dependencies or any(
                revision != (rebuilt[a].revision if a in rebuilt else None)
                for a, revision in derivation.premise_revisions.items()
            ):
                raise ValueError("snapshot derivation depends on a stale premise revision")
            for dependency in derivation.dependencies:
                dependents.setdefault(dependency, set()).add((atom, key))
    observations = {}
    for source, row in payload.get("observations", {}).items():
        revision = row["revision"]
        if not isinstance(source, str) or not source or type(revision) is not int or revision < 0:
            raise ValueError("snapshot observation has invalid identity or revision")
        claims = {decode_atom(a): TruthValue(*tv) for a, tv in row["claims"]}
        for atom, tv in claims.items():
            if atom in rebuilt and rebuilt[atom].sources.get(source) != tv:
                raise ValueError("snapshot observation disagrees with its attributed truth")
        observations[source] = (revision, claims)
    # Reject cyclic proofs before changing the destination store.
    remaining = {a: {p for d in r.derivations.values() for p in d.dependencies if p in rebuilt}
                 for a, r in rebuilt.items()}
    ready = [a for a, parents in remaining.items() if not parents]
    queued = set(ready)
    visited = 0
    while ready:
        atom = ready.pop()
        visited += 1
        for child, _key in dependents.get(atom, ()):
            remaining[child].discard(atom)
            if not remaining[child] and child not in queued:
                ready.append(child)
                queued.add(child)
    if visited != len(rebuilt):
        raise ValueError("snapshot contains circular derivation support")
    invalidated = int(payload.get("invalidated_derivations", 0))
    sti_fund = float(payload.get("sti_fund", space._sti_fund_capacity))
    forgotten = int(payload.get("forgotten_total", 0))
    derived = int(payload.get("derived_total", 0))
    duplicates = int(payload.get("duplicate_assertions", 0))
    unattributed_count = int(payload.get("unattributed_assertions", 0))
    by_type: dict[str, set[Atom]] = {}
    incoming: dict[Atom, set[Atom]] = {}
    legacy_source_atoms: dict[str, set[Atom]] = {}
    for atom, record in rebuilt.items():
        for source in record.sources:
            if source not in observations:
                legacy_source_atoms.setdefault(source, set()).add(atom)
        if isinstance(atom, (Node, Link)):
            by_type.setdefault(atom.atype, set()).add(atom)
        if isinstance(atom, Link):
            for child in atom.outgoing:
                incoming.setdefault(child, set()).add(atom)
    with space._lock:
        space._records = rebuilt
        space._by_type = by_type
        space._incoming = incoming
        space._dependents = dependents
        space._observations = observations
        space._legacy_source_atoms = legacy_source_atoms
        space._invalidated_derivations = invalidated
        space._sti_fund = sti_fund
        space._forgotten_total = forgotten
        space._derived_total = derived
        space._duplicate_assertions = duplicates
        space._unattributed_assertions = unattributed_count
        return len(rebuilt)

def load(space: "AtomSpace", path: "os.PathLike[str] | str") -> int:
    """Read a snapshot written by :meth:`save`. Returns atoms loaded."""
    import json as _json
    from pathlib import Path as _Path

    return restore(space, _json.loads(_Path(path).read_text(encoding="utf-8")))
