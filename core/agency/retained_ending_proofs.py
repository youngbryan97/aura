"""Retain independently checked indexed endings under the rule set that proved them."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from core.agency.endings_under_other_names import as_named_here
from core.agency.pieces_by_their_kind import Family
from core.agency.what_a_small_ending_comes_to import Ending, EndingLayout, Piece, rules_of_the_ending
from core.runtime.chat_delivery_journal import canonical_request_hash

logger = logging.getLogger("Aura.RetainedEndingProofs")
_Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_MATERIAL = tuple[tuple[Literal[0, 1], Annotated[str, Field(min_length=1, max_length=128)]], ...]
_LIMIT = 8


class _Index(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[1] = 1
    pieces: Annotated[_MATERIAL, Field(min_length=1, max_length=8)]
    layout: EndingLayout
    stored_bytes: int = Field(gt=0, le=1 << 33)
    body_sha256: _Digest
    rules_sha256: _Digest
    verified_receipt_sha256: _Digest
    pages: tuple[_Digest, ...] = Field(min_length=1, max_length=32768)


def _scope(family: Family) -> tuple[str, str, Path]:
    from core.agency.searching_by_kind import described
    from core.runtime.state_ownership import state_root

    description = described(family)
    digest = hashlib.sha256(description.encode()).hexdigest()
    return description, digest, state_root() / "state" / "ending-proofs" / digest


#: The account of the rules a folder's endings were worked out under, beside them. The folder is named by its digest, so
#: an account that was changed is not read.
RULES_FILE = "worked-under"


@lru_cache(maxsize=8 * _LIMIT)
def _manifest(path: Path, _written: int, _size: int) -> _Index:
    return _Index.model_validate_json(path.read_bytes())


def _worked_under(folder: Path) -> str:
    """The account of the rules the endings kept in ``folder`` were worked out under; "" where none is kept whole."""
    try:
        account = (folder / RULES_FILE).read_text()
    # not a failure: endings kept before their account was are read under that account alone.
    except (OSError, UnicodeDecodeError):
        return ""
    return account if hashlib.sha256(account.encode()).hexdigest() == folder.name else ""


def _other_scopes(directory: Path) -> list[Path]:
    return [folder for folder in sorted(directory.parent.glob("*"))[:_LIMIT] if folder != directory]


def retained_endings_revision(family: Family) -> tuple[str, tuple[tuple[str, int, int], ...]]:
    """Observe atomic catalogue publications without opening any proof bodies."""
    _, scope, directory = _scope(family)
    revision = []
    for folder in (directory, *_other_scopes(directory)):
        try:
            standing = folder.stat()
        except OSError:
            continue
        revision.append((folder.name, standing.st_ino, standing.st_mtime_ns))
    return scope, tuple(revision)


def _kept_under_any(directory: Path, description: str, pieces: tuple[Piece, ...] | None) -> Iterator[tuple[Path, str]]:
    """The manifests that may hold what is asked for, each with the account it was worked out under: those kept under
    the very account in hand first, so that nothing found under another is read in their place."""
    own = (sorted(directory.glob("*.json"))[:_LIMIT] if pieces is None
           else [directory / f"{canonical_request_hash(tuple(sorted(pieces)))}.json"])
    yield from ((manifest, description) for manifest in own)
    for folder in _other_scopes(directory):
        if account := _worked_under(folder):
            yield from ((manifest, account) for manifest in sorted(folder.glob("*.json"))[:_LIMIT])


def retained_endings(family: Family, *, pieces: tuple[Piece, ...] | None = None) -> dict[tuple[Piece, ...], Ending]:
    """Read scoped proof metadata and open the pages for use by search or practice. A proof worked out under another
    account of the rules is opened too, where all it rests on is so under this one, whatever its kinds are called
    (core/agency/endings_under_other_names.py)."""
    from core.agency.searching_by_kind import _compiled

    engine = _compiled()
    if not hasattr(engine, "paged_ending"):
        return {}
    description, scope, directory = _scope(family)
    wanted = None if pieces is None else tuple(sorted(pieces))
    result: dict[tuple[Piece, ...], Ending] = {}
    for manifest, account in _kept_under_any(directory, description, pieces):
        try:
            stands = manifest.stat()
            if stands.st_size > 3_000_000:
                continue
            row = _manifest(manifest, stands.st_mtime_ns, stands.st_size)
            if (row.rules_sha256 != manifest.parent.name or row.pieces != tuple(sorted(row.pieces))
                    or manifest.stem != canonical_request_hash(row.pieces)):
                continue
            named = (row.pieces,) if account == description else as_named_here(account, row.pieces, description)
            for order in named:
                here = tuple(sorted(order))
                if here in result or (wanted is not None and here != wanted):
                    continue
                with (manifest.parent / f"{row.body_sha256}.i16").open("rb") as handle:
                    buffer = engine.paged_ending(description, list(order), handle.fileno(),
                                                 [bytes.fromhex(page) for page in row.pages],
                                                 compact_schema=None if row.layout == "dense-v1" else row.layout)
                result[here] = Ending(
                    here, family.rows, family.columns, rules_of_the_ending(family, here),
                    np.empty(0, dtype=np.int16), complete=True, paged_values=buffer, verified_body_sha256=row.body_sha256,
                    verified_dense_scope=scope if row.layout == "dense-v1" else None,
                    named_by=order if order != here else (),
                )
        except FileNotFoundError:
            continue
        except (OSError, ValueError, TypeError) as error:
            logger.info("could not open retained ending %s (%s)", manifest.stem, error)
    return result
