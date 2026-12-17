"""Retain independently checked indexed endings under the rule set that proved them."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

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


def retained_endings(family: Family, *, pieces: tuple[Piece, ...] | None = None) -> dict[tuple[Piece, ...], Ending]:
    """Read scoped proof metadata and open the pages for use by search or practice."""
    from core.agency.searching_by_kind import _compiled

    engine = _compiled()
    if not hasattr(engine, "paged_ending"):
        return {}
    description, scope, directory = _scope(family)
    result = {}
    manifests = (sorted(directory.glob("*.json"))[:_LIMIT] if pieces is None
                 else (directory / f"{canonical_request_hash(tuple(sorted(pieces)))}.json",))
    for manifest in manifests:
        try:
            if manifest.stat().st_size > 3_000_000:
                continue
            row = _Index.model_validate_json(manifest.read_bytes())
            if (row.rules_sha256 != scope or row.pieces != tuple(sorted(row.pieces))
                    or manifest.stem != canonical_request_hash(row.pieces)):
                continue
            with (directory / f"{row.body_sha256}.i16").open("rb") as handle:
                buffer = engine.paged_ending(description, list(row.pieces), handle.fileno(),
                                             [bytes.fromhex(page) for page in row.pages],
                                             compact_schema=None if row.layout == "dense-v1" else row.layout)
            result[row.pieces] = Ending(
                row.pieces, family.rows, family.columns, rules_of_the_ending(family, row.pieces),
                np.empty(0, dtype=np.int16), complete=True, paged_values=buffer, verified_body_sha256=row.body_sha256,
                verified_dense_scope=scope if row.layout == "dense-v1" else None,
            )
        except FileNotFoundError:
            continue
        except (OSError, ValueError, TypeError) as error:
            logger.info("could not open retained ending %s (%s)", manifest.stem, error)
    return result
