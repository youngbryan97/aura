"""Operator-side publication of reviewed board proofs into Aura's durable store."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from core.agency.pieces_by_their_kind import Family
from core.agency.retained_ending_proofs import RULES_FILE, _Index, _scope
from core.agency.what_a_small_ending_comes_to import Ending, EndingLayout, Piece
from core.runtime.chat_delivery_journal import canonical_request_hash


def keep_the_rules_beside(family: Family) -> Path:
    """Keep the account of ``family``'s rules with the endings worked out under it, so that they can be read under
    another account that says the same of them by other names."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    description, scope, directory = _scope(family)
    gateway, writer = get_file_write_gateway(), "retained_ending_proofs"
    with local_internal_governed_scope(writer, domain="state_mutation", constraints={"rules": scope}):
        gateway.ensure_directory(directory, source=writer)
        gateway.write_text(directory / RULES_FILE, description, source=writer)
    return directory / RULES_FILE


def retain_verified_ending(
    family: Family, pieces: tuple[Piece, ...], artifact: Path, *,
    layout: EndingLayout, stored_bytes: int, body_sha256: str,
    rules_sha256: str, verified_receipt_sha256: str,
) -> Path:
    """Publish a body pinned by an existing solver or review receipt."""
    from core.governance_context import local_internal_governed_scope
    from core.runtime.file_write_gateway import get_file_write_gateway

    _, scope, directory = _scope(family)
    if rules_sha256 != scope:
        raise ValueError("the verified ending belongs to different rules")
    if artifact.stat().st_size != stored_bytes or not 0 < stored_bytes <= 1 << 33:
        raise ValueError("the verified ending does not match the declared body size")
    gateway = get_file_write_gateway()
    writer = "retained_ending_proofs"
    staged = directory / f".{uuid4().hex}.i16"
    name = canonical_request_hash(pieces)
    with local_internal_governed_scope(writer, domain="state_mutation", constraints={"rules": scope, "material": name}):
        gateway.ensure_directory(directory, source=writer)
        try:
            gateway.copy_path(artifact, staged, source=writer)
            with staged.open("rb") as body:
                admitted = Ending.from_indexed_file(family, pieces, body, schema=layout,
                                                  body_sha256=body_sha256, rule_sha256=scope, stored_bytes=stored_bytes)
            row = _Index(pieces=pieces, layout=layout, stored_bytes=stored_bytes, body_sha256=body_sha256,
                         rules_sha256=scope, verified_receipt_sha256=verified_receipt_sha256,
                         pages=tuple(page.hex() for page in admitted.page_digests))
            del admitted
            gateway.replace_file(staged, directory / f"{row.body_sha256}.i16", source=writer)
            manifest = directory / f"{name}.json"
            gateway.write_text(manifest, row.model_dump_json(), source=writer)
            keep_the_rules_beside(family)
            return manifest
        finally:
            if staged.exists():
                gateway.delete_file(staged, source=writer)
