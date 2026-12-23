"""The source and its observed entries carried by an executable inquiry step."""
from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from core.cognition.registered_inquiries import inquiry_publication_days, inquiry_requested_count
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.search.inquiry_evidence import InquiryEntry, observed_inquiry_entries


def inquiry_context(registration: Any, source: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Use the same source constraints as a direct registered inquiry."""
    return {
        "evidence_only": True,
        "supporting_evidence_read": True,
        "required_inquiry_source": source,
        "read_result_pages": source == "public_web",
        "recent_days": inquiry_publication_days(registration, source, arguments),
    }


def _entries(registration: Any, source: str, arguments: Mapping[str, Any], observation: Mapping[str, Any],
             observed_at: datetime) -> tuple[list[InquiryEntry], int | None]:
    wanted = inquiry_requested_count(registration, arguments)
    entries = observed_inquiry_entries(
        observation, source, wanted or 5, arguments.get("collection", ""),
        require_read_pages=source == "public_web",
        publication_days=inquiry_publication_days(registration, source, arguments),
        observed_at=observed_at,
    )
    return entries, wanted



def _selected_rows(registration: Any, source: str, arguments: Mapping[str, Any],
                   result: Mapping[str, Any], observed_at: datetime) -> list[dict[str, Any]]:
    """Recover only the rows whose distinct document identities passed the source check."""
    field = "observed_documents" if source == "public_web" else "results"
    entries, _ = _entries(registration, source, arguments, result, observed_at)
    wanted = set(entries)
    selected = {}
    rows = result.get(field)
    for row in rows if isinstance(rows, (list, tuple)) else ():
        if not isinstance(row, dict):
            continue
        found, _ = _entries(registration, source, arguments, {field: [row]}, observed_at)
        if found and found[0] in wanted:
            selected.setdefault(found[0], row)
    return [dict(selected[entry]) for entry in entries]


def inquiry_port_result(registration: Any, source: str, arguments: Mapping[str, Any],
                        result: Mapping[str, Any], retained: Mapping[str, Any]) -> dict[str, Any]:
    """The result ports consume exactly the documents counted by the retained read."""
    observed_at = datetime.fromisoformat(retained["inquiry_receipt"]["observed_at"])
    rows = _selected_rows(registration, source, arguments, result, observed_at)
    if source == "public_web":
        return {"ok": True, "results": rows, "sources": rows, "observed_documents": rows}
    return {"ok": True, "success": True, "provenance": source, "results": rows}


def retain_inquiry(registration: Any, source: str, arguments: Mapping[str, Any], result: Mapping[str, Any],
                   contract: str, *, max_bytes: int) -> dict[str, Any]:
    """Retain the bounded source observations needed to replay the delivery check."""
    if result.get("ok", result.get("success")) is not True:
        raise ValueError("The requested source could not confirm its read.")
    if arguments.get("require_uncached") is True and (result.get("cached") or result.get("offline_fallback")):
        raise ValueError("The requested fresh read returned retained results.")
    observed_at = datetime.now(UTC)
    entries, _ = _entries(registration, source, arguments, result, observed_at)
    field = "observed_documents" if source == "public_web" else "results"
    rows = _selected_rows(registration, source, arguments, result, observed_at)
    # The common evidence checker uses only these fields; retain the
    # original source identity, digest, time and excerpt needed to rerun it.
    fields = (
        "title", "url", "text", "snippet", "provenance", "source", "doc_id", "document_digest",
        "evidence_kind", "fetched", "fetched_at", "document_sha256", "publisher_date", "publication_collection",
    )
    projected = []
    for row in rows:
        item = {name: row[name] for name in fields if name in row}
        for name in ("text", "snippet"):
            if isinstance(item.get(name), str):
                item[name] = " ".join(item[name].split())[:221]
        projected.append(item)
    observation = {field: projected, "offline_fallback": result.get("offline_fallback") is True}
    if _entries(registration, source, arguments, observation, observed_at)[0] != entries:
        raise ValueError("The retained observation could not reproduce the requested entries.")
    receipt = {
        "contract": contract, "source": source, "observed_at": observed_at.isoformat(),
        "observation": observation,
    }
    receipt["digest"] = canonical_request_hash(receipt)
    if len(json.dumps(receipt, ensure_ascii=False, allow_nan=False).encode()) > max_bytes:
        raise ValueError("The source observations exceed the retained result size limit.")
    return {"ok": True, "inquiry_receipt": receipt}


def check_inquiry(registration: Any, source: str, arguments: Mapping[str, Any],
                  retained: Mapping[str, Any], contract: str) -> tuple[bool, str]:
    """Recheck the exact count and source, then render only witnessed entries."""
    receipt = retained.get("inquiry_receipt")
    if not isinstance(receipt, dict) or receipt.get("source") != source or receipt.get("contract") != contract:
        raise ValueError("The retained source receipt belongs to another inquiry.")
    if receipt.get("digest") != canonical_request_hash({k: v for k, v in receipt.items() if k != "digest"}):
        raise ValueError("The retained source observations changed.")
    observed_at = datetime.fromisoformat(receipt["observed_at"])
    if observed_at.tzinfo is None or observed_at > datetime.now(UTC):
        raise ValueError("The source observation time is invalid.")
    entries, wanted = _entries(registration, source, arguments, receipt["observation"], observed_at)
    count = len(entries)
    complete = bool(count) and (wanted is None or count >= wanted)
    if not complete:
        heading = f"The requested source returned {count} of {wanted} requested entries." if wanted else (
            "The requested source returned no verifiable entries."
        )
    else:
        heading = f"{count} verified entries from the requested source."
    return complete, "\n\n".join([heading, *(entry.render() for entry in entries)])
