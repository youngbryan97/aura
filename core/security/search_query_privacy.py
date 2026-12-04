"""Separate local resource addresses from queries for public search providers."""
from __future__ import annotations

from urllib.parse import urlsplit

from core.security.egress_privacy import destination_is_local
from core.utils.opaque_addresses import OPAQUE_SPAN_RE

LOCAL_ADDRESS_ERROR = "A public search cannot carry a local or private resource address."


def has_private_search_address(query: str) -> bool:
    """Check address syntax and scope before the query is encoded for egress."""
    for match in OPAQUE_SPAN_RE.finditer(query):
        address = match.group()
        if address.startswith(("/", "~/")):
            return True
        if "://" not in address:
            continue
        address = address.rstrip(".,;:!?)}")
        try:
            parts = urlsplit(address)
            if (
                parts.scheme not in {"http", "https", "ftp"}
                or parts.username is not None
                or destination_is_local(address)
            ):
                return True
        except ValueError:
            # An unparseable authority cannot establish public scope.
            return True
    return False
