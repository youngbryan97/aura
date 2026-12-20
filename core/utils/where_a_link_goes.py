"""Where a link on a page of search results goes, past the engine's own redirect.

Each engine wraps the address it found in one of its own, so it can count who follows it: DuckDuckGo and others put it
whole in a parameter, Yahoo writes it into the path, and Bing writes it in base64 after two characters of its own. One
engine can wrap another's. Yahoo's results come from Bing, so some of its links are Yahoo's round Bing's round the page.

Six readers here each took off the wrapping it had met, and the one that could open Bing's was not the one her searches
use. MEASURED 20 December 2026, on 288 results for 24 topics through her own search: 51 were still Bing's address, none
of which can be read, and the first of those pages were Britannica's and Wikipedia's.
"""
from __future__ import annotations

import base64
import binascii
import html
import re
import urllib.parse

__all__ = ["where_a_link_goes"]

#: The parameters a result's address is kept in: DuckDuckGo's, Bing's and Startpage's.
_KEPT_IN = ("uddg", "u", "url")
#: Yahoo's: the address is a part of the path.
_IN_THE_PATH = re.compile(r"/RU=([^/]+)/R[KS]=")
#: What Bing writes before the address it has put in base64: "a1" in every link read, with a2 and a3 known.
_BING = re.compile(r"a\d")


def _is_an_address(text: str) -> bool:
    return text.startswith(("http://", "https://"))


def _inside(href: str) -> str:
    """The address this one wraps, or "" where it wraps none."""
    if (found := _IN_THE_PATH.search(href)) is not None:
        return urllib.parse.unquote(found.group(1))
    try:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
    # not a failure: an address that cannot be read wraps nothing.
    except ValueError:
        return ""
    for name in _KEPT_IN:
        kept = (query.get(name) or [""])[0]
        if _is_an_address(kept):
            return kept
        if _BING.match(kept):
            packed = kept[2:]
            try:
                address = base64.urlsafe_b64decode(packed + "=" * (-len(packed) % 4)).decode("utf-8")
            # not a failure: a parameter of the page's own that happens to begin this way.
            except (binascii.Error, UnicodeDecodeError, ValueError):
                continue
            if _is_an_address(address):
                return address
    return ""


def where_a_link_goes(href: str) -> str:
    """The address at the end of a result's link; the link itself where nothing is wrapped in it."""
    address = html.unescape(str(href or "").strip())
    if address.startswith("//"):
        address = "https:" + address
    # What is wrapped is shorter than what wraps it, so this ends.
    while (inner := _inside(address)) and len(inner) < len(address):
        address = inner
    return address
