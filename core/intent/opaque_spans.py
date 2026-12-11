"""Parts of a message that are addresses, not words.

A path, a URL, a UUID and a long hyphenated identifier are opaque: they name
something, and the characters inside them do not mean what they would mean in
a sentence. Reading intent out of them produces confident nonsense.

Twice on 2026-08-19:

* "there's a python project at /private/tmp/claude-501/-Users-bryan--aura-
  live-source/7a6cdc9e-da7f-47f7-8c38-.../ledger ... work out why" was
  answered "30." — the arithmetic matcher found "7-8" inside the UUID
  `47f7-8c38` and "work out" satisfied its intent gate.
* The same path routed a request to debug a Python file into the
  browser-dialogue skill for talking to another AI, because the directory is
  called `claude-501`.

Both matchers were correct about the strings they saw. What neither could see
is that those characters were part of an address the person pasted, not
something they said. Stripping the opaque spans first gives every matcher the
sentence the person actually wrote.

Deliberately conservative: it removes spans that are unambiguously addresses,
because a matcher that loses a real word is worse than one that keeps a stray
identifier.
"""

from __future__ import annotations

import re

from core.utils.opaque_addresses import OPAQUE_SPAN_RE

__all__ = [
    "OPAQUE_SPAN_RE",
    "first_named_url",
    "named_web_addresses",
    "without_absolute_paths",
    "without_opaque_spans",
    "without_web_addresses",
]

#: A URL somebody typed. Trailing punctuation ends the sentence, not the
#: address, and a closing bracket belongs to whatever opened it.
NAMED_URL_RE = re.compile(r"""https?://[^\s<>"'`‘’“”\]})]+""", re.IGNORECASE)


def named_web_addresses(text: object) -> tuple[str, ...]:
    """Read each named address once and preserve explicitly delimited literals."""
    source = str(text or "")
    delimiters = {'"': '"', "'": "'", "`": "`", "‘": "’", "“": "”", "<": ">"}
    addresses = {}
    for match in NAMED_URL_RE.finditer(source):
        address = match.group()
        before = source[match.start() - 1] if match.start() else ""
        after = source[match.end():match.end() + 1]
        if not after or delimiters.get(before) != after:
            address = address.rstrip(".,;:!?")
        addresses.setdefault(address, None)
    return tuple(addresses)


def first_named_url(text: object) -> str:
    """The first http(s) URL the person named, or empty.

    A named address is the opposite of an opaque span: the rest of the
    sentence should ignore it, and one caller needs exactly it.
    """
    return next(iter(named_web_addresses(text)), "")

#: A web address: a scheme that is reached over the network, or a bare www.
_WEB_ADDRESS_RE = re.compile(r"\b(?:https?|ftp)://\S+|\bwww\.\S+", re.IGNORECASE)


def without_web_addresses(text: object) -> str:
    """The message with its web addresses removed, for readers of file names.

    LIVE 2026-10-03: a Wikipedia link was read as the path "//en.wikipedia.org"
    by the file reader and as the file "en.wikipedia" by capability
    selection, so a turn that had already read the page was handed a file
    tool and spent 74 seconds in it. A host name has a dot in it, and a dot
    is what file-name patterns look for.
    """
    return _WEB_ADDRESS_RE.sub(" ", str(text or ""))


#: A path from the root or the home directory. Unlike a relative path, which
#: shares its shape with "24/7" and "AC/DC", nobody says one as words.
_ABSOLUTE_PATH_RE = re.compile(r"(?<![\w])~?/[\w.\-~]+(?:/[\w.\-~]+)+/?")


def without_absolute_paths(text: object) -> str:
    """The message with its absolute file paths replaced by spaces."""
    return _ABSOLUTE_PATH_RE.sub(" ", str(text or ""))


def without_opaque_spans(text: object, *, replacement: str = " ") -> str:
    """The message with its addresses removed.

    The replacement is a space rather than nothing, so words either side of a
    stripped path do not fuse into one that was never written. A preposition
    left with no object once its address is gone ("at", "in") goes too.
    """
    body = str(text or "")
    if not body:
        return ""
    pieces: list[str] = []
    gaps: list[int] = []
    at = 0
    for match in OPAQUE_SPAN_RE.finditer(body):
        pieces.append(body[at:match.start()])
        gaps.append(sum(len(p) for p in pieces))
        pieces.append(replacement)
        at = match.end()
    if not gaps:
        return body
    pieces.append(body[at:])
    stripped = "".join(pieces)
    # The word that only introduced an address goes with it. LIVE 19 November 2026, once her encoder was warm: "how
    # are you doing? at /private/tmp/..." was read without the path as "how are you doing? at", and the reader of what
    # a question is about could no longer place it as about her.
    try:
        from core.language.english_grammar import prepositions_left_without_object

        dangling = prepositions_left_without_object(stripped, tuple(gaps))
    except ImportError:
        dangling = []  # not a failure: no parser here, and the sentence keeps the word as it did before
    for start, end in reversed(dangling):
        stripped = stripped[:start] + replacement + stripped[end:]
    return stripped
