"""Bounded FTS5 queries compiled from literal cues."""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager


def literal_fts_query(cue: str, *, max_chars: int = 1024, max_terms: int = 32) -> str:
    """Compile Unicode words as literals, including words that resemble FTS operators."""
    return fts_disjunction(literal_fts_terms(cue, max_chars=max_chars, max_terms=max_terms))


def literal_fts_terms(cue: str, *, max_chars: int = 1024, max_terms: int = 32) -> tuple[str, ...]:
    # Let the same tokenizer handle case in the query and in stored text.
    # Python's casefold changes the token boundaries for some Unicode names.
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFC", cue[:max_chars]))
    return tuple(dict.fromkeys(words))[:max_terms]


def fts_disjunction(terms: tuple[str, ...]) -> str:
    return " OR ".join('"' + word.replace('"', '""') + '"' for word in terms)


@contextmanager
def sqlite_read_budget(con: sqlite3.Connection, seconds: float) -> Iterator[None]:
    """Bound work on a reader-owned connection with a monotonic deadline."""
    deadline = time.monotonic() + seconds
    con.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        yield
    finally:
        con.set_progress_handler(None, 0)
