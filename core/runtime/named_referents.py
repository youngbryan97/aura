"""Resolve exact recorded labels without ranking unrelated candidates."""

import re
from collections.abc import Iterable, Mapping
from unicodedata import normalize


def name_key(value: str) -> str:
    """Normalize a recorded name and its textual mention in the same way."""
    return " ".join(normalize("NFKC", value).casefold().split())


def named_referents[T](text: str, labels: Mapping[T, Iterable[str]]) -> tuple[T, ...]:
    """Return each record named by a maximal, complete label in the text."""
    words = name_key(text)
    mentions = []
    for identity, names in labels.items():
        for name in {name_key(name) for name in names if name} - {""}:
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            mentions.extend((*match.span(), identity) for match in re.finditer(pattern, words))

    winners = {}
    furthest_end = -1
    previous_span = None
    for start, end, identity in sorted(mentions, key=lambda row: (row[0], -row[1])):
        span = start, end
        if end > furthest_end or span == previous_span:
            winners[identity] = None
            furthest_end, previous_span = end, span
    return tuple(winners)
