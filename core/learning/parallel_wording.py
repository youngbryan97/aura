"""Recover a speaker's notation from overlapping accounts without row pairing."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from core.learning.paired_wording import LearnedWording, _parts, _reading, learn_wording


@dataclass(frozen=True, slots=True)
class Alignment:
    wording: LearnedWording
    # Pairs are (index in the independent observations, index in the shorthand).
    # The last match is reserved for falsification, never used to choose roles.
    matches: tuple[tuple[int, int], ...]
    observations: tuple[tuple[str, ...], ...]


def _names(words: str, known: frozenset[str]) -> tuple[str, ...]:
    found = []
    for token in _parts(words, known):
        if token[0] in {'"', '“'} or token in known:
            _, label = _reading(token)
            if label not in known:
                raise ValueError("The shorthand contains an unidentified name.")
            found.append(label)
    return tuple(found)


def shared_records[Value: (str, int)](
    reference: Sequence[tuple[Value, ...]], records: Sequence[tuple[Value, ...]],
) -> tuple[tuple[int, int], ...]:
    """Pair rows by exact multiset, without consulting the position of any role."""
    key_to_index = {}
    for index, row in enumerate(reference):
        key = tuple(sorted(row))
        if key in key_to_index and row != reference[key_to_index[key]]:
            raise ValueError("Two observations have indistinguishable labels.")
        key_to_index.setdefault(key, index)
    matched = {}
    for index, row in enumerate(records):
        source = key_to_index.get(tuple(sorted(row)))
        if source is not None:
            if source in matched:
                raise ValueError("A repeated record cannot supply independent evidence.")
            matched[source] = index
    return tuple(sorted(matched.items()))


def align_observations(
    domains: Mapping[str, Collection[str]], reference: Sequence[tuple[str, ...]], shorthand: Sequence[str],
) -> Alignment:
    """Find the common events by unordered label multisets, then learn their order.

    The references predate this inference. No reconstructed observation can
    serve as a witness for a later one. Alignment uses neither an objective
    nor knowledge of which reconstruction would solve it.
    """
    roles = tuple(domains)
    if (not 1 <= len(roles) <= 16 or not 3 <= len(reference) <= 48 or not 3 <= len(shorthand) <= 48
            or any(not 1 <= len(domain) <= 256 for domain in domains.values())):
        raise ValueError("The two accounts need bounded, independent observations.")
    known = frozenset(item for domain in domains.values() for item in domain)
    for event in reference:
        if len(event) != len(roles) or any(v not in domains[r] for r, v in zip(roles, event, strict=True)):
            raise ValueError("An independent observation does not fit its declared roles.")
    records = []
    for words in shorthand:
        labels = _names(words, known)
        if len(labels) != len(roles):
            raise ValueError("Each record must identify all roles without additional names.")
        records.append(labels)
    # Reserve the last independently reported overlap, even if it appears
    # early in the other document. Never try another split on a failed check.
    matches = shared_records(reference, records)
    wording = learn_wording(roles, [(reference[i], shorthand[j]) for i, j in matches], names=known)
    wording.require_asserted()
    rows = []
    for words in shorthand:
        observation = wording.read(words)
        if any(observation[role] not in domains[role] for role in roles):
            raise ValueError("The reading puts a label outside its observed domain.")
        rows.append(tuple(observation[role] for role in roles))
    return Alignment(wording, matches, tuple(rows))
