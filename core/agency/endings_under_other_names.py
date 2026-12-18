"""An ending worked out under one account of a game's rules, read under another where what it rests on is the same.

An ending comes to what it does because of the board, how its own kinds go and what they may become, and how a side
with no move fares. It does not turn on what a kind is called, nor on how a kind goes that can never stand in it.
Kept under the whole account it was worked out in, an ending was lost with every change to any kind. MEASURED
18 December 2026 on a copy of her record: of 20 endings she had worked out, the one of a queen and a knight against a
lone royal was lost when her account of the pawn changed, and four worked out apart could not be read at all, for they
call the kinds by letters and her record by the numbers of their looks.

The counts and repeats that draw a game are left out of what is compared. Working an ending out back from its ends
reads neither, and whoever reads a value asks the rules in hand about both (``checked_decisive_value``).
"""
from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from core.cognition.the_same_under_other_names import Named, renamed, renamings

__all__ = ["as_named_here", "kept_under_this_account"]

Piece = tuple[int, str]
#: What the account of a game says that no value of an ending is worked out from.
_NOT_WORKED_FROM = frozenset({"count_to_draw", "repeats_to_draw", "start_count"})


def _reached(kinds: Mapping[str, Mapping[str, Any]], letters: frozenset[str]) -> frozenset[str]:
    """``letters`` with every kind a piece of them may come to be."""
    found, waiting = set(letters), list(letters)
    while waiting:
        more = set(kinds.get(waiting.pop(), {}).get("becomes", ())) - found
        found |= more
        waiting.extend(more)
    return frozenset(found)


def _what_they_are(account: Mapping[str, Any], letters: frozenset[str], *, partners: bool) -> tuple[dict, dict]:
    """Each kind of ``letters`` with all the account says of it, and all it says of the game. What it says under a
    name not read here is compared as it stands, so that a rule added to the account later is never passed over.
    With ``partners``, the kind a royal crosses with, where it can stand in the ending; where it cannot, no crossing
    can be made there."""
    kinds = {str(kind["letter"]): kind for kind in account["kinds"]}
    homes: dict[str, set[tuple[int, int]]] = {}
    for side, letter, row in account["unmoved_home_rows"]:
        homes.setdefault(str(letter), set()).add((int(side), int(row)))
    things = {}
    for letter in letters:
        kind = kinds[letter]
        crosses = kind["crosses_with"]
        things[letter] = {
            "ways": frozenset((tuple(offset), *sorted((key, value) for key, value in step.items() if key != "offsets"))
                              for step in kind["steps"] for offset in step["offsets"]),
            # A kind the account names and does not describe is no kind of these: nothing is known of it.
            "becomes": frozenset(Named(other) if other in letters else ("not described", other)
                                 for other in kind["becomes"]),
            "crosses_with": Named(crosses) if partners and crosses in letters else None,
            "homes": frozenset(homes.get(letter, ())),
            "rest": {key: value for key, value in kind.items()
                     if key not in ("letter", "steps", "becomes", "crosses_with")},
        }
    game = {key: value for key, value in account.items()
            if key not in _NOT_WORKED_FROM and key not in ("kinds", "unmoved_home_rows")}
    return things, game


@lru_cache(maxsize=256)
def as_named_here(worked_under: str, pieces: tuple[Piece, ...], here: str) -> tuple[tuple[Piece, ...], ...]:
    """``pieces``, an ending worked out under the account ``worked_under``, as the account ``here`` names them, each
    in the order the ending names its placements by: one for every way its kinds are kinds here. Empty where the
    board, the game or any kind that can stand in the ending goes otherwise here."""
    account, held = json.loads(worked_under), json.loads(here)
    letters = _reached({str(k["letter"]): k for k in account["kinds"]}, frozenset(kind for _side, kind in pieces))
    if not letters <= {str(kind["letter"]) for kind in account["kinds"]}:
        return ()
    theirs, their_game = _what_they_are(account, letters, partners=False)
    hers, her_game = _what_they_are(held, frozenset(str(kind["letter"]) for kind in held["kinds"]), partners=False)
    if their_game != her_game:
        return ()
    return tuple(_same_where_all_holds(account, held, letters, pieces, renamings(theirs, hers)))


def _same_where_all_holds(account: Mapping[str, Any], held: Mapping[str, Any], letters: frozenset[str],
                          pieces: tuple[Piece, ...], ways: Iterator[dict[str, str]]) -> Iterator[tuple[Piece, ...]]:
    """The pieces under each renaming that also holds of the crossings: which of them can be made depends on what
    stands in the ending, and so is known only once the kinds are."""
    theirs, _game = _what_they_are(account, letters, partners=True)
    for names in ways:
        hers, _game = _what_they_are(held, frozenset(names.values()), partners=True)
        if {names[letter]: renamed(said, names) for letter, said in theirs.items()} == hers:
            yield tuple((side, names[kind]) for side, kind in pieces)


def kept_under_this_account(endings: Mapping[tuple[Piece, ...], Any], family: Any) -> dict[tuple[Piece, ...], Any]:
    """Her ``endings`` as they are read back, each that rests on nothing her account of the rules has changed since
    held under the account she has now. One whose rules did change, or that was kept without the account it was worked
    out under, is as it was, and its own check refuses it (``_stands``)."""
    from core.agency.searching_by_kind import _compiled, described
    from core.agency.what_a_small_ending_comes_to import _stands, rules_of_the_ending

    here, engine = described(family), _compiled()
    out = {}
    for pieces, ending in endings.items():
        out[pieces] = ending
        compact = ending.compact_buffer()
        under = compact.compact_rules() if compact is not None else ending.worked_under
        if (ending.paged_values is not None or not under or _stands(ending, family) is not None
                or not ending.complete or pieces not in as_named_here(under, pieces, here)):
            continue
        values = ending.values
        if compact is not None:
            layout = {"distinct": True} if getattr(compact, "compact_schema", lambda: "")() == "distinct-geometry-v2" else {}
            values = np.frombuffer(engine.restore_compact_ending(
                here, list(pieces), np.ascontiguousarray(values, dtype="<i2").tobytes(), **layout), dtype="<i2")
        out[pieces] = replace(ending, values=values, rules=rules_of_the_ending(family, pieces), worked_under=here)
    return out
