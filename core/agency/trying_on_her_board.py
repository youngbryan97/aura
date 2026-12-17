"""An idea about a kind on one of her boards, tried by what the board shows after it (F26).

Her library tries an idea about what she knows (``in_her_library`` in core/agency/what_she_imagines.py). A board has
no library, so what her learner had seen on the board is kept with the idea as it is kept (``board_then``). Once she
has played and kept the board again, each thing the idea says the kind could do is ranked against everything else any
kind there could do and had not been shown, by whether it has been shown since (``shown_since``). Until then nothing
is known. The board is read by the reader her imagining reads boards with, which is handed in, so this module needs
nothing of hers but her kept worlds.
"""
from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from core.runtime.what_is_not_to_be_read import may_be_read_during

#: What a board's kinds were seen to do, each as (kind, relation, target).
Shown = set[tuple[str, str, str]]


def _kept_at(world: str) -> float | None:
    from core.runtime.what_she_learned import _kept_in

    try:
        return (_kept_in() / f"{world}.json").stat().st_mtime
    except OSError:
        return None


def board_then(held: Any, spark: tuple[str, str]) -> dict[str, Any]:
    """What her learner had seen on the spark's board as the idea was kept: when the board's record was kept, and each
    thing each kind on it was seen to do. A board is tried by what it shows after, so this is what after is from."""
    world = spark[1].partition("/")[0]
    on_it = [e for name, e in held.elements.items() if name[0] == "board" and e.key.partition("/")[0] == world]
    return {"at": max((float(e.came_from[2]) for e in on_it), default=0.0),
            "seen": sorted([e.key, rel, target] for e in on_it for rel, target in e.links)}


def can_be_tried(kept: Mapping[str, Any], times: tuple[tuple[float, float], ...]) -> bool:
    """Whether what her board held when the idea was kept is known, and the board is still kept and may be read."""
    at = _kept_at(str(kept["spark"][1]).partition("/")[0])
    return bool((kept.get("then") or {}).get("seen")) and at is not None and may_be_read_during(at, times)


def tried(kept: Mapping[str, Any], times: tuple[tuple[float, float], ...], budget_s: float, rng: random.Random, *,
          read_board: Callable[[str, float], Iterable[Any]]) -> dict[str, Any]:
    """Whether her board has since shown the spark's kind doing what the idea says it could. The board must have been
    played and kept again since the idea, or nothing is known."""
    world = str(kept["spark"][1]).partition("/")[0]
    then = kept.get("then") or {}
    at = _kept_at(world)
    if at is None:
        return {"unknown": "her board is no longer kept"}
    if not may_be_read_during(at, times):
        return {"unknown": "her board was last kept in a time not to be read"}
    if at <= float(then.get("at", 0.0)):
        return {"unknown": "her board has not been kept again since the idea"}
    seen_then = {tuple(map(str, link)) for link in then.get("seen", ())}
    seen_now = {(e.key, rel, target) for e in read_board(world, at) for rel, target in e.links}
    spark = str(kept["spark"][1])
    return shown_since({(spark, str(rel), str(target)) for rel, target in kept.get("proposes", ())},
                       seen_then, seen_now)


def shown_since(proposed: Shown, seen_then: Shown, seen_now: Shown) -> dict[str, Any]:
    """How far up what a board has shown since the proposed things come, against everything else any kind on it could
    do and had not been shown to do: each proposed thing is ranked against all of those by whether it has been shown
    since, ties counting half. Above the middle, the idea did better than chance."""
    kinds = {kind for kind, _, _ in seen_then | seen_now}
    ways = {(rel, target) for _, rel, target in seen_then}
    proposed = proposed - seen_then
    if not proposed:
        return {"unknown": "the board had shown all the idea proposes before it"}
    others = {(kind, rel, target) for kind in kinds for rel, target in ways} - seen_then - proposed
    if not others:
        return {"unknown": "nothing else on the board was left unseen to count against it"}
    shown = sum(other in seen_now for other in others)
    rank = {f"{rel}: {target}": ((len(others) - shown) + 0.5 * shown if (kind, rel, target) in seen_now
                                 else 0.5 * (len(others) - shown)) / len(others)
            for kind, rel, target in proposed}
    mean = sum(rank.values()) / len(rank)
    return {"rank": mean, "borne out": mean > 0.5, "each": rank, "against": len(others)}
