"""The times she has been asked never to read again, and whether what was kept at a time may be read.

They are kept in her state (self/not_to_be_read.json), each as from and until. Anything of hers that reads back what was
said asks here before it reads, so that what was said then is never taken up, and not taken up and then dropped.

Where the record is there and cannot be told, nothing may be read. One reader had this rule until 30 November 2026. It
took a record it could not read for one with nothing in it, and left out any time in it that it could not make out. So
with the record damaged, all of it could be read. It also read every message and dropped those afterwards.

Where any time is kept, something whose own time is not known may not be read either, since it may be from one of them.
"""
from __future__ import annotations

import json
import math

__all__ = [
    "CannotTellError", "in_a_time_not_to_be_read", "may_be_read", "may_be_read_during",
    "may_read_exchange", "readable_suffix_start", "times_not_to_be_read",
]


class CannotTellError(RuntimeError):
    """What she has been asked never to read again is kept, and cannot be told."""


def times_not_to_be_read() -> tuple[tuple[float, float], ...]:
    """Each time, from and until; none where she has been asked for none. Raises where that cannot be told."""
    from core.runtime.state_ownership import state_root

    path = state_root() / "self" / "not_to_be_read.json"
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
    # not a failure: no such record is none asked for. Anything else that keeps it from being read is one.
    except FileNotFoundError:
        return ()
    except (OSError, ValueError) as exc:
        raise CannotTellError(f"the record is there and could not be read: {type(exc).__name__}") from exc
    if not isinstance(kept, list):
        raise CannotTellError("the record is there and is not a list of times")
    times = []
    for one in kept:
        try:
            start, until = float(one["from"]), float(one["until"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CannotTellError("a time in the record cannot be made out") from exc
        if not (math.isfinite(start) and math.isfinite(until) and start < until):
            raise CannotTellError("a time in the record does not run from one moment to a later one")
        times.append((start, until))
    return tuple(times)


def may_be_read(at: float | None) -> bool:
    """Whether something from ``at``, in seconds since the epoch, or None where that is not known, may be read."""
    try:
        times = times_not_to_be_read()
    # not a failure: what cannot be told is not read.
    except CannotTellError:
        return False
    return may_be_read_during(at, times)


def may_be_read_during(at: float | None, times: tuple[tuple[float, float], ...]) -> bool:
    """Apply one captured read policy to every candidate in the same recall."""
    if not times:
        return True
    if at is None or not math.isfinite(at) or at <= 0.0:
        return False
    return not any(start <= at < until for start, until in times)


def readable_suffix_start(before: float, times: tuple[tuple[float, float], ...]) -> float | None:
    """Return where a contiguous read can begin, or a future start when no suffix is readable yet."""
    return max((end for start, end in times if start < before), default=None)


def may_read_exchange(asked: float | None, answered: float | None, times: tuple[tuple[float, float], ...]) -> bool:
    """A linked reply cannot carry an exchange across a withheld period."""
    if not times:
        return True
    return (
        isinstance(asked, (int, float)) and isinstance(answered, (int, float))
        and may_be_read_during(asked, times) and may_be_read_during(answered, times)
        and not any(start <= answered and asked < end for start, end in times)
    )


def in_a_time_not_to_be_read(
    column: str, *, times: tuple[tuple[float, float], ...] | None = None,
) -> tuple[str, list[float]]:
    """An SQL condition true of each row that may not be read, by the time in ``column``, and its values: for a query to
    leave out what those rows hold. ``column`` is the caller's own. Raises where the times cannot be told."""
    if times is None:
        times = times_not_to_be_read()
    if not times:
        return "0", []
    within = " OR ".join(f"({column} >= ? AND {column} < ?)" for _ in times)
    return (f"({column} IS NULL OR typeof({column}) NOT IN ('real', 'integer') OR {column} <= 0 OR {within})",
            [moment for time in times for moment in time])
