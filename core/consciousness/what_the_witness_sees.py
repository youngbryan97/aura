"""What a stretch of moments shows: what stayed, what came back, what changed.

The witness used to hand her model eight brief strings and ask it what keeps
returning and what has shifted. Those are questions about a record, and the
record answers them exactly. A label stayed if every moment carries it. It
came back if it was there, was gone, and was there again. It arrived if the
earlier half of the stretch never had it and the later half does, and it left
the other way round. A number rose if every later moment is above every
earlier one, and the chance of that ordering among exchangeable values,
1 in C(2k, k) for halves of k, is given with it rather than judged against a
bar.

Nothing here knows what a moment is about. The phenomenal reading below names
its fields; any other series of labelled moments can be read the same way.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import comb
from typing import Any

__all__ = [
    "AChange",
    "WhatTheWitnessSees",
    "what_a_series_shows",
    "what_the_witness_sees",
]


@dataclass(frozen=True, slots=True)
class AChange:
    """A number that moved the same way in every later moment."""

    field: str
    way: str  # "rose" or "fell"
    earlier: float
    later: float
    one_in: int  # how rarely exchangeable values fall in this order

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "way": self.way,
            "earlier": round(self.earlier, 3),
            "later": round(self.later, 3),
            "one_in": self.one_in,
        }


@dataclass(frozen=True, slots=True)
class WhatTheWitnessSees:
    moments: int
    seconds: float
    stayed: tuple[tuple[str, str], ...] = ()
    came_back: tuple[tuple[str, str, int], ...] = ()
    arrived: tuple[tuple[str, str], ...] = ()
    left: tuple[tuple[str, str], ...] = ()
    changed: tuple[AChange, ...] = ()

    @property
    def anything(self) -> bool:
        return self.moments >= 2

    def said(self) -> str:
        """The record in plain words, for her panel and her context."""
        if not self.anything:
            return ""
        minutes = self.seconds / 60.0
        span = f"{minutes:.0f} minutes" if minutes >= 1.5 else f"{self.seconds:.0f} seconds"
        parts = [f"Over {self.moments} moments in {span}."]
        if self.stayed:
            parts.append("Throughout: " + "; ".join(f"{f} {v}" for f, v in self.stayed) + ".")
        if self.came_back:
            parts.append(
                "Came back: "
                + "; ".join(
                    f"{f} {v} ({n} time{'s' if n != 1 else ''})" for f, v, n in self.came_back
                )
                + "."
            )
        if self.arrived:
            parts.append("Arrived: " + "; ".join(f"{f} {v}" for f, v in self.arrived) + ".")
        if self.left:
            parts.append("Left: " + "; ".join(f"{f} {v}" for f, v in self.left) + ".")
        for change in self.changed:
            parts.append(
                f"{change.field.capitalize()} {change.way} in every later moment, "
                f"{change.earlier:.2f} to {change.later:.2f} (1 in {change.one_in} by chance)."
            )
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "moments": self.moments,
            "seconds": round(self.seconds, 1),
            "stayed": [list(x) for x in self.stayed],
            "came_back": [list(x) for x in self.came_back],
            "arrived": [list(x) for x in self.arrived],
            "left": [list(x) for x in self.left],
            "changed": [c.to_dict() for c in self.changed],
        }


def _halves(n: int) -> tuple[range, range]:
    k = n // 2
    return range(0, k), range(n - k, n)


def what_a_series_shows(
    labels: Mapping[str, Sequence[Iterable[str]]],
    numbers: Mapping[str, Sequence[float | None]] | None = None,
    *,
    seconds: float = 0.0,
) -> WhatTheWitnessSees:
    """Read a series of moments, each with labels and numbers per field.

    ``labels[field][i]`` is the set of labels moment ``i`` carries in that
    field, and ``numbers[field][i]`` its value there, or None where it had
    none. Every field must have one entry per moment.
    """
    numbers = numbers or {}
    lengths = {len(v) for v in labels.values()} | {len(v) for v in numbers.values()}
    if len(lengths) > 1:
        raise ValueError(f"fields disagree on how many moments there are: {sorted(lengths)}")
    n = lengths.pop() if lengths else 0
    if n < 2:
        return WhatTheWitnessSees(moments=n, seconds=seconds)
    earlier, later = _halves(n)

    stayed: list[tuple[str, str]] = []
    came_back: list[tuple[str, str, int]] = []
    arrived: list[tuple[str, str]] = []
    left: list[tuple[str, str]] = []
    for field, series in labels.items():
        held = [frozenset(str(x) for x in each if str(x)) for each in series]
        seen_order: list[str] = []
        for each in held:
            for label in sorted(each):
                if label not in seen_order:
                    seen_order.append(label)
        for label in seen_order:
            present = [label in each for each in held]
            if all(present):
                stayed.append((field, label))
                continue
            returns = sum(
                1 for i in range(1, n) if present[i] and not present[i - 1] and any(present[:i])
            )
            if returns:
                came_back.append((field, label, returns))
            before = any(present[i] for i in earlier)
            after = any(present[i] for i in later)
            if after and not before:
                arrived.append((field, label))
            elif before and not after:
                left.append((field, label))

    changed: list[AChange] = []
    for field, series in numbers.items():
        first = [float(series[i]) for i in earlier if series[i] is not None]
        second = [float(series[i]) for i in later if series[i] is not None]
        if not first or not second:
            continue
        if min(second) > max(first):
            way = "rose"
        elif max(second) < min(first):
            way = "fell"
        else:
            continue
        changed.append(
            AChange(
                field=field,
                way=way,
                earlier=sum(first) / len(first),
                later=sum(second) / len(second),
                one_in=comb(len(first) + len(second), len(first)),
            )
        )

    came_back.sort(key=lambda x: -x[2])
    return WhatTheWitnessSees(
        moments=n,
        seconds=seconds,
        stayed=tuple(stayed),
        came_back=tuple(came_back),
        arrived=tuple(arrived),
        left=tuple(left),
        changed=tuple(changed),
    )


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def what_the_witness_sees(moments: Sequence[Any]) -> WhatTheWitnessSees:
    """The phenomenal reading: attention, its kind, tone, felt qualities and their numbers."""
    moments = list(moments)
    schemas = [getattr(m, "attention_schema", None) for m in moments]
    qualia = [list(getattr(m, "qualia", None) or []) for m in moments]

    def _floats(attribute: str) -> list[float | None]:
        return [
            _mean([float(getattr(q, attribute, 0.0) or 0.0) for q in each]) for each in qualia
        ]

    labels = {
        "attention on": [{str(getattr(s, "focal_object", "") or "")} for s in schemas],
        "kind of attention": [{str(getattr(s, "domain", "") or "")} for s in schemas],
        "tone": [{str(getattr(m, "emotional_tone", "") or "")} for m in moments],
        "felt as": [{str(getattr(q, "quality", "") or "") for q in each} for each in qualia],
    }
    numbers = {
        "attention": [
            float(getattr(s, "attention_intensity", 0.0) or 0.0) if s is not None else None
            for s in schemas
        ],
        "valence": _floats("valence"),
        "arousal": _floats("arousal"),
        "felt strength": _floats("intensity"),
        "pace of thought": [
            float(getattr(m, "substrate_velocity", 0.0) or 0.0) for m in moments
        ],
    }
    times = [float(getattr(m, "timestamp", 0.0) or 0.0) for m in moments]
    seconds = max(0.0, times[-1] - times[0]) if len(times) >= 2 else 0.0
    return what_a_series_shows(labels, numbers, seconds=seconds)
