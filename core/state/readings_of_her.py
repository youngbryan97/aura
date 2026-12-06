"""How she is, said in words for her attention: the readings of her own state that bid for it.

Each is written here and read back here, from one pattern. A reading is what something is like, and nothing can be done that
makes it so, so it is never a goal. 24 November 2026, eleven of the fifty three goals her record held as under way were
readings from weeks before ("Affective state: dread (arousal=0.91)", "Drive alert: social is depleted (95% urgency)"), each
counted as work she owed and offered to her as something to choose.
"""
from __future__ import annotations

import re
import string
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

__all__ = [
    "DriveReserve", "affect_reading", "body_reading", "drive_reading", "is_a_reading_of_her", "read_reading", "surge_reading",
    "surprise_reading",
]

_DRIVE = "Drive alert: {drive} is depleted ({urgency:.0%} urgency)"
_AFFECT = "Affective state: {emotion} (arousal={arousal:.2f})"
_BODY = "Body integrity alert: {integrity:.1f}% (heat={heat:.1f}°)"
_SURPRISE = "Prediction surprise in {what} (err={surprise:.2f})"
_SURGE = "Phenomenal surge: qualia intensity ||q||={norm:.2f}"
#: As it was written until October 2026.
_SURGE_BEFORE = "Phenomenal Surge: High qualia intensity (||q||={norm:.2f})"


def _as_read(pattern: str, *, named: bool = False) -> str:
    """The pattern with each slot open: a number where it is written as one, and words where it is not."""
    return "".join(
        re.escape(before)
        + (
            ""
            if name is None
            else (f"(?P<{name}>" if named else "(?:") + (r"-?\d+(?:\.\d+)?%?" if spec else r".{1,80}?") + ")"
        )
        for before, name, spec, _conversion in string.Formatter().parse(pattern)
    )


_READ = re.compile("^(?:" + "|".join(_as_read(p) for p in (_DRIVE, _AFFECT, _BODY, _SURPRISE, _SURGE, _SURGE_BEFORE)) + r")\.?$", re.IGNORECASE)
#: Each reading by what it is of, so one can be read back into its parts.
_KINDS = (("drive", _DRIVE), ("affect", _AFFECT), ("body", _BODY), ("surprise", _SURPRISE), ("surge", _SURGE), ("surge", _SURGE_BEFORE))
_READ_EACH = tuple((kind, re.compile("^" + _as_read(p, named=True) + r"\.?$", re.IGNORECASE)) for kind, p in _KINDS)


@dataclass(frozen=True, slots=True)
class DriveReserve:
    """A measured budget and its denominator from the same state."""

    name: str
    level: float
    capacity: float

    @classmethod
    def from_budget(cls, name: str, budget: object) -> DriveReserve | None:
        if not isinstance(budget, Mapping):
            return None
        try:
            level = float(budget["level"])
            capacity = float(budget["capacity"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if not name or not isfinite(level) or not isfinite(capacity) or not 0 <= level <= capacity or capacity == 0:
            return None
        return cls(name, level, capacity)

    @property
    def filled(self) -> float:
        return self.level / self.capacity

    @property
    def unmet(self) -> float:
        return 1.0 - self.filled

    def reading(self) -> dict[str, float]:
        return {"level": self.level, "capacity": self.capacity, "percent": 100 * self.filled}

    def attention_report(self) -> str:
        return (
            f"Aura’s {self.name.replace('_', ' ')} reserve drew her attention. "
            f"The budget held {self.level:.4g} of {self.capacity:.4g}."
        )


def drive_reading(drive: str, urgency: float) -> str:
    return _DRIVE.format(drive=drive, urgency=float(urgency))


def affect_reading(emotion: str, arousal: float) -> str:
    return _AFFECT.format(emotion=emotion, arousal=float(arousal))


def body_reading(integrity: float, heat: float) -> str:
    return _BODY.format(integrity=float(integrity), heat=float(heat))


def surprise_reading(what: str, surprise: float) -> str:
    return _SURPRISE.format(what=what, surprise=float(surprise))


def surge_reading(norm: float) -> str:
    return _SURGE.format(norm=float(norm))


def is_a_reading_of_her(words: object) -> bool:
    """Whether these words are one of the readings above, so a state she was in and nothing to be done."""
    return bool(_READ.match(" ".join(str(words or "").split())))


def read_reading(words: object) -> tuple[str, dict[str, str]] | None:
    """Which reading these words are and what each of its slots said, or None when they are not one of the readings."""
    text = " ".join(str(words or "").split())
    for kind, pattern in _READ_EACH:
        found = pattern.match(text)
        if found:
            return kind, {name: value for name, value in found.groupdict().items() if value is not None}
    return None
