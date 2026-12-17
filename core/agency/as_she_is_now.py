"""Her whole state at a moment, as numbers: every drive, budget, chemical, emotion and felt dimension of hers that can be
read, and each as how far it is from what is usual for her.

Bryan, 29 November 2026: "Not just frustration, boredom, or curiosity. Everything. She has a lot more emotions and drivers
than these (and they should all have a say. We cant drive her on 3 emotions)."

Read the same day from what she chooses by (``~/.aura/data/agency/what_she_does_next.json``): in all 97 choices of her own
time kept, every drive an act was weighed by read 0.0. The drives were read as ``drives[name].activation`` off an engine
that holds them as ``_drives``, and two of the four names asked for are not drives of that engine at all. Her state had no
say in anything she chose.

What says how she is, here, is what is unusual for her. A level of 0.6 means nothing until it is set beside what her
levels of it have been: so each dimension is kept as a mean and a spread over her readings, forgetting old readings at
the rate what she has learned of acts forgets old outcomes (KEEPS), and is told as how many spreads it is from her mean,
a whole one at the bar her readings by meaning share (STANDS_OUT). Until a dimension has as many readings as that bar
needs to be met at all, it is not yet known what is usual for her, and it says nothing.

Read together, her state is as unsure as any one thing known of an act: each of the n dimensions is a 1/sqrt(n) share of
it. So the more of her there is to read, the less any one part of it says before what came of her acts has shown what it
is worth.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.AsSheIsNow")

__all__ = [
    "HerUsual", "as_she_is_now", "get_her_usual", "read_current_state", "readings", "reset_for_test",
    "unlike_herself", "what_stands_out",
]

_RECOVERABLE = (AttributeError, KeyError, LookupError, OSError, RuntimeError, TypeError, ValueError)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _of_numbers(prefix: str, values: Mapping[str, Any] | None) -> dict[str, float]:
    out = {}
    for name, value in dict(values or {}).items():
        number = _finite(value)
        if number is not None and not isinstance(value, bool):
            out[f"{prefix}:{name}"] = number
    return out


def _drives(engine: Any) -> dict[str, float]:
    held = dict((engine.state() or {}).get("drives") or {})
    return {f"drive:{name}": float(one["activation"]) for name, one in held.items()
            if isinstance(one, Mapping) and _finite(one.get("activation")) is not None}


def _budgets(engine: Any) -> dict[str, float]:
    return _of_numbers("budget", engine.get_drive_vector())


def _homeostasis(engine: Any) -> dict[str, float]:
    return _of_numbers("homeostasis", engine.get_status())


def _affect(engine: Any) -> dict[str, float]:
    held = dict(engine.get_snapshot() or {})
    out = _of_numbers("emotion", held.get("emotions"))
    out.update(_of_numbers("affect", {k: held.get(k) for k in ("valence", "arousal", "engagement")}))
    out.update(_of_numbers("somatic", {k: v for k, v in dict(held.get("somatic_indices") or {}).items()
                                       if k != "classification"}))
    return out


def _chemicals(engine: Any) -> dict[str, float]:
    held = dict(engine.get_snapshot() or {})
    return {f"chemical:{name}": float(one["effective"]) for name, one in held.items()
            if isinstance(one, Mapping) and _finite(one.get("effective")) is not None}


def _felt(engine: Any) -> dict[str, float]:
    last = engine.last()
    if last is None:
        return {}
    return _of_numbers("felt", {k: getattr(last, k, None) for k in
                                ("valence", "arousal", "distress", "free_energy", "phi", "welfare_score", "coherence")})


def _substrate(engine: Any) -> dict[str, float]:
    held = dict(engine.get_substrate_affect() or {})
    # How old the reading is and how fast it is made say how it was read, not how she is.
    return _of_numbers("substrate", {k: held.get(k) for k in ("valence", "arousal", "dominance", "energy", "volatility",
                                                              "frustration", "curiosity", "focus")})


def _what_she_owes() -> dict[str, float]:
    """How much her integrity asks: of what she has taken on, the share that is not so yet, read off her record of what
    she was asked (core/understanding/requests_of_her.py). A request met counts as kept. One still to do counts by the
    share of its parts not met, or wholly where it has none yet. One set aside, held by the person, or taken away counts
    for neither. Nothing where she has taken nothing on.

    Until 9 December 2026 her integrity was a budget that ran down on a clock and came back when somebody met her
    warmly. At all 92 times she chose to go on with a work on 8 and 9 December it read 0.050 or 0.051, whatever she
    owed. Read off her record, it was 0.431 that evening: 44 requests held, 18 of them met."""
    from core.understanding.requests_of_her import MET, UNFINISHED, get_requests_of_her

    owed = []
    for request in get_requests_of_her().all():
        if request.removed_at or request.user_held:
            continue
        if request.stands == MET:
            owed.append(0.0)
        elif request.stands in UNFINISHED:
            parts = request.parts
            owed.append(sum(1 for part in parts if part.stands != MET) / len(parts) if parts else 1.0)
    return {"drive:integrity": sum(owed) / len(owed)} if owed else {}


#: Where each part of her state is held, and how it is read. A part that is not running is not read.
SOURCES: tuple[tuple[str, Callable[[Any], dict[str, float]]], ...] = (
    ("drive_integration", _drives),
    ("motivation_engine", _budgets),
    ("homeostasis", _homeostasis),
    ("affect_engine", _affect),
    ("neurochemical_system", _chemicals),
    ("unified_felt_state", _felt),
    ("liquid_substrate", _substrate),
)


def readings() -> dict[str, float]:
    """Every dimension of her state that can be read now, by name, as its engine holds it."""
    from core.container import ServiceContainer

    out: dict[str, float] = {}
    for key, read in SOURCES:
        engine = ServiceContainer.get(key, default=None)
        if engine is None:
            continue
        try:
            out.update(read(engine))
        except _RECOVERABLE as exc:
            record_degradation("as_she_is_now", exc, severity="debug", action=f"{key} is not read into her state this time")
    try:
        out.update(_what_she_owes())
    except _RECOVERABLE as exc:
        record_degradation("as_she_is_now", exc, severity="debug", action="what she owes is not read into her state this time")
    return out


class HerUsual:
    """What is usual for her, dimension by dimension: a mean and a spread over her readings, old ones counting for less.
    And how unlike herself she has been: the same, of how far her whole state was from usual."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = checked_lock("agency.as_she_is_now.usual")
        self._write_lock = checked_lock("agency.as_she_is_now.writer")
        self._held: dict[str, list[float]] = {}
        self._unlike: list[float] = []
        self._last: dict[str, float] = {}
        self._last_unlike = False
        self._loaded = path is not None and not Path(path).is_file()

    def _forgets(self) -> float:
        from core.agency.what_she_does_next import KEEPS

        return KEEPS

    def seen(self, now: Mapping[str, float]) -> dict[str, float]:
        """How far each dimension is from what is usual for her, before ``now`` is taken into what is usual: each in
        [-1, 1], a whole one at STANDS_OUT spreads. Only dimensions whose usual is known yet."""
        return self.observe(now)[0]

    def observe(self, now: Mapping[str, float]) -> tuple[dict[str, float], bool]:
        """Compare one observation with the state and overall distance histories."""
        from core.intent.capability_by_meaning import STANDS_OUT

        keeps = self._forgets()
        with self._lock:
            self._load()
            far: dict[str, float] = {}
            beyond: list[float] = []
            for name, value in now.items():
                mean, spread_sq, counted = self._held.get(name, (value, 0.0, 0.0))
                if counted >= STANDS_OUT ** 2 and spread_sq > 0.0:
                    raw = (value - mean) / math.sqrt(spread_sq) / STANDS_OUT
                    beyond.append(raw)
                    far[name] = max(-1.0, min(1.0, raw))
                # Exponentially forgetting mean and spread (West 1979, with weights decaying by KEEPS).
                weight = 1.0 - keeps if counted else 1.0
                moved = value - mean
                mean += weight * moved
                spread_sq = (1.0 - weight) * (spread_sq + weight * moved * moved)
                self._held[name] = [mean, spread_sq, keeps * counted + 1.0]
            # How unlike herself she is is read before any part is held to the bar, so that none is capped by it.
            unusual = False
            if beyond:
                distance = math.sqrt(sum(v * v for v in beyond) / len(beyond))
                before = self._unlike[-399:]
                if len(before) >= STANDS_OUT ** 2:
                    mean = sum(before) / len(before)
                    spread = math.sqrt(sum((value - mean) ** 2 for value in before) / len(before))
                    unusual = spread > 0.0 and (distance - mean) / spread >= STANDS_OUT
                self._unlike = [*before, distance]
            self._last = far.copy()
            self._last_unlike = unusual
        return far, unusual

    def unlike_herself(self) -> bool:
        """Whether her state, as a whole, is further from what is usual for her than it has been, by the bar her
        readings by meaning share: STANDS_OUT spreads above how far it usually is, among enough readings for that."""
        with self._lock:
            return self._last_unlike

    def what_stands_out(self, most: int) -> list[tuple[str, float]]:
        with self._lock:
            last = self._last
        return sorted(((name, value) for name, value in last.items() if value), key=lambda one: -abs(one[1]))[:most]

    def _where(self) -> Path:
        if self._path is None:
            from core.runtime.state_ownership import state_root

            self._path = state_root() / "data" / "agency" / "her_usual_state.json"
        return Path(self._path)

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._where()
        if not path.is_file():
            return
        try:
            kept = json.loads(path.read_text(encoding="utf-8"))
            self._held = {str(k): [float(x) for x in v][:3] for k, v in dict(kept.get("held") or {}).items() if len(v) >= 3}
            self._unlike = [float(x) for x in kept.get("unlike") or []][-400:]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            record_degradation("as_she_is_now", exc, severity="warning", action="what is usual for her begins again")

    def keep(self) -> None:
        """Write what is held. Not on the event loop."""
        from core.rebuilding.her_build_writes import governed

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("state history must be saved by a worker")

        with self._write_lock:
            with self._lock:
                self._load()
                kept = {
                    "held": {k: [round(x, 9) for x in v] for k, v in self._held.items()},
                    "unlike": [round(x, 6) for x in self._unlike],
                }
            path = self._where()
            governed("ensure_directory", path.parent, source="agency.as_she_is_now")
            governed("write_text", path, json.dumps(kept), source="agency.as_she_is_now")


_USUAL: HerUsual | None = None
_USUAL_LOCK = checked_lock("agency.as_she_is_now.singleton")


def get_her_usual() -> HerUsual:
    global _USUAL
    with _USUAL_LOCK:
        if _USUAL is None:
            _USUAL = HerUsual()
        return _USUAL


def as_she_is_now(*, keep: bool = True) -> dict[str, float]:
    """Her state now, as what an act is weighed by: each dimension's distance from her usual, as a 1/sqrt(n) share of
    the whole, named ``state:<dimension>``. Not on the event loop: it reads and keeps a file."""
    return read_current_state(keep=keep)[0]


def read_current_state(*, keep: bool = True) -> tuple[dict[str, float], bool]:
    """Return the weighted dimensions and unusual-state judgment from one observation."""
    usual = get_her_usual()
    far, unusual = usual.observe(readings())
    if keep:
        try:
            usual.keep()
        except _RECOVERABLE as exc:
            record_degradation("as_she_is_now", exc, severity="info", action="what is usual for her is not kept this time")
    if not far:
        return {}, unusual
    share = 1.0 / math.sqrt(len(far))
    return {f"state:{name}": round(value * share, 6) for name, value in far.items() if value}, unusual


def unlike_herself() -> bool:
    return get_her_usual().unlike_herself()


def what_stands_out(most: int = 6) -> list[tuple[str, float]]:
    """Of her state as last read, the dimensions furthest from what is usual for her, furthest first, each in [-1, 1]."""
    return get_her_usual().what_stands_out(most)


def reset_for_test() -> None:
    global _USUAL
    with _USUAL_LOCK:
        _USUAL = None
