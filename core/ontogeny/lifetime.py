"""Advancing the lifetime state on every cognitive cycle, not only on retrievals.

The reservoir in `core/ontogeny/state.py` is meant to be the state that carries
her whole life forward. Until now it only stepped inside
`OntogenyCore.consider`, which the runtime calls at one place: choosing how wide
to cast a memory retrieval. A state that advances only when memory is queried
is a retrieval-history state wearing the name of a developmental one, and a
day of conversation with no retrieval left it exactly where it started.

So this advances it once per cognitive cycle on the current core features, and
publishes what it senses — how unlike her ordinary life this moment is, and how
far the step moved her. Those two numbers are the only thing a developmental
state can honestly offer a moment, and they were being computed and thrown
away.

Advancing a state is not the same as letting it decide. Nothing here changes a
choice. What reads the reading is a separate question, answered at the reading
site and gated the way every other ontogenetic authority is gated.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from core.ontogeny.features import FeatureSchema
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

if TYPE_CHECKING:
    from core.ontogeny.state import FeatureObservation

__all__ = [
    "LIFETIME", "LIFETIME_SCHEMA", "SETTLED_AFFECT_SCHEMA", "advance",
    "affect_history_grounding", "last_reading", "measure_settled_affect", "reset_for_test",
    "settled_affect_observation", "state",
]

logger = logging.getLogger("Aura.Ontogeny.Lifetime")

LIFETIME = "lifetime_state"

#: What the lifetime state is advanced on. Deliberately coarse and stable: one
#: number per cognitive domain rather than every field of each, because the
#: reservoir's width is fixed for the life of the state and a schema that grows
#: with the codebase would reincarnate her every time a field was added.
LIFETIME_SCHEMA = FeatureSchema(
    control_point=LIFETIME,
    version=1,
    names=(
        "perception",
        "interoception",
        "affect_valence",
        "affect_arousal",
        "workspace",
        "cognition",
        "self_state",
        "memory",
        "world",
        "deliberation",
    ),
    sources={
        "perception": "AuraState.world.recent_percepts",
        "interoception": "AuraState.soma.exertion",
        "affect_valence": "AuraState.affect.valence",
        "affect_arousal": "AuraState.affect.arousal",
        "workspace": "AuraState.cognition.conversation_energy",
        "cognition": "AuraState.phi",
        "self_state": "AuraState.identity.stability",
        "memory": "AuraState.cognition.working_memory",
        "world": "AuraState.world.facts",
        "deliberation": "AuraState.cognition.active_goals",
    },
)

SETTLED_AFFECT_SCHEMA = FeatureSchema(
    control_point="affect.phase_settled",
    names=("valence", "arousal", "curiosity", "engagement"),
    sources={name: f"AuraState.affect.{name}" for name in ("valence", "arousal", "curiosity", "engagement")},
)

_lock = checked_lock("core.ontogeny.lifetime._lock")
_last: Any = None


def advance(features: Mapping[str, float]) -> Any:
    """Step her lifetime state on this moment. Returns the reading, or None.

    Total: a reservoir that will not step is a degradation, never an exception
    into a cognitive phase.
    """
    global _last
    try:
        from core.ontogeny.service import get_ontogeny

        reading = get_ontogeny().advance(LIFETIME_SCHEMA, features)
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
        record_degradation(
            "ontogeny_lifetime",
            exc,
            severity="warning",
            action="the lifetime state did not advance on this cycle",
        )
        return None
    with _lock:
        _last = reading
    return reading


def state() -> Any:
    """The reservoir itself, for anything that has to read or restore it.

    One object, shared with every control point, because it is her state and
    not a per-subsystem scratchpad. A caller that forks a run has to carry it
    across the fork or the two arms will share a lifetime.
    """
    try:
        from core.ontogeny.service import get_ontogeny

        return get_ontogeny()._state_for(LIFETIME_SCHEMA)
    except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        record_degradation(
            "ontogeny_lifetime", exc, severity="debug", action="lifetime state unavailable"
        )
        return None


def last_reading() -> Any:
    """The most recent step, or None if the state has not advanced yet."""
    with _lock:
        return _last


def measure_settled_affect(features: Mapping[str, float]) -> FeatureObservation | None:
    """Record the affect left by the phase for downstream cognition."""
    try:
        reservoir = state()
        if reservoir is None:
            return None
        return reservoir.measure(SETTLED_AFFECT_SCHEMA.vector(features))
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("ontogeny_lifetime", exc, action="could not compare settled affect")
        return None


def settled_affect_observation() -> FeatureObservation | None:
    """The latest settled-affect readout and its same-schema historical baseline."""
    from core.ontogeny.service import peek_lifetime_state

    reservoir = peek_lifetime_state()
    return reservoir.latest_measurement(SETTLED_AFFECT_SCHEMA) if reservoir is not None else None


def affect_history_grounding(*, now: float | None = None) -> str:
    """One comparison of observed affect with readings in the same schema."""
    reading = settled_affect_observation()
    if reading is None:
        return ""
    reference = time.time() if now is None else now
    age = reference - reading.sampled_at
    if not math.isfinite(age) or reading.sampled_at <= 0 or age < 0:
        return ""
    terms = []
    for component in reading.comparisons:
        # Keep the difference consistent with both operands at the precision
        # exposed to conversation. The stored observation keeps full precision.
        difference = float(f"{component.observed:.3f}") - float(f"{component.earlier_mean:.3f}")
        spread = component.earlier_standard_deviation
        samples = component.earlier_samples
        sample_label = "sample" if samples == 1 else "samples"
        terms.append(
            f"{component.name} {component.observed:+.3f}, earlier mean {component.earlier_mean:+.3f} "
            f"over {samples:,} {sample_label}, difference {difference:+z.3f}"
            + (f", earlier standard deviation {spread:.3f}" if spread is not None else "")
        )
    if not terms:
        return ""
    return f"Functional affect measured {age:.0f}s ago, compared with earlier observations. " + ". ".join(terms) + "."


def reset_for_test() -> None:
    global _last
    with _lock:
        _last = None
