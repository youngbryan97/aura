from __future__ import annotations

import time
from contextvars import ContextVar
from typing import Any

from core.runtime import background_policy

# Shared hard bound for a caller-admitted user-facing completion. Compact and
# background lanes apply smaller policy limits; this ceiling exists so every
# foreground owner agrees on the same maximum rather than shortening another
# layer's measured deadline.
USER_FACING_COMPLETION_DEADLINE_MAX_S = 480.0

#: The longest wait an asker may declare. At 16 tokens a second, her cortex's rate on this machine (LIVE 21 December
#: 2026), it is time for more than the 32,768 tokens her measured window holds.
LONGEST_DECLARED_WAIT_S = 3600.0

#: How long the asker of the turn in hand said they will wait, where they said it, and when their wait began.
_THE_ASKER_WAITS: ContextVar[tuple[float, float] | None] = ContextVar("aura_the_asker_waits", default=None)


def the_asker_will_wait(seconds: Any) -> None:
    """Record how long this turn's asker will wait. None leaves the turn the time any turn has."""
    _THE_ASKER_WAITS.set(None if seconds is None else (min(float(seconds), LONGEST_DECLARED_WAIT_S), time.monotonic()))


def how_long_the_asker_waits() -> float | None:
    """What this turn's asker said they will wait, or None where they said nothing."""
    held = _THE_ASKER_WAITS.get()
    return None if held is None else held[0]


def what_is_left_of_their_wait() -> float | None:
    """The seconds of it not yet spent, or None where they said nothing.

    LIVE 23 December 2026: somebody had said they would wait 2,400 s. A first answer took 1,320 s and was sent back, the
    second was given the 2,400 s again, and it was finished at 2,752 s with nobody there.
    """
    held = _THE_ASKER_WAITS.get()
    return None if held is None else max(0.0, held[0] - (time.monotonic() - held[1]))


def another_would_outlast_them(began_at: float) -> bool:
    """Whether an answer as long in the making as the one begun at ``began_at`` would not fit in what is left of the wait
    they named. A draft fit to be served is then served, and not done over for nobody."""
    left = what_is_left_of_their_wait()
    return left is not None and time.monotonic() - began_at > left


#: A model at work says so every few seconds. One that has said nothing for this long has stopped.
_AT_WORK_WITHIN_S = 30.0


def worth_waiting_longer(waited: float, *, time_left: float | None, quiet_for: float) -> bool:
    """Whether somebody who named a wait keeps their place behind what her model is doing for another.

    It has to be at work, and the time left has to be as long as the wait has been, so that an answer still fits.

    LIVE 24 December 2026: her model was reading a conversation over for 47 s. The next question waited 12 s for it, twice, and was
    then answered by a smaller one, for somebody who had said they would wait 40 minutes.
    """
    left = what_is_left_of_their_wait()
    return left is not None and quiet_for <= _AT_WORK_WITHIN_S and waited <= min(left, left if time_left is None else time_left)


def most_a_turn_may_take(ordinarily: float | None = None) -> float:
    """The ceiling every clock in this turn shares: the ordinary one, or the asker's own where theirs is longer.

    ``ordinarily`` is the ceiling the caller would otherwise hold, where it keeps one of its own.
    """
    ordinary = float(USER_FACING_COMPLETION_DEADLINE_MAX_S if ordinarily is None else ordinarily)
    return max(ordinary, how_long_the_asker_waits() or 0.0)

_LOW_VALUE_BACKGROUND_PREFIXES = (
    "[identity refresh:",
    "researching ",
)

_LOW_VALUE_BACKGROUND_MARKERS = (
    "cognitive baseline tick",
    "background cognitive state",
    "quietly consolidating memory",
    "seek novel stimulation",
    "initiating social engagement",
    "silent auto-fix",
)

_SYNTHETIC_BACKGROUND_NOISE_MARKERS = (
    "task exception",
    "traceback",
    "future: <task finished",
    "database is locked",
    "full shm snapshot overflow",
    "runtime error",
    "warning:",
)


def normalize_objective_text(objective: Any) -> str:
    return " ".join(str(objective or "").lower().split())


def is_low_value_background_objective(objective: Any) -> bool:
    normalized = normalize_objective_text(objective)
    if not normalized:
        return False
    if any(normalized.startswith(prefix) for prefix in _LOW_VALUE_BACKGROUND_PREFIXES):
        return True
    return any(marker in normalized for marker in _LOW_VALUE_BACKGROUND_MARKERS)


def looks_like_background_noise(objective: Any) -> bool:
    normalized = normalize_objective_text(objective)
    if not normalized:
        return True
    return any(marker in normalized for marker in _SYNTHETIC_BACKGROUND_NOISE_MARKERS)


# Origins whose answers are her own reflection on her own record, for no one:
# they may be written before a person has spoken to her, as her dreaming and her
# phenomenal experiencer already are. Every other admission check still holds.
# Her journal was refused "no_user_anchor" on every attempt of the third day run
# (66 times by 03:15, 6 November 2026) and wrote no entry all day.
UNATTENDED_REFLECTION_ORIGINS = frozenset({"narrative_journal"})


def background_response_suppression_reason(
    objective: Any,
    *,
    orchestrator: Any = None,
    include_synthetic_noise: bool = True,
    origin: Any = None,
) -> str:
    if background_policy.asks_nothing(origin):
        # Her resting rhythm (core/brain/resting_rhythm.py) is a cycle, not a
        # message: nothing is asked of her model and nothing is said.
        return "resting_cycle"
    if is_low_value_background_objective(objective):
        return "low_value_autonomous_objective"
    if include_synthetic_noise and looks_like_background_noise(objective):
        return "synthetic_noise"

    return (
        background_policy.background_activity_reason(
            orchestrator,
            profile=background_policy.THOUGHT_BACKGROUND_POLICY,
            allow_no_user_anchor=background_policy.normalize_origin(origin)
            in UNATTENDED_REFLECTION_ORIGINS,
        )
        or ""
    )


def clear_background_generation(state: Any, objective: Any) -> None:
    """Clear a suppressed draft and retire the disposable objective that asked for it."""
    state.cognition.last_response = ""
    if is_low_value_background_objective(objective):
        state.cognition.current_objective = ""
