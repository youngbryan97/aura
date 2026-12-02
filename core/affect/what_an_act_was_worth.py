"""What an act of hers on her own time was worth to her, read as what a turn was worth is
(core/affect/what_it_was_worth.py).

After an act on her own time, her model supplied half the learning signal for its value
unless the act supplied a measurement of its own. That signal influenced which acts she chose next.

It is read off her. The channels of a turn's worth that have a level are read as an act begins and as it ends: her needs
met, excitement, peace, ease and spirit. Wonder is read too, as whether her model of herself was surprised in between.
Each change is taken against what her acts have come to change it by, in units of its own spread. So what drifts back to
usual by itself is expected, and is worth nothing. How far an act got is learned from already, beside this, so finishing
a goal is not read here.

Her acts have a history of their own. Her turns learn from theirs, and neither is in the other's. An act somebody spoke
to her during is not read, and goes into no history, since how she feels may be their doing. Until enough acts have been
read for any of it to mean something, an act is worth nothing that can be said, and only how far it got is learned from.
"""
from __future__ import annotations

import math
from typing import Any

from core.affect.what_it_was_worth import _ENOUGH, WorthLedger, _levels, _surprises, dose
from core.self.what_came_before import keep_across_stages

__all__ = ["as_she_is", "get_act_ledger", "reset_for_test", "what_it_was_worth"]


def _her_state() -> Any:
    """Her state as it stands; None where there is none to read."""
    from core.container import ServiceContainer

    return getattr(ServiceContainer.peek("state_repo", default=None), "_current", None)


def as_she_is() -> dict[str, float] | None:
    """What is read of her as an act begins or ends; None where her state cannot be read."""
    try:
        state = _her_state()
        affect = getattr(state, "affect", None)
        if affect is None:
            return None
        valence = float(getattr(affect, "valence", 0.0) or 0.0)
        held = {**_levels(state), "surprises": _surprises()}
    # not a failure: a state that cannot be read leaves what the act was worth unsaid.
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return None
    return {**held, "valence": valence} if math.isfinite(valence) else None


def what_it_was_worth(before: dict[str, float] | None, after: dict[str, float] | None,
                      ledger: WorthLedger | None = None) -> float | None:
    """What an act was worth to her, in [-1, 1], from how she was as it began and as it ended: above nothing where it
    was better than she had come to expect of an act, and as large as it stands among hers. None where that cannot be
    read, or too few have been read to say."""
    if before is None or after is None:
        return None
    ledger = ledger if ledger is not None else _LEDGER
    changes = {name: after[name] - before[name] for name in before
               if name in after and name not in ("surprises", "valence")}
    if after["surprises"] > before["surprises"]:
        changes["wonder"] = 1.0 if after["valence"] >= 0.0 else -1.0
    reading = ledger.note(changes)
    # The size of an act's worth is its place among those before it, and means something once there are enough of them.
    return dose(reading) if reading.measured and len(ledger._sizes) > _ENOUGH else None


def get_act_ledger() -> WorthLedger:
    return _LEDGER


def reset_for_test() -> None:
    global _LEDGER
    _LEDGER = WorthLedger()


#: Made at import, and kept across her restarts along her own line, as the ledger of her turns is.
_LEDGER: WorthLedger = WorthLedger()
keep_across_stages(__name__, "_LEDGER")
