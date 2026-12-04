"""Which of them it is: another party read as one of several it could be, by how well each foretold what it did.

Something else acts in the world, and it could be one of several: a program at one of its settings, a person in one of
their habits, a machine in one of its modes. Each candidate can be asked what it would do in a situation (a copy of it
run there, a model of it). What the party really did, situation after situation, weighs each candidate by how often it
foretold that (core/cognition/what_could_still_be.py).

How alike a candidate and the party are when the candidate is the party is measured, not set: a copy of a program run
as the world runs it foretold the world's own answer 126 times in 150 (3 December 2026, a board program at its full
setting, core/skills/a_judge_her_world_keeps.py). So an answer a candidate did not foretell lowers it and does not rule it
out, and an answer no candidate foretold says nothing of which it is.

Where a candidate misses, what the party did instead is one of the few acts that are plausible there, those some
candidate foretold, not any act at all. Spread over every act open, one miss weighed 150 to 1, and a board program's
game at its full setting was read, measured 3 December 2026, as one setting below it, certain at 1.0 after twelve
answers: a copy run as the world runs it differs from itself one answer in six, and when it does, it answers as the
setting next to it would.

Nothing here knows what the party or the situations are.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from typing import Any

from core.cognition.floor_classes import FloorPartition
from core.cognition.what_could_still_be import WhatCouldStillBe

__all__ = ["THE_PARTY", "which_it_is"]

#: The unknown the candidates are held under.
THE_PARTY = "which of them it is"


def which_it_is(candidates: Mapping[Hashable, Callable[[Any], Any]], seen: Iterable[tuple[Any, Hashable]],
                *, alike: float, held: WhatCouldStillBe | None = None) -> WhatCouldStillBe:
    """The candidates for another party, weighed by what it did. ``candidates`` maps each to what it would do in a
    situation: one act, a mapping of act to share, or None where it cannot say. A floor partition represents
    act shares over a caller-declared uniform choice domain. Partial partitions abstain. ``seen`` gives each
    situation and what the party did there; ``alike`` is how often a
    candidate that is the party does what it does. Carried on from ``held`` where given."""
    if not 0.0 < alike < 1.0:
        raise ValueError("how alike a candidate and the party are is a share between nought and one")
    held = held if held is not None else WhatCouldStillBe.of({THE_PARTY: list(candidates)})
    for situation, did in seen:
        # Each candidate's answer as how often it takes each act: one act is all of it.
        foretold = {name: _shares(ask(situation)) for name, ask in candidates.items()}
        acts = {act for shares in foretold.values() if shares for act in shares}
        # An observation outside the predicted support cannot test these predictions.
        # A one-element support has no alternative that could discriminate candidates.
        plausible = len(acts)
        if did not in acts or plausible < 2:
            continue

        def likelihood(name: Hashable, foretold: dict = foretold, did: Hashable = did, plausible: int = plausible) -> float:
            shares = foretold.get(name)
            if not shares:
                return 1.0 / plausible
            # As often as it takes the act when it is the party; a miss is one of the other acts foretold.
            share = shares.get(did, 0.0)
            return alike * share + (1.0 - alike) * (1.0 - share) / max(1, plausible - 1)

        held.observe((THE_PARTY,), likelihood, because=f"it did {did}")
    return held


def _shares(answer: Any) -> dict[Hashable, float]:
    """An answer as how often each act is taken: one act is all of it; a mapping is read as shares that sum to one."""
    if answer is None:
        return {}
    if isinstance(answer, FloorPartition):
        if not answer.complete:
            return {}
        counts = answer.counts
        total = sum(count for _, count in counts)
        return {act: count / total for act, count in counts}
    if isinstance(answer, Mapping):
        total = sum(float(v) for v in answer.values() if float(v) > 0)
        return {act: float(v) / total for act, v in answer.items() if float(v) > 0} if total > 0 else {}
    return {answer: 1.0}
