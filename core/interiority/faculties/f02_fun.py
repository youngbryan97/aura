"""Reward observed progress in voluntary, isolated exploration.

Oudeyer, Kaplan and Hafner (2007, doi:10.1109/TEVC.2006.890271) use
improvement in observed performance as an intrinsic signal. Here a fixed
sandbox trial can establish local improvement within its own checks.
"""

from __future__ import annotations

from core.interiority.effects import AffectDelta, Effects, EmotionImpulse
from core.interiority.event import EventKind, InteriorEvent
from core.interiority.faculty import (
    Activation,
    Counterfactual,
    Direction,
    Faculty,
    FacultyContext,
    NullSpec,
    register,
)
from core.runtime.matched_progress import CheckRun, MatchedProgress


@register
class Fun(Faculty):
    id = "f02_fun"
    number = 2
    question = "The ability to have fun"
    mechanism = "Matched sandbox progress provides intrinsic reward when the activity is discretionary"
    requires = ("urgency", "certainty")
    counterfactuals = (
        Counterfactual(
            "someone_is_waiting",
            {"urgency": 1.0},
            Direction.COLLAPSES,
            "An obligation blocks the play reward even when the trial improved.",
        ),
        Counterfactual(
            "the_comparison_is_unconfirmed",
            {"certainty": 0.0},
            Direction.COLLAPSES,
            "Without an observed comparison there is no progress to reinforce.",
        ),
    )
    activation_world = ("goal",)
    activation_event = InteriorEvent(
        EventKind.OWN_ACTION, object="sandbox activity", source="proof", event_id="f02-proof",
        sandbox_progress=MatchedProgress(
            CheckRun("sandbox", "initial", (("check", False),)),
            CheckRun("sandbox", "revised", (("check", True),)),
        ),
    )
    null = NullSpec(values={"urgency": 0.0, "certainty": 0.0})

    def falsifier(self) -> str:
        return "Novelty alone, an unmatched trial, or a pending obligation produces a play reward."

    def compute(self, ctx: FacultyContext) -> Activation:
        progress = ctx.frame.event.sandbox_progress
        if progress is None or ctx.v("urgency") > 0 or ctx.ledger.active_promises():
            return Activation(faculty=self.id, intensity=0.0, declined="no discretionary sandbox comparison")
        gain = 0.0 if progress.lost else progress.gain * ctx.v("certainty")
        if gain <= 0:
            return Activation(faculty=self.id, intensity=0.0, declined="no improvement with prior checks preserved")
        return Activation(
            faculty=self.id, intensity=gain, tendency="approach",
            effects=Effects(
                affect=AffectDelta(valence=gain, engagement=gain),
                emotion_impulses=(EmotionImpulse("interest", gain, progress.receipt),),
            ),
            receipt={
                "sandbox_receipt": progress.receipt,
                "checks_improved": len(progress.gained),
                "checks_compared": len(progress.after.outcomes),
            },
        )
