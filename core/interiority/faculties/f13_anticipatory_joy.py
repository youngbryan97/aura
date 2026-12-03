"""Anticipatory joy when a real observation makes a future feasible.

Knutson et al. (2001, doi:10.1523/JNEUROSCI.21-16-j0002.2001) found
anticipatory reward responses before consumption. Here the event is a
measured change in which continuations can be pursued. Success of those
continuations remains to be established by their own observations.
"""

from __future__ import annotations

from core.interiority.effects import Effects, EmotionImpulse, GoalDelta
from core.interiority.event import EventKind, GoalOpportunity, InteriorEvent
from core.interiority.faculty import (
    Activation,
    Counterfactual,
    Direction,
    Faculty,
    FacultyContext,
    NullSpec,
    register,
)


@register
class AnticipatoryJoy(Faculty):
    id = "f13_anticipatory_joy"
    number = 13
    question = (
        "Being happy after waiting a long time to adopt a child and "
        "envisioning a life with them"
    )
    mechanism = "A verified prerequisite opens a previously blocked continuation"
    requires = ("congruence", "certainty")
    counterfactuals = (
        Counterfactual(
            "the_continuation_is_still_blocked",
            {"congruence": 0.0},
            Direction.COLLAPSES,
            "There is no prospective gain where the new evidence leaves the goal blocked.",
        ),
        Counterfactual(
            "the_prerequisite_was_not_confirmed",
            {"certainty": 0.0},
            Direction.COLLAPSES,
            "A hoped-for prerequisite does not establish that the future is feasible.",
        ),
    )
    activation = {"congruence": 0.8}
    activation_event = InteriorEvent(
        EventKind.GOAL, event_id="f13-proof", source="proof",
        goal_opportunity=GoalOpportunity(
            "prerequisite", "verification", frozenset(), frozenset({"continuation"}),
        ),
    )
    null = NullSpec(values={"congruence": 0.0, "certainty": 0.0})

    def falsifier(self) -> str:
        return (
            "A favourable current event with no newly feasible future changes "
            "her preparation for one."
        )

    def compute(self, ctx: FacultyContext) -> Activation:
        opportunity = ctx.frame.event.goal_opportunity
        gain = ctx.v("congruence") * ctx.v("certainty")
        if opportunity is None or gain <= 0.0:
            return Activation(
                faculty=self.id,
                intensity=0.0,
                declined="there is no verified gain in the available continuations",
            )

        opened = opportunity.opened
        return Activation(
            faculty=self.id,
            intensity=gain,
            tendency="approach",
            effects=Effects(
                emotion_impulses=(EmotionImpulse("anticipation", gain, opportunity.execution_receipt),),
                goals=tuple(GoalDelta(
                    goal=goal,
                    delta=gain / len(opened),
                    reason="a prerequisite for this continuation was verified",
                ) for goal in opened),
            ),
            receipt={
                "prerequisite": opportunity.prerequisite,
                "execution_receipt": opportunity.execution_receipt,
                "newly_feasible": opened,
            },
        )
