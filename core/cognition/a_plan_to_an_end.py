"""A plan from where things stand to what she is there to do: what the place gives her to work with, what each thing
does and what it works with, and the steps that join the start to the end, each an act of hers using one thing for
another. Followed a step at a time, held to what happens, and made again when what happens says it was wrong.

A person who sits down to a game of devices does not click about to see what happens. They see what they are there to
do (catch Jerry in the cage), where things start (the mouse trap), and what they have (a library of devices: one falls,
one rolls, one launches). They know what joins what (a device takes over at the end of the last one's arrow). And they
think in uses: I need the ball to roll to the seesaw, so the seesaw throws the anvil onto the cage. Then they put the
first part on, turn it toward where the next must go, and add the next. They test the whole, see where it broke, and
change that link. LIVE 2026-10-10 she clicked a device library's tabs and the shapes on its page about forty times,
and tested an empty trap.

A plan's steps are a procedure as a lesson's are (core/cognition/reading_the_rules.py): the next unresolved requirement
leads her choice of move, a step that keeps doing nothing requires local repair, and the plan is part of what she
reasons with and says aloud as uses ("using the anvil to drop onto the cage"). When a try ends without the end
reached, why is kept for the next plan.

Nothing of hers makes a plan now. Her model made them until 1 December 2026, from all the guide held: it chose the
means, what each does and the steps. Live on 10 and 11 October it was asked about sixteen times and made six plans,
and three of the six showed something other than what their steps said they would; every first step was the lesson's
first step. Bryan: her model decides nothing. What stands in for it is the lesson she reads, followed as a procedure,
and her map of where things lead (core/agency/where_things_lead.py), which reaches what a step needs and tries first
what she has not tried. What is missing is open: a plan toward an end she has never reached wants a way to tell that
the end is reached, and none of hers can tell that yet, outside a board's rules.

Each attempt holds its requirement and observations by value. Delivery and a changed screen leave an expected effect
unresolved until its predicates are measured. Plain expected text requires the phrase to appear after the act, with
its polarity intact; absent observations remain unknown. A measured miss keeps the requirement in the plan, and
repeated misses or unavailable measurements request repair. What she has found controls do
(core/agency/where_things_lead.py) remains part of the plan's evidence.

Nothing here knows a place.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from core.cognition.reading_the_rules import (
    EvidenceSnapshot,
    Frame,
    Rules,
    StepReceipt,
    _step_state,
)
from core.runtime.skill_contract import (
    PredicateState,
    SemanticPredicate,
    semantic_predicate_from_mapping,
)

__all__ = ["Means", "Plan", "plan_again", "plan_as_memory", "plan_from_memory", "the_screen_answered"]

logger = logging.getLogger("Aura.APlanToAnEnd")

#: The most steps a plan holds, and means it names.
MOST_STEPS = 10
MOST_MEANS = 10



@dataclass(frozen=True)
class Means:
    """One thing the place gives her to work with: what it does, what it works with, and whether it works alone."""

    name: str
    does: str = ""
    works_with: str = ""
    on_its_own: bool = True

    def said(self) -> str:
        how = "; ".join(p for p in (self.does, f"works with {self.works_with}" if self.works_with else "",
                                    "" if self.on_its_own else "not on its own") if p)
        return f"{self.name} ({how})" if how else self.name


@dataclass
class Plan(Rules):
    """Her plan: what has to be true at the end, where things start, what she has to work with, and the steps, kept as
    a procedure is (core/cognition/reading_the_rules.py) but neither kept for every place nor taught to the surfaces
    that learn from a place's own words."""

    end: str = ""
    start: str = ""
    means: list[Means] = field(default_factory=list)
    because: str = ""
    #: What each step (by its key) is to show once done; the step done last and awaiting the screen's answer; and what
    #: steps showed instead of what they were to.
    expects: dict[str, str] = field(default_factory=dict)
    awaiting: str = ""
    missed: list[str] = field(default_factory=list)
    #: Whether a step could not be done as written, for the plan to be made again around it.
    stuck: bool = False
    #: The words the place had used when the plan was made: what a step was to show is held to the screen in these.
    vocabulary: set[str] = field(default_factory=set)
    _pending_changed: bool | None = None

    def took(self, frames: Sequence[Frame]) -> list[Frame]:
        taken = []
        for frame in frames:
            if frame.sentence not in self.heard:
                self.heard.append(frame.sentence)
            frame = replace(frame, order=self.heard.index(frame.sentence))
            self.frames[frame.key] = frame
            taken.append(frame)
        return taken

    def tried(self, move: str, changed: bool | None, *, before: Any = None, after: Any = None,
              step_key: str | None = None,
              effects: Sequence[SemanticPredicate | Mapping[str, Any]] = ()) -> StepReceipt | None:
        """Delivery and causal change do not complete a step whose expected effect is still unmeasured."""
        attempt = self.pending_step
        if attempt is not None and attempt.move != move:
            raise RuntimeError("the observed act differs from the pending plan step")
        if attempt is None:
            attempt = self.begin(move, before, step_key=step_key, effects=effects)
        if attempt is None:
            return None
        self._pending_changed = changed
        if after is None and (attempt.expected or attempt.predicates != "[]") and changed is not False:
            self.awaiting = attempt.step_key
            attempts = self.pending_refinement.attempts if self.pending_refinement is not None else (attempt,)
            for pending in attempts:
                (self.repeat_states if pending.optional else self.states)[pending.step_key] = PredicateState.UNKNOWN
            return None
        return super().tried(move, changed, before=before, after=after, step_key=step_key, effects=effects)

    def _settled(self, receipt: StepReceipt) -> StepReceipt:
        from core.cognition.reading_the_rules import PASSED_OVER_AFTER

        super()._settled(receipt)
        self.awaiting = ""
        self._pending_changed = None
        if receipt.attempt.optional:
            return receipt
        frame = self.frames.get(receipt.step_key)
        if receipt.state == PredicateState.SATISFIED:
            self.missed.clear()
            self.stuck = False
            return receipt
        if frame is not None:
            expected = receipt.attempt.expected
            if receipt.changed is False:
                said = f"“{frame.sentence}” did nothing when tried ({receipt.move})"
            else:
                said = (f"“{frame.sentence}” was to show {expected or 'its required effects'}; "
                        f"the screen showed: {' '.join(receipt.after.text.split())[:160]} ({receipt.reason})")
            self.missed.append(said)
            del self.missed[:-4]
        self.stuck = bool(receipt.step_key in self.failed_steps
                          or self.unknown_steps.get(receipt.step_key, 0) >= PASSED_OVER_AFTER)
        return receipt

    def saw(self, shown: Any, *, before: Any = None, changed: bool | None = None,
            effects: Sequence[SemanticPredicate | Mapping[str, Any]] = ()) -> bool:
        """Settle the pending step with its owned result. Missing measurements leave the requirement unresolved."""
        attempt = self.pending_step
        if attempt is None:
            return self.stuck
        if self.pending_refinement is not None:
            from core.cognition.procedure_refinement import settle_refinement

            if effects:
                raise ValueError("a refined action's effects must be declared before its input")
            measured_change = self._pending_changed if changed is None else changed
            settle_refinement(self, attempt.move, measured_change, shown)
            return self.stuck
        if before is not None and attempt.before.encoded == "null":
            attempt = replace(attempt, before=EvidenceSnapshot.of(before))
        if effects:
            attempt = replace(attempt, predicates=json.dumps([
                p.to_dict() if isinstance(p, SemanticPredicate) else semantic_predicate_from_mapping(p).to_dict()
                for p in effects], sort_keys=True, allow_nan=False))
        snapshot = EvidenceSnapshot.of(shown)
        measured_change = self._pending_changed if changed is None else changed
        state, reason = _step_state(attempt, snapshot, measured_change)
        self._settled(StepReceipt(attempt, snapshot, state, measured_change, reason))
        return self.stuck

    def as_uses(self) -> list[str]:
        """Its steps as uses, as she says them: "using the anvil to drop onto the cage"."""
        out = []
        for f in self.steps():
            used = f.thing or f.using
            why = f.for_what or (f"to {f.where}" if f.where else "")
            if why and not re.match(r"(?:to|so|for|in order|until)\b", why, re.I):
                why = f"to {_lower(why)}"
            out.append(f"using {used} {why}".strip() if used else f.sentence)
        return out

    def said(self) -> str:
        uses = self.as_uses()
        if not uses:
            return ""
        from core.language.what_a_watcher_hears import in_words_not_code

        # What it is after and where it starts are said where they are words; read out of a program they are its names
        # ("reaches ST_KILL", "Level 1 (SCR_LEVEL01)"), and are left unsaid rather than said half.
        lead = " ".join(p for p in (f"What I'm after: {_lower(self.end)}." if self.end else "",
                                     f"It starts from {_lower(self.start)}." if self.start else "")
                        if p and in_words_not_code(p) == p)
        return (f"{lead} " if lead else "") + "My plan: " + "; then ".join(uses[:4]) + ("; and so on." if len(uses) > 4
                                                                                        else ".")

    def for_thinking(self) -> str:
        steps = self.steps()
        if not steps:
            return ""
        nxt = self.next_step()
        lines = [f"What I'm there to get to: {self.end}" if self.end else "",
                 f"Where it starts: {self.start}" if self.start else "",
                 "What I can use: " + "; ".join(m.said() for m in self.means[:MOST_MEANS]) if self.means else "",
                 "My plan, in order: " + "; ".join(("→ " if f is nxt else "✓ " if self.passed(f) else "") + f.sentence
                                                     for f in steps)]
        return "\n".join(line for line in lines if line)


def the_screen_answered(guide: Any, shown: Any, *, before: Any = None, changed: bool | None = None,
                        effects: Sequence[SemanticPredicate | Mapping[str, Any]] = ()) -> None:
    """Resolve the bound step before choosing another; repeated misses or missing measurements request repair."""
    plan = getattr(guide, "plan", None)
    if plan is not None and (plan.pending_step is not None and plan.saw(
            shown, before=before, changed=changed, effects=effects) or plan.stuck):
        plan.stuck = False
        logger.info("her plan's steps did not do what they were to: %s", plan.missed)
        guide.plan_again_because = " ".join(plan.missed)


def plan_again(guide: Any, happened: str) -> None:
    """A try ended without the end reached: the next plan is made with what happened."""
    if guide is not None and getattr(guide, "plan", None) is not None:
        guide.plan_again_because = " ".join(str(happened or "").split())[:240]


def _lower(text: str) -> str:
    from core.language.words_of_the_language import as_said_inside

    return as_said_inside(str(text).rstrip("."))


def plan_as_memory(plan: Any) -> dict[str, Any]:
    """A plan as plain data, kept with the guide to its place between sittings: its end, its start, what it uses, its
    steps and what each was to show; not how far it got, since a new sitting starts the place over."""
    if plan is None or not getattr(plan, "frames", None):
        return {}
    return {"end": plan.end, "start": plan.start, "because": plan.because,
            "means": [{"name": m.name, "does": m.does, "works_with": m.works_with, "on_its_own": m.on_its_own}
                      for m in plan.means[:12]],
            "steps": [frame.as_memory() for frame in plan.in_order()[:16]],
            "expects": {key: said for key, said in plan.expects.items() if key in plan.frames},
            "vocabulary": sorted(plan.vocabulary)[:200]}


def plan_from_memory(held: Any) -> Plan | None:
    """The plan kept from an earlier sitting, to start from; None where none was kept."""
    if not isinstance(held, dict) or not held.get("steps"):
        return None
    plan = Plan(end=str(held.get("end") or ""), start=str(held.get("start") or ""),
                vocabulary=set(held.get("vocabulary") or []))
    plan.because = str(held.get("because") or "made on an earlier visit")
    fields = set(Frame.__dataclass_fields__) - {"order"}
    plan.means = [Means(**{k: v for k, v in m.items() if k in Means.__dataclass_fields__})
                  for m in held.get("means") or [] if isinstance(m, dict) and m.get("name")]
    plan.took([Frame(**{k: v for k, v in step.items() if k in fields})
               for step in held.get("steps") or [] if isinstance(step, dict) and step.get("sentence")])
    plan.expects.update({str(k): str(v) for k, v in (held.get("expects") or {}).items() if k in plan.frames})
    return plan

